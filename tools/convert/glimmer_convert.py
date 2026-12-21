#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""glimmer_convert.py - Streaming .yskn converter for meta-models/Muse-Glimmer-1.5-30B
(text tower only, for the independent `yskn_glimmer.dll`).

No padding is needed: hidden 6656 (13 * 512), ffn 19968 (39 * 512),
vocab 202048 (512 * 394) are all multiples of 512, so the H512 Hadamard
rotation, two-sided second-order trellis search (yskn_trellis.dll), and
LNORD kernels apply without any shape change.

Glimmer specifics vs Gemma 4:
  * 52 layers, layer_types = 3 sliding + 1 full repeated,
    sliding_window 2048.
  * `layer_rope_theta` = 500000.0 except every 4th layer = 0 (NoPE).
    `MuseGlimmerTextRotaryEmbedding` is built with the GLOBAL theta,
    so a NoPE layer must be called with `position_embeddings=None`
    (the model does exactly that). The per-layer theta otherwise does
    not change the rotary module's inv_freq in this version, so no
    per-layer rotary rebuild is required.
  * `self_attn.gate_proj` shares the input with q/k/v (the post-norm
    hidden); the attention output is gated by sigmoid(gate_proj).
    gate_proj belongs in the q/k/v statistic group.
  * No q_norm/k_norm. A scaleless `qk_norm` exists but has no weight.
  * Norms are centered: y = x / rms(x) * (1 + weight). All four
    layernorms use post_norm_eps=1e-8 except the final `norm`, which
    is a scaled RMSNorm with rms_norm_eps=1e-5 and a separate
    `lm_head.weight` (not tied).
  * Embedding is `MuseGlimmerTextNormedEmbedding`: a scaleless
    RMSNorm over the raw embedding row at forward time.
  * Logits: `logits * output_multiplier / final_logit_softcapping`
    through tanh, then `* final_logit_softcapping`.

The vision tower (`model.vision_tower`, `model.vision_projection`,
`model.vision_adapter`) is never fetched here; it is converted by a
later stage. This script is the text-tower counterpart of
gemma4_convert.py.
"""
import argparse
import concurrent.futures
import gc
import hashlib
import json
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
import queue
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

CONV_DIR = Path(__file__).resolve().parent
if __package__:
    from . import lnord_common as _lc
    from . import trellis_search as TS
    from . import yskn_convert as _yc
else:
    if str(CONV_DIR) not in sys.path:
        sys.path.insert(0, str(CONV_DIR))
    import lnord_common as _lc
    import trellis_search as TS
    import yskn_convert as _yc

ALIGN, DAMP_IN, DAMP_OUT, HEADER_RESERVE = _yc.ALIGN, _yc.DAMP_IN, _yc.DAMP_OUT, _yc.HEADER_RESERVE
LABEL_SEED, SCALE512, SIGN_SEED, STATE_BITS = _yc.LABEL_SEED, _yc.SCALE512, _yc.SIGN_SEED, _yc.STATE_BITS
STEPS, T, TAPS, WINDOW = _yc.STEPS, _yc.T, _yc.TAPS, _yc.WINDOW
Container, Log, Writer = _yc.Container, _yc.Log, _yc.Writer
codes_have, decode_block, encode_body_matrix = _yc.codes_have, _yc.decode_block, _yc.encode_body_matrix
encode_matrix, encode_rows, environment = _yc.encode_matrix, _yc.encode_rows, _yc.environment
fwht512_rows, input_side, inverse_rotate = _yc.fwht512_rows, _yc.input_side, _yc.inverse_rotate
load_tables, need_torch, pack_row, pack_warp = _yc.load_tables, _yc.need_torch, _yc.pack_row, _yc.pack_warp
quad, rotate_stat, rotate_weight, rotation = _yc.quad, _yc.rotate_stat, _yc.rotate_weight, _yc.rotation
row_scale16, row_scale16_direct, save_atomic = _yc.row_scale16, _yc.row_scale16_direct, _yc.save_atomic
sha256_file, sign_vectors, sym_dtype = _yc.sha256_file, _yc.sign_vectors, _yc.sym_dtype

need_torch()
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
torch.backends.cudnn.allow_tf32 = False

HIDDEN = 6656
FFN = 19968
VOCAB = 202048
NLAYERS = 52
SEGMENT = 4  # 52 / 4 = 13 segments; must divide NLAYERS
SOFTCAP = 20.0
OUTPUT_MULTIPLIER = 0.19611613513818404
PREFIX = "model.language_model."

# gate_proj shares the input with q/k/v (the post-norm hidden). Grouping
# it with o_proj would give it the wrong input statistic.
GROUPS = [
    ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj"],
    ["self_attn.o_proj"],
    ["mlp.gate_proj", "mlp.up_proj"],
    ["mlp.down_proj"],
]
ORDER = [n for g in GROUPS for n in g]

# (checkpoint key, vector name) - no padding needed, all vectors are 6656.
SMALL_TENSORS = [
    ("input_layernorm.weight", "input_layernorm"),
    ("post_attention_layernorm.weight", "post_attention_layernorm"),
    ("pre_feedforward_layernorm.weight", "pre_feedforward_layernorm"),
    ("post_feedforward_layernorm.weight", "post_feedforward_layernorm"),
]


def download_range_parallel(url: str, start: int, end: int, n_threads: int = 8) -> bytes:
    total = end - start + 1
    chunk = max(1 << 20, (total + n_threads - 1) // n_threads)
    spans = []
    pos = start
    while pos <= end:
        s1 = min(end, pos + chunk - 1)
        spans.append((pos, s1))
        pos = s1 + 1

    def fetch_one(sp):
        b0, b1 = sp
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={b0}-{b1}", "User-Agent": "yasakani-convert/1.0"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read()
                if len(data) != (b1 - b0 + 1):
                    raise IOError(f"short read {len(data)} != {b1 - b0 + 1}")
                return data
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(1.0 * (attempt + 1))

    out = bytearray(total)
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_threads) as ex:
        for (b0, b1), part in zip(spans, ex.map(fetch_one, spans)):
            out[b0 - start : b1 - start + 1] = part
    return bytes(out)


class StreamingGlimmerCheckpoint:
    """Streams Muse-Glimmer-1.5-30B layer-by-layer over HTTP Range with bounded disk cache.

    Vision tensors are never fetched: only `model.language_model.*` and
    `lm_head.weight` keys are read.
    """

    def __init__(self, meta_dir: Path, cache_dir: Path, repo_id: str = "meta-models/Muse-Glimmer-1.5-30B"):
        self.meta_dir = Path(meta_dir)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.repo_id = repo_id
        self.index = json.loads((self.meta_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        full_cfg = json.loads((self.meta_dir / "config.json").read_text(encoding="utf-8"))
        self.config = full_cfg["text_config"]
        self.headers = {}
        self._locks = {i: threading.Lock() for i in range(NLAYERS)}
        for fn in sorted(set(self.index.values())):
            hp = self.cache_dir / (fn + ".header.json")
            if hp.exists():
                info = json.loads(hp.read_text(encoding="utf-8"))
                self.headers[fn] = (info["base"], info["hdr"])
            else:
                url = f"https://huggingface.co/{self.repo_id}/resolve/main/{fn}"
                b8 = download_range_parallel(url, 0, 7, n_threads=1)
                hlen = int.from_bytes(b8, "little")
                hb = download_range_parallel(url, 8, 8 + hlen - 1, n_threads=2)
                hdr = json.loads(hb.decode("utf-8"))
                self.headers[fn] = (8 + hlen, hdr)
                hp.write_text(json.dumps({"base": 8 + hlen, "hdr": hdr}), encoding="utf-8")

    def source_name(self) -> str:
        return self.repo_id

    def _fetch_tensor(self, name: str) -> torch.Tensor:
        dt_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
        fn = self.index[name]
        base, hdr = self.headers[fn]
        e = hdr[name]
        b0, b1 = e["data_offsets"]
        url = f"https://huggingface.co/{self.repo_id}/resolve/main/{fn}"
        raw = download_range_parallel(url, base + b0, base + b1 - 1, n_threads=8)
        return torch.frombuffer(bytearray(raw), dtype=dt_map[e["dtype"]]).reshape(e["shape"]).clone()

    def ensure_globals(self) -> dict:
        p = self.cache_dir / "globals.pt"
        if not p.exists():
            d = {
                "embed_tokens.weight": self._fetch_tensor(PREFIX + "embed_tokens.weight"),
                "norm.weight": self._fetch_tensor(PREFIX + "norm.weight"),
                "lm_head.weight": self._fetch_tensor("lm_head.weight"),
            }
            tmp = p.with_suffix(".tmp")
            torch.save(d, tmp)
            tmp.replace(p)
        return torch.load(p, map_location="cpu", weights_only=True)

    def get_embed_tokens(self) -> torch.Tensor:
        return self.ensure_globals()["embed_tokens.weight"]

    def get_final_norm(self) -> torch.Tensor:
        return self.ensure_globals()["norm.weight"]

    def get_lm_head(self) -> torch.Tensor:
        return self.ensure_globals()["lm_head.weight"]

    def layer_path(self, i: int) -> Path:
        return self.cache_dir / f"layer_{i:02d}.pt"

    def fetch_layer_to_disk(self, i: int) -> Path:
        lp = self.layer_path(i)
        if lp.exists():
            return lp
        with self._locks[i]:
            if lp.exists():
                return lp
            dt_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
            prefix = f"{PREFIX}layers.{i}."
            keys = [k for k in self.index if k.startswith(prefix)]
            by_shard = {}
            for k in keys:
                by_shard.setdefault(self.index[k], []).append(k)
            state = {}
            for fn, ks in by_shard.items():
                base, hdr = self.headers[fn]
                b_min = min(hdr[k]["data_offsets"][0] for k in ks)
                b_max = max(hdr[k]["data_offsets"][1] for k in ks)
                url = f"https://huggingface.co/{self.repo_id}/resolve/main/{fn}"
                if (b_max - b_min) <= 1_300_000_000:
                    blob = download_range_parallel(url, base + b_min, base + b_max - 1, n_threads=8)
                    mv = memoryview(blob)
                    for k in ks:
                        e = hdr[k]
                        o0, o1 = e["data_offsets"][0] - b_min, e["data_offsets"][1] - b_min
                        state[k[len(prefix):]] = torch.frombuffer(bytearray(mv[o0:o1]), dtype=dt_map[e["dtype"]]).reshape(e["shape"]).clone()
                    del blob
                else:
                    for k in ks:
                        state[k[len(prefix):]] = self._fetch_tensor(k)
            tmp = lp.with_name(f"layer_{i:02d}.tmp.{os.getpid()}.{threading.get_ident()}.pt")
            torch.save(state, tmp)
            tmp.replace(lp)
            return lp

    def layer_state(self, i: int, keep_on_disk: bool = True) -> dict:
        lp = self.fetch_layer_to_disk(i)
        st = torch.load(lp, map_location="cpu", weights_only=True)
        if not keep_on_disk:
            self.drop_layer(i)
        return st

    def drop_layer(self, i: int):
        lp = self.layer_path(i)
        try:
            if lp.exists():
                lp.unlink()
        except OSError:
            pass


class AsyncLayerPrefetcher:
    """Background multi-worker deduplicating prefetcher so HTTP Range downloads overlap with GPU compute."""

    def __init__(self, ckpt: StreamingGlimmerCheckpoint, n_workers: int = 3):
        self.ckpt = ckpt
        self.q = queue.Queue()
        self.queued = set()
        self.lock = threading.Lock()
        self.ths = [threading.Thread(target=self._loop, daemon=True) for _ in range(n_workers)]
        for th in self.ths:
            th.start()

    def _loop(self):
        while True:
            item = self.q.get()
            if item is None:
                self.q.task_done()
                return
            try:
                if shutil.disk_usage(str(self.ckpt.cache_dir.anchor or "D:\\")).free >= (10 << 30):
                    self.ckpt.fetch_layer_to_disk(int(item))
            except Exception as e:
                print(f"[prefetch warn] layer {item}: {e}", flush=True)
            finally:
                with self.lock:
                    self.queued.discard(int(item))
                self.q.task_done()

    def request(self, layer_ids):
        with self.lock:
            for i in layer_ids:
                i = int(i)
                if 0 <= i < NLAYERS and i not in self.queued and not self.ckpt.layer_path(i).exists():
                    self.queued.add(i)
                    self.q.put(i)

    def close(self):
        for _ in self.ths:
            self.q.put(None)
        for th in self.ths:
            th.join(timeout=2)


class GlimmerLayers:
    """Exact HuggingFace MuseGlimmerTextDecoderLayer wrapper on GPU.

    `position_embeddings=None` for NoPE layers (layer_rope_theta == 0);
    the attention mask is cached per (batch, length, layer_type, dtype).
    """

    def __init__(self, ckpt: StreamingGlimmerCheckpoint):
        from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextRotaryEmbedding

        self.config = MuseGlimmerTextConfig(**ckpt.config)
        self.config._attn_implementation = "sdpa"
        self.rotary = MuseGlimmerTextRotaryEmbedding(self.config).cuda()
        self._mask_cache = {}
        self._rot_cache = {}

    def layer(self, state: dict, i: int):
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

        with torch.device("meta"):
            layer = MuseGlimmerTextDecoderLayer(self.config, i)
        layer.load_state_dict(state, strict=True, assign=True)
        return layer.cuda().eval()

    def _masks_and_rot(self, batch: int, length: int, lt: str, dtype: torch.dtype, device):
        key = (batch, length, lt, dtype)
        if key not in self._mask_cache:
            from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

            dummy = torch.zeros((batch, length, HIDDEN), dtype=dtype, device=device)
            pos = torch.arange(length, device=device)[None].expand(batch, -1)
            if lt == "sliding_attention":
                m = create_sliding_window_causal_mask(
                    config=self.config, inputs_embeds=dummy, attention_mask=None, past_key_values=None, position_ids=pos
                )
            else:
                m = create_causal_mask(
                    config=self.config, inputs_embeds=dummy, attention_mask=None, past_key_values=None, position_ids=pos
                )
            rot = self.rotary(dummy, pos)
            self._mask_cache[key] = (pos, m, rot)
        return self._mask_cache[key]

    def forward(self, layer, hidden: torch.Tensor, layer_idx: int | None = None) -> torch.Tensor:
        batch, length = hidden.shape[:2]
        if layer_idx is None:
            layer_idx = getattr(layer, "layer_idx", None)
        if layer_idx is None:
            raise AttributeError("GlimmerLayers.forward needs a layer index")
        lt = self.config.layer_types[layer_idx]
        if self.config.layer_rope_theta[layer_idx] == 0:
            return layer(hidden, position_embeddings=None, attention_mask=None, position_ids=None, cache=None)
        pos, mask, rot = self._masks_and_rot(batch, length, lt, hidden.dtype, hidden.device)
        return layer(hidden, position_embeddings=rot, attention_mask=mask, position_ids=pos, cache=None)

    def groups(self, i: int):
        return GROUPS

    def final_norm_and_head(self, ckpt: StreamingGlimmerCheckpoint):
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerRMSNorm

        norm = MuseGlimmerRMSNorm(HIDDEN, eps=self.config.rms_norm_eps)
        norm.load_state_dict({"weight": ckpt.get_final_norm()}, assign=True)
        norm = norm.cuda().eval()
        norm.requires_grad_(False)
        Wh = ckpt.get_lm_head().cuda().float()  # separate head, not tied
        return norm, Wh


def normed_embedding(ids: torch.Tensor, emb: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """MuseGlimmerTextNormedEmbedding: scaleless RMSNorm over the raw row.

    Mirrors the model's embed_tokens: `MuseGlimmerTextNormedEmbedding(
    vocab_size, hidden_size, padding_idx, config.rms_norm_eps)`, whose
    forward is `embed_norm(super().forward(input_ids))` with a scaleless
    MuseGlimmerRMSNorm. The norm is parameter-free, so it can be built
    on the fly and fed the already-loaded weight matrix.

    The lookup is done in `chunk` windows so the whole calibration bank
    (192 windows x 2048 x 6656) is never materialised on the GPU at
    once: the weight matrix alone is 5.3 GB and the bank would add
    ~10.5 GB in bf16, which does not fit alongside a resident Ollama
    model.  The result stays on CPU, matching the other passes.
    """
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextNormedEmbedding

    module = MuseGlimmerTextNormedEmbedding(emb.size(0), HIDDEN, -1, 1e-5).to(emb.device, dtype=emb.dtype)
    module.weight.data = emb
    module.eval()
    out = torch.empty(ids.shape[0], ids.shape[1], HIDDEN, dtype=emb.dtype)
    with torch.no_grad():
        for r0 in range(0, ids.shape[0], chunk):
            r1 = min(ids.shape[0], r0 + chunk)
            out[r0:r1] = module(ids[r0:r1].to(emb.device)).cpu()
    return out


def head_gradients_glimmer(ckpt: StreamingGlimmerCheckpoint, st: GlimmerLayers, final: torch.Tensor):
    """Exact cross-entropy gradients at final hidden state, including output_multiplier
    and the 20.0 tanh logit softcapping."""
    norm, Wh = st.final_norm_and_head(ckpt)
    gen = torch.Generator(device="cuda")
    gen.manual_seed(LABEL_SEED)
    G = []
    stat = torch.zeros((HIDDEN, HIDDEN), device="cuda", dtype=torch.float32)
    for w in range(final.shape[0]):
        hh = final[w : w + 1].clone().cuda().requires_grad_(True)
        with torch.enable_grad():
            hn = norm(hh)
        with torch.no_grad():
            flat = hn.detach().reshape(-1, HIDDEN).float()
            dh = torch.empty_like(flat)
            for c0 in range(0, flat.shape[0], 256):
                raw_logits = flat[c0 : c0 + 256] @ Wh.t()
                th = torch.tanh(raw_logits * OUTPUT_MULTIPLIER / SOFTCAP)
                logits = th * SOFTCAP
                p = torch.softmax(logits, -1)
                t = torch.multinomial(p, 1, generator=gen)[:, 0]
                p[torch.arange(len(t), device=p.device), t] -= 1.0
                # d(SOFTCAP * tanh(mult * z / SOFTCAP))/dz = mult * (1 - tanh^2)
                p.mul_(OUTPUT_MULTIPLIER * (1.0 - th * th))
                dh[c0 : c0 + 256] = p @ Wh
                del raw_logits, th, logits, p
            stat.addmm_(flat.t(), flat)
        hn.backward(dh.reshape(hn.shape).to(hn.dtype))
        G.append(hh.grad.to(torch.bfloat16).cpu())
        del hh, hn
    stat /= final.shape[0] * final.shape[1]
    stat = stat.cpu()
    del norm, Wh
    gc.collect()
    torch.cuda.empty_cache()
    return G, stat


def layer_stats_glimmer(st: GlimmerLayers, i: int, layer, Hin: list, G: list):
    """HI0/HI1/HO1 per matrix, with the same forward/backward hook scheme as gemma4."""
    groups = st.groups(i)
    mods = {n: layer.get_submodule(n) for g in groups for n in g}
    grp = {n: g[0] for g in groups for n in g}
    HI0 = {g[0]: torch.zeros((mods[g[0]].in_features,) * 2, device="cuda") for g in groups}
    ntok = 0

    def pre(name):
        def f(m, args):
            x = args[0].reshape(-1, m.in_features).float()
            HI0[name].addmm_(x.t(), x)

        return f

    hs = [mods[g[0]].register_forward_pre_hook(pre(g[0])) for g in groups]
    with torch.no_grad():
        for w in range(0, len(Hin), 2):
            st.forward(layer, torch.cat(Hin[w : w + 2]).cuda(), i)
            ntok += 2 * WINDOW
    for x in hs:
        x.remove()
    for k in HI0:
        HI0[k] /= ntok

    HO1 = {n: torch.zeros((mods[n].out_features,) * 2, device="cuda") for n in mods}
    HI1 = {n: torch.zeros((mods[n].in_features,) * 2, device="cuda") for n in mods}
    xs, wx = {}, {}

    def fh(name):
        def f(m, args, outp):
            x = args[0].detach().reshape(-1, m.in_features).float()
            xs[name] = x
            w = ((x @ HI0[grp[name]]) * x).sum(1)
            wx[name] = torch.clamp(w / w.median().clamp(min=1e-30), max=8.0)

        return f

    def bh(name):
        def f(m, gin, gout):
            g = gout[0].detach().reshape(-1, m.out_features).float()
            x = xs.pop(name)
            HO1[name].addmm_(g.t(), g * wx.pop(name)[:, None])
            HI1[name].addmm_(x.t(), x * (g * g).sum(1)[:, None])

        return f

    hs = [mods[n].register_forward_hook(fh(n)) for n in mods] + [mods[n].register_full_backward_hook(bh(n)) for n in mods]
    for w in range(len(Hin)):
        # detach().clone() makes x a leaf; `Hin[w].cuda().requires_grad_(True)`
        # on an already-computed tensor leaves it a non-leaf, so x.grad
        # would never be populated.
        x = Hin[w].cuda().detach().clone().requires_grad_(True)
        gw = G[w].cuda()
        G[w] = None
        with torch.enable_grad():
            y = st.forward(layer, x, i)
        y.backward(gw.to(y.dtype))
        G[w] = x.grad.to(torch.bfloat16).cpu()
        del x, y, gw
    for x in hs:
        x.remove()
    n_all = len(Hin) * WINDOW
    for n in mods:
        HO1[n] /= n_all
        HI1[n] /= n_all
    HI0_cpu = {k: v.cpu() for k, v in HI0.items()}
    HI1_cpu = {k: v.cpu() for k, v in HI1.items()}
    HO1_cpu = {k: v.cpu() for k, v in HO1.items()}
    del HI0, HI1, HO1
    torch.cuda.empty_cache()
    return dict(HI0=HI0_cpu, HI1=HI1_cpu, HO1=HO1_cpu, grp=grp), G


def body_names_glimmer() -> list:
    return [f"layers.{i}.{n}" for i in range(NLAYERS) for n in ORDER]


def layer_keys(i: int) -> set:
    out = {f"{n.replace('.', '__')}__shape" for n in ORDER}
    out |= {f"{n.replace('.', '__')}__rot_out" for n in ORDER}
    for ck_name, vec_name in SMALL_TENSORS:
        out.add("vec__" + vec_name.replace(".", "__"))
    return out


def encode_layer_glimmer(L: int, H: dict, state: dict, st: GlimmerLayers, K: int, search, table32: dict, res: dict, CODES: Path) -> str:
    rec = res.setdefault("body", {})
    save = {}
    t0 = time.perf_counter()
    line = []
    for g in st.groups(L):
        for name in g:
            full = f"layers.{L}.{name}"
            Wb = state[name + ".weight"]
            Wp = Wb.to(device="cuda", dtype=torch.float32).contiguous()
            m, n = Wp.shape
            # k_proj / v_proj have 2 kv heads x 128 = 256 rows, which is
            # not a multiple of 512, so the output-side H512 rotation
            # does not apply.  They are encoded input-side only
            # (rot_out=None), the same way the qwen4 converter encodes
            # its small index matrices.  Every other matrix is
            # two-sided.
            has_rot_out = (m % 512 == 0)
            si = torch.from_numpy(sign_vectors(n, m if has_rot_out else 0)[0]).cuda()
            so = torch.from_numpy(sign_vectors(n, m)[1]).cuda() if has_rot_out else None
            Wr = rotate_weight(Wp, si, so)
            del Wp
            hi0 = rotate_stat(H["HI0"][H["grp"][name]].cuda().float().contiguous(), si).double()
            hi1 = rotate_stat(H["HI1"][name].cuda().float().contiguous(), si).double()
            ho1 = rotate_stat(H["HO1"][name].cuda().float().contiguous(), so).double() if has_rot_out else None
            key = name.replace(".", "__")
            save[key + "__shape"] = np.array([m, n], np.int64)
            save[key + "__rot_out"] = np.array([1 if has_rot_out else 0], np.int64)
            sym, sc, r = encode_body_matrix(Wr, hi0, hi1, ho1, search, table32[K], K, m)
            rec.setdefault(full, {})[str(K)] = r
            save[f"{key}__sym{K}"] = sym
            save[f"{key}__sc{K}"] = sc
            line.append(f"{name.split('.')[-1]} K{K} {r['p_in']:.5f}/{r['p_two']:.5f}{' FALLBACK' if 'fallback' in r else ''}")
            del Wr, hi0, hi1, ho1, sym, sc
            torch.cuda.empty_cache()
    for ck_name, vec_name in SMALL_TENSORS:
        v = state[ck_name].to(torch.bfloat16).contiguous()
        save["vec__" + vec_name.replace(".", "__")] = v.view(torch.int16).numpy()
    f = CODES / f"layer_{L:02d}.npz"
    tmp = f.with_name(f.name + ".tmp.npz")
    np.savez(tmp, **save)
    tmp.replace(f)
    return f"encode {time.perf_counter() - t0:.0f}s, error in/two-sided: {', '.join(line)}"


def convert_embedding_glimmer(work: Path, ckpt: StreamingGlimmerCheckpoint, log: Log, search, tables: dict, K: int = 6, chunk: int = 8192):
    out = work / "codes" / f"embed_tokens_k{K}.npz"
    if out.exists():
        log.say(f"[embedding K={K}] already encoded")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    res = log.load()
    t0 = time.perf_counter()
    W = ckpt.get_embed_tokens()  # [202048, 6656] bf16
    V, n = W.shape
    si = torch.from_numpy(sign_vectors(n, 0)[0]).cuda()
    table = torch.from_numpy(tables[K].view(np.float16).astype(np.float32).reshape(-1, 2)).cuda()
    sym = np.empty((V, n // 2), sym_dtype(K))
    sc = np.empty(V, np.uint16)
    num = den = 0.0
    with torch.inference_mode():
        for r0 in range(0, V, chunk):
            r1 = min(V, r0 + chunk)
            wp = W[r0:r1].cuda().float()
            wr = fwht512_rows(wp, si)
            s16 = row_scale16_direct(wr)
            s = s16.float()
            inv = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
            q = torch.empty_like(wr)
            for b0 in range(0, n, T):
                z = (wr[:, b0 : b0 + T] * inv[:, None]).contiguous()
                sb = search(z, None, table, K, 0)
                sym[r0:r1, b0 // 2 : b0 // 2 + STEPS] = sb.cpu().numpy().astype(sym_dtype(K))
                q[:, b0 : b0 + T] = decode_block(sb.long(), table, s, K)
            sc[r0:r1] = s16.cpu().numpy().view(np.uint16)
            q_unrot = fwht512_rows(q, si, inverse=True)
            d = q_unrot - wp
            num += float((d.double() ** 2).sum())
            den += float((wp.double() ** 2).sum())
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, sym=sym, sc=sc, shape=np.array([V, n], np.int64), K=np.array([K], np.int64))
    tmp.replace(out)
    res[f"embedding_k{K}"] = dict(K=K, rel_mse=num / den, seconds=time.perf_counter() - t0)
    log.save(res)
    log.say(f"[embedding] K {K}, relative squared error {num / den:.5f} ({time.perf_counter() - t0:.0f}s)")


def convert_head_glimmer(work: Path, ckpt: StreamingGlimmerCheckpoint, log: Log, search, tables: dict, K: int = 6, chunk: int = 8192):
    out = work / "codes" / f"lm_head_k{K}.npz"
    if out.exists():
        log.say(f"[head K={K}] already encoded")
        return
    stat_path = work / "ckpt" / "final_stat.pt"
    if not stat_path.exists():
        raise SystemExit(f"{stat_path} missing: run body forward/gradients first")
    res = log.load()
    t0 = time.perf_counter()
    Hm = torch.load(stat_path, weights_only=True).to(device="cuda", dtype=torch.float32).contiguous()
    n = Hm.shape[0]
    W = ckpt.get_lm_head()  # separate head [202048, 6656]
    V, n0 = W.shape
    si = torch.from_numpy(sign_vectors(n, 0)[0]).cuda()
    Hd = rotate_stat(Hm, si).double()
    table = torch.from_numpy(tables[K].view(np.float16).astype(np.float32).reshape(-1, 2)).cuda()
    Cm, fbs = input_side(Hd, TAPS, DAMP_IN)
    sym = np.empty((V, n // 2), sym_dtype(K))
    sc = np.empty(V, np.uint16)
    num = den = mse_n = mse_d = 0.0
    with torch.inference_mode():
        for r0 in range(0, V, chunk):
            r1 = min(V, r0 + chunk)
            wp = W[r0:r1].cuda().float()
            wr = fwht512_rows(wp, si)
            s16 = row_scale16_direct(wr)
            sb, q = encode_rows(wr, Cm, fbs, search, table, K, TAPS, s16)
            sym[r0:r1] = sb.cpu().numpy().astype(sym_dtype(K))
            sc[r0:r1] = s16.cpu().numpy().view(np.uint16)
            d = (q - wr).double()
            wd = wr.double()
            num += float(((d @ Hd) * d).sum())
            den += float(((wd @ Hd) * wd).sum())
            mse_n += float((d * d).sum())
            mse_d += float((wd * wd).sum())
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, sym=sym, sc=sc, shape=np.array([V, n], np.int64), K=np.array([K], np.int64), proxy=np.array([num / den]))
    tmp.replace(out)
    res[f"head_k{K}"] = dict(K=K, p_in=num / den, rel_mse=mse_n / mse_d, seconds=time.perf_counter() - t0)
    log.save(res)
    log.say(f"[head] K {K}, error {num / den:.5f}, rel_mse {mse_n / mse_d:.5f} ({time.perf_counter() - t0:.0f}s)")


def convert_body_glimmer(a, ckpt: StreamingGlimmerCheckpoint, log: Log, search, tables: dict):
    work = Path(a.work)
    CK, CODES = work / "ckpt", work / "codes"
    CK.mkdir(parents=True, exist_ok=True)
    CODES.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    res = log.load()
    table32 = {k: torch.from_numpy(tables[k].view(np.float16).astype(np.float32).reshape(-1, 2)).cuda() for k in (6, 8)}
    K = int(a.bits)

    def done(L: int) -> bool:
        return codes_have(CODES / f"layer_{L:02d}.npz", layer_keys(L))

    if all(done(L) for L in range(NLAYERS)):
        log.say(f"[body] all {NLAYERS} layers already encoded")
        return

    ids = torch.from_numpy(np.load(a.calibration).astype(np.int64))
    NCAL = ids.shape[0]
    assert ids.shape[1] == WINDOW and NCAL % 2 == 0
    ids_sha = hashlib.sha256(ids.numpy().astype("<i4").tobytes()).hexdigest()
    res["calibration"] = dict(file=Path(a.calibration).name, windows=NCAL, ids_sha256_int32=ids_sha)
    res["environment"] = environment()
    res["search"] = getattr(search, "name", "?")
    res["settings"] = dict(K=K, hidden=HIDDEN, ffn=FFN, taps=TAPS, damp_in=DAMP_IN, damp_out=DAMP_OUT,
                           label_seed=LABEL_SEED, sign_seed=SIGN_SEED, segment=SEGMENT)
    log.save(res)
    log.say(f"=== glimmer convert: {NCAL} windows, K={K}, search={res['search']}; layers done {sum(done(L) for L in range(NLAYERS))}/{NLAYERS} ===")

    prefetcher = AsyncLayerPrefetcher(ckpt)
    try:
        def ck(i: int) -> Path:
            return CK / f"h_{i:02d}.pt"

        gpath = CK / "g_resume.pt"
        B = None
        if gpath.exists():
            g = torch.load(gpath, weights_only=True)
            if g.get("ids_sha256_int32") != ids_sha:
                raise SystemExit(f"checkpoints in {CK} were made with different calibration windows")
            B, G = int(g["bottom"]), g["G"]
            del g
            assert all(ck(i).exists() for i in range(0, B, SEGMENT))
            log.say(f"[body] resume from layer {B}")

        st = GlimmerLayers(ckpt)
        if B is None:
            start_i = 0
            existing_h = sorted(int(p.stem.split("_")[1]) for p in CK.glob("h_*.pt"))
            if existing_h and all(ck(k).exists() for k in range(0, max(existing_h) + 1, SEGMENT)):
                start_i = max(existing_h)
                bank = torch.load(ck(start_i), weights_only=True)
                log.say(f"[body] Pass A resuming from saved h_{start_i:02d}.pt")
            else:
                emb = ckpt.get_embed_tokens()
                bank = normed_embedding(ids, emb.cuda())
                del emb
            prefetcher.request([start_i, start_i + 1, start_i + 2, start_i + 3])
            with torch.no_grad():
                for i in range(start_i, NLAYERS):
                    prefetcher.request([i + 2, i + 3, i + 4])
                    if i % SEGMENT == 0 and not ck(i).exists():
                        save_atomic(bank, ck(i))
                    keep = (i >= 36) and (shutil.disk_usage(str(work.anchor or "D:\\")).free >= (12 << 30))
                    layer = st.layer(ckpt.layer_state(i, keep_on_disk=keep), i)
                    for w in range(0, NCAL, 2):
                        bank[w : w + 2].copy_(st.forward(layer, bank[w : w + 2].cuda(), i).cpu())
                    del layer
                    torch.cuda.empty_cache()
                    if (i + 1) % 12 == 0:
                        log.say(f"[body] forward layer {i + 1}/{NLAYERS} ({time.perf_counter() - t0:.0f}s)")
            assert bool(torch.isfinite(bank).all())
            log.say(f"[body] forward through all {NLAYERS} layers done ({time.perf_counter() - t0:.0f}s)")
            G, stat = head_gradients_glimmer(ckpt, st, bank)
            del bank
            gc.collect()
            save_atomic(stat, CK / "final_stat.pt")
            B = NLAYERS
            save_atomic(dict(bottom=B, G=G, ids_sha256_int32=ids_sha), gpath)
            log.say(f"[body] top gradients & final_stat saved ({time.perf_counter() - t0:.0f}s)")

        # Encode heads right away once final_stat exists!
        for hk in (6, 8):
            convert_head_glimmer(work, ckpt, log, search, tables, K=hk)

        segments = 0
        while B > 0:
            # No time limit: the operator runs this unattended, so it
            # must finish all 13 segments in one invocation.  A
            # `STOP` file in the work folder still stops cleanly
            # between segments, and a crash resumes from the last
            # saved `g_resume.pt`.
            if (work / "STOP").exists() or (a.max_segments and segments >= a.max_segments):
                log.say(f"=== stopping cleanly before layer {B - 1} (re-run to continue) ===")
                return
            s0 = B - SEGMENT
            prefetcher.request(list(range(s0, B)) + list(range(max(0, s0 - SEGMENT), s0)))
            t1 = time.perf_counter()
            tmp_seg = CK / "seg_tmp"
            tmp_seg.mkdir(parents=True, exist_ok=True)
            cur = torch.load(ck(s0), weights_only=True)
            with torch.no_grad():
                for i in range(s0, B - 1):
                    layer = st.layer(ckpt.layer_state(i, keep_on_disk=True), i)
                    for w in range(0, NCAL, 2):
                        cur[w : w + 2].copy_(st.forward(layer, cur[w : w + 2].cuda(), i).cpu())
                    del layer
                    torch.cuda.empty_cache()
                    if i + 1 < B - 1:
                        save_atomic(cur, tmp_seg / f"seg_{i + 1:02d}.pt")
            log.say(f"[layers {s0}-{B - 1}] segment inputs ready ({time.perf_counter() - t1:.0f}s)")

            for L in range(B - 1, s0 - 1, -1):
                t2 = time.perf_counter()
                if L == B - 1:
                    h_t, cur = cur, None
                elif L == s0:
                    h_t = torch.load(ck(s0), weights_only=True)
                else:
                    sp = tmp_seg / f"seg_{L:02d}.pt"
                    h_t = torch.load(sp, weights_only=True)
                    try:
                        sp.unlink()
                    except OSError:
                        pass
                hin_list = [h_t[w : w + 1] for w in range(NCAL)]
                state = ckpt.layer_state(L, keep_on_disk=False)
                layer = st.layer({k: v.clone() for k, v in state.items()}, L)
                layer.requires_grad_(False)
                H, G = layer_stats_glimmer(st, L, layer, hin_list, G)
                del layer, hin_list, h_t
                gc.collect()
                torch.cuda.empty_cache()
                ts = time.perf_counter() - t2
                if done(L):
                    msg = "already encoded"
                else:
                    msg = encode_layer_glimmer(L, H, state, st, K, search, table32, res, CODES)
                log.save(res)
                log.say(f"[layer {L:02d}] stats {ts:.0f}s; {msg}")
                del H, state
                gc.collect()
                torch.cuda.empty_cache()

            B = s0
            save_atomic(dict(bottom=B, G=G, ids_sha256_int32=ids_sha), gpath)
            try:
                ck(s0).unlink()
            except OSError:
                pass
            segments += 1
            log.say(f"[layers {s0}-{s0 + SEGMENT - 1}] done ({time.perf_counter() - t1:.0f}s; run {time.perf_counter() - t0:.0f}s)")

        res["body_seconds"] = res.get("body_seconds", 0) + time.perf_counter() - t0
        log.save(res)
        log.say(f"[body] ALL {NLAYERS} layers encoded! ({time.perf_counter() - t0:.0f}s)")
    finally:
        prefetcher.close()


def assemble_glimmer(work: Path, ckpt: StreamingGlimmerCheckpoint, out_path: Path, body_K: int = 6, emb_K: int = 6, head_K: int = 6):
    CODES = work / "codes"
    cfg = ckpt.config
    names = body_names_glimmer()
    tables = load_tables()
    rec = json.loads((work / "convert.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(out_path.name + ".partial")
    w = Writer(partial)
    tensors, vectors = [], []

    z, zL = None, None
    for name in names:
        L = int(name.split(".")[1])
        key = name.split(".", 2)[2].replace(".", "__")
        if zL != L:
            if z is not None:
                z.close()
            z, zL = np.load(CODES / f"layer_{L:02d}.npz"), L
        rows, cols = (int(x) for x in z[key + "__shape"])
        has_rot_out = bool(z[key + "__rot_out"][0]) if key + "__rot_out" in z.files else (rows % 512 == 0)
        words = pack_warp(z[f"{key}__sym{body_K}"], rows, cols, body_K).astype("<u4")
        stream_off = w.section(words)
        lut_off = w.section(tables[body_K].astype("<u2"))
        scale_off = w.section(z[f"{key}__sc{body_K}"].astype("<u2"))
        tensors.append(dict(
            name=name, role="body", rows=rows, cols=cols, physical_rows=rows, l=STATE_BITS, d=2, t=T, bits=body_K,
            start="zero", layout="warp", rot_in=rotation(cols // 512, 0),
            rot_out=rotation(rows // 512, cols) if has_rot_out else None,
            lut_off=lut_off, scale_off=scale_off, stream_off=stream_off, stream_bytes=int(words.nbytes),
            rar=None, bias_off=0, proxy=float(rec["body"][name][str(body_K)]["p_in"]), encoder="yskn",
        ))
        del words
    if z is not None:
        z.close()

    # lm_head (separate head, not tied)
    zh = np.load(CODES / f"lm_head_k{head_K}.npz")
    words = pack_warp(zh["sym"], VOCAB, HIDDEN, head_K).astype("<u4")
    stream_off = w.section(words)
    lut_off = w.section(tables[head_K].astype("<u2"))
    scale_off = w.section(zh["sc"].astype("<u2"))
    tensors.append(dict(
        name="lm_head", role="head", rows=VOCAB, cols=HIDDEN, physical_rows=VOCAB, l=STATE_BITS, d=2, t=T, bits=head_K,
        start="zero", layout="warp", rot_in=rotation(HIDDEN // 512, 0), rot_out=None,
        lut_off=lut_off, scale_off=scale_off, stream_off=stream_off, stream_bytes=int(words.nbytes),
        rar=None, bias_off=0, proxy=float(zh["proxy"][0]), encoder="yskn",
    ))
    del words

    # embed_tokens
    ze = np.load(CODES / f"embed_tokens_k{emb_K}.npz")
    words = pack_row(ze["sym"], VOCAB, HIDDEN, emb_K).astype("<u4")
    tensors.append(dict(
        name="embed_tokens", role="embedding", rows=VOCAB, cols=HIDDEN, physical_rows=VOCAB, l=STATE_BITS, d=2, t=T, bits=emb_K,
        start="zero", layout="row", rot_in=rotation(HIDDEN // 512, 0), rot_out=None,
        stream_off=w.section(words), stream_bytes=int(words.nbytes),
        lut_off=w.section(tables[emb_K].astype("<u2")), scale_off=w.section(ze["sc"].astype("<u2")),
        rar=None, bias_off=0, encoder="yskn",
    ))
    del words

    # Small vectors saved inside layer_{L:02d}.npz
    for i in range(NLAYERS):
        with np.load(CODES / f"layer_{i:02d}.npz") as zl:
            for _, vec_name in SMALL_TENSORS:
                arr = zl["vec__" + vec_name.replace(".", "__")]
                vectors.append(dict(name=f"layers.{i}.{vec_name}", off=w.section(arr), n=int(arr.size), dtype="bf16"))

    fnorm = ckpt.get_final_norm().to(torch.bfloat16).contiguous().view(torch.int16).numpy()
    vectors.append(dict(name="norm", off=w.section(fnorm), n=int(fnorm.size), dtype="bf16"))

    model_hdr = dict(
        arch="glimmer",
        layers=NLAYERS,
        hidden=HIDDEN,
        logical_hidden=HIDDEN,
        ffn=FFN,
        heads=cfg["num_attention_heads"],
        kv_heads=cfg["num_key_value_heads"],
        head_dim=cfg["head_dim"],
        sliding_window=cfg["sliding_window"],
        vocab=VOCAB,
        eps=cfg["rms_norm_eps"],
        post_norm_eps=cfg["post_norm_eps"],
        qk_scale_factor=cfg["qk_scale_factor"],
        output_multiplier=OUTPUT_MULTIPLIER,
        final_logit_softcapping=SOFTCAP,
        rope_theta=float(cfg["rope_parameters"]["rope_theta"]),
        layer_rope_theta=list(cfg["layer_rope_theta"]),
        layer_types=list(cfg["layer_types"]),
        tie_embeddings=False,
        source=ckpt.source_name(),
    )
    data_sha = w.finish(dict(model=model_hdr, tensors=tensors, vectors=vectors))
    partial.replace(out_path)
    receipt = dict(
        file=out_path.name,
        bytes=out_path.stat().st_size,
        gib=round(out_path.stat().st_size / (1024 ** 3), 3),
        sha256=sha256_file(out_path),
        data_sha256=data_sha,
        body_bits=body_K,
        head_bits=head_K,
        embedding_bits=emb_K,
        seconds=round(time.perf_counter() - t0, 1),
    )
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def selftest_glimmer(ckpt: StreamingGlimmerCheckpoint, search, tables: dict, cal_path: Path):
    """Gate check: NativeSearch bit-exactness + 3-bit K=6 quantisation on real
    glimmer layers 0 (sliding, RoPE) and 3 (full_attention, NoPE)."""
    print("=== selftest_glimmer ===", flush=True)
    table32 = {k: torch.from_numpy(tables[k].view(np.float16).astype(np.float32).reshape(-1, 2)).cuda() for k in (6, 8)}
    gen = torch.Generator(device="cpu").manual_seed(20261129)
    for K in (6, 8):
        z = torch.randn((32, T), generator=gen).cuda().contiguous()
        x = search(z, None, table32[K], K, 0)
        y = TS.reference_search(z, None, table32[K], K, 0)
        assert bool((x == y).all()), f"NativeSearch mismatch at K={K}"
    print("[ok] NativeSearch matches reference_search bit-for-bit on K=6, K=8", flush=True)

    st = GlimmerLayers(ckpt)
    cal = torch.from_numpy(np.load(cal_path)[:4].astype(np.int64))
    emb = ckpt.get_embed_tokens()
    h_in = normed_embedding(cal, emb.cuda())
    del emb
    torch.cuda.empty_cache()

    for li in (0, 3):
        state = ckpt.layer_state(li, keep_on_disk=True)
        layer = st.layer({k: v.clone() for k, v in state.items()}, li)
        layer.requires_grad_(False)
        with torch.no_grad():
            y_ref = st.forward(layer, h_in[:2].cuda(), li).cpu()
        G_dummy = [torch.randn_like(h_in[w : w + 1]) * 0.01 for w in range(4)]
        H, _ = layer_stats_glimmer(st, li, layer, [h_in[w : w + 1] for w in range(4)], G_dummy)
        # Move the layer to CPU and free the GPU before the Cholesky
        # in encode_body_matrix (6656x6656 double needs ~0.35 GiB per
        # matrix; keeping the layer on GPU alongside them OOMs).
        layer.cpu()
        del G_dummy
        gc.collect()
        torch.cuda.empty_cache()

        for name in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj"):
            Wb = state[name + ".weight"]
            m, n = Wb.shape
            Wp = Wb.to(device="cuda", dtype=torch.float32).contiguous()
            si, so = (torch.from_numpy(s).cuda() for s in sign_vectors(n, m))
            Wr = rotate_weight(Wp, si, so)
            del Wp
            hi0 = rotate_stat(H["HI0"][H["grp"][name]].cuda().float().contiguous(), si).double()
            hi1 = rotate_stat(H["HI1"][name].cuda().float().contiguous(), si).double()
            ho1 = rotate_stat(H["HO1"][name].cuda().float().contiguous(), so).double()
            sym, s16_bits, r = encode_body_matrix(Wr, hi0, hi1, ho1, search, table32[6], 6, m)
            del Wr, hi0, hi1, ho1
            s_t = torch.from_numpy(s16_bits.view(np.float16).astype(np.float32)).cuda()
            sym_t = torch.from_numpy(sym.astype(np.int64)).cuda()
            Qr = torch.empty((m, n), device="cuda", dtype=torch.float32)
            for b0 in range(0, n, T):
                Qr[:, b0 : b0 + T] = decode_block(sym_t[:, b0 // 2 : b0 // 2 + STEPS], table32[6], s_t, 6)
            Q_unrot = inverse_rotate(Qr, si, so).to(torch.bfloat16).cpu()
            layer.get_submodule(name).weight.data.copy_(Q_unrot)
            del Qr, Q_unrot, s_t, sym_t, si, so
            torch.cuda.empty_cache()
            print(f"  layer {li} {name}: K=6 p_in={r['p_in']:.5f} p_two={r['p_two']:.5f}", flush=True)
            assert r["p_in"] < 0.04, f"unexpectedly large p_in={r['p_in']}"

        layer.cuda()
        with torch.no_grad():
            y_q = st.forward(layer, h_in[:2].cuda(), li).cpu()
        cos = torch.nn.functional.cosine_similarity(y_ref.float().reshape(-1, HIDDEN), y_q.float().reshape(-1, HIDDEN), dim=-1).mean().item()
        print(f"[ok] layer {li} ({ckpt.config['layer_types'][li]}) 3-bit K=6 output cosine similarity = {cos:.6f}", flush=True)
        assert cos > 0.995
        del layer, state, H
        torch.cuda.empty_cache()
    print("=== selftest_glimmer PASSED ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["selftest", "convert", "assemble"])
    ap.add_argument("--root", default="D:/yasakani-glimmer/glimmer_30b")
    ap.add_argument("--work", default="D:/yasakani-glimmer/glimmer_30b/work_k6")
    ap.add_argument("--calibration", default="D:/yasakani-glimmer/glimmer_30b/calibration_glimmer.npy")
    ap.add_argument("--native", default="tools/convert/native/build/bin/yskn_trellis.dll")
    ap.add_argument("--bits", type=int, default=6)
    ap.add_argument("--head-bits", type=int, default=6)
    ap.add_argument("--embedding-bits", type=int, default=6)
    ap.add_argument("--max-segments", type=int, default=0)
    ap.add_argument("--out", default="D:/yasakani-glimmer/glimmer_30b/pack/glimmer_30b_k6.yskn")
    a = ap.parse_args()

    root = Path(a.root)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    log = Log(work)
    ckpt = StreamingGlimmerCheckpoint(root / "meta", root / "layer_cache")
    search = TS.load(a.native, allow_reference=False, say=log.say)
    tables = load_tables()

    if a.cmd == "selftest":
        selftest_glimmer(ckpt, search, tables, Path(a.calibration))
    elif a.cmd == "convert":
        convert_embedding_glimmer(work, ckpt, log, search, tables, K=a.embedding_bits)
        convert_body_glimmer(a, ckpt, log, search, tables)
    elif a.cmd == "assemble":
        assemble_glimmer(work, ckpt, Path(a.out), body_K=a.bits, emb_K=a.embedding_bits, head_K=a.head_bits)


if __name__ == "__main__":
    main()
