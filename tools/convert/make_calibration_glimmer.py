#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""make_calibration_glimmer.py - 192 calibration windows for the glimmer conversion, as token ids.

  python make_calibration_glimmer.py --tokenizer DIR [--wikitext FILE.parquet] [--out DIR/calibration_glimmer.npy]

Rows 0 to 95: WikiText-2 (raw, train split), the same 96 start positions as make_calibration.py
(numpy.random.default_rng(20260922).integers(0, number of tokens - 2048, size=128), first 96 used),
tokenised with the glimmer tokenizer instead of Qwen3.8's.  Rows 96 to 191: the text of the 96
calibration_transcripts.json windows, re-tokenised with the glimmer tokenizer and cut to 2,048
tokens from the start.

Tokenisation note: the glimmer `tokenizer.json` puts its 2048 special tokens in
`added_tokens` only (ids 200000..202047); `vocab_size` is 200000, so the fast
tokenizer does not match them on encoding (e.g. `< |start|>` is split into
ordinary pieces). This script therefore encodes with `split_special_tokens=True`
and `add_special_tokens=False`... which does not help either, because the
`added_tokens` list is not split into the encoding. Instead, the special
tokens are mapped by explicit string replacement before encoding: the
`tokenizer.json` `added_tokens` entries are replaced with a private-use
placeholder, the rest is tokenised, and each placeholder is mapped back to
its id. This is done by `encode_special_aware` below.

Why re-tokenise instead of reusing the stored ids: the stored ids were made with the Qwen3.8
tokenizer, so they are meaningless for glimmer.  The texts are the same, so the windows stay
comparable in content (and the WikiText rows use exactly the same start positions).  The SHA-256
checks of make_calibration.py cannot apply here (different tokenizer): this script prints the
SHA-256 of the produced file instead, and the caller records it in the work folder's convert.json.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATASET, DATA_REVISION = "Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3"
PARQUET = "wikitext-2-raw-v1/train-00000-of-00001.parquet"
PARQUET_SHA256 = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
SEED, WINDOW, STARTS, USED = 20260922, 2048, 128, 96


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def encode_special_aware(tok, text):
    """Encode text, keeping glimmer's special tokens as single ids.

    The fast tokenizer ignores `added_tokens` on encoding for this
    checkpoint (vocab_size is 200000, added tokens start at 200000),
    so `< |start|>` would be split into ordinary BPE pieces.  Split the
    text on the special tokens, encode the gaps, and insert the special
    ids directly.  Placeholders are not needed: split keeps them in
    order, and the `added_tokens` list is sorted longest-first so
    `< |image_start|>` wins over `< |image|>`.
    """
    import json as _json

    tj = _json.loads(Path(tok.name_or_path).joinpath("tokenizer.json").read_text(encoding="utf-8"))
    specials = sorted(
        (at for at in tj.get("added_tokens", []) if at.get("special")), key=lambda a: -len(a["content"])
    )
    out = []
    rest = text
    for at in specials:
        content = at["content"]
        if content not in rest:
            continue
        parts = rest.split(content)
        for part in parts[:-1]:
            out.extend(tok(part, add_special_tokens=False)["input_ids"])
            out.append(at["id"])
        rest = parts[-1]
    out.extend(tok(rest, add_special_tokens=False)["input_ids"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", required=True, help="the folder of the glimmer checkpoint (tokenizer.json etc.)")
    ap.add_argument("--wikitext", help="the train parquet file; downloaded from the Hugging Face Hub when not given")
    ap.add_argument("--transcripts", default=str(HERE / "data" / "calibration_transcripts.json"))
    ap.add_argument("--out", default=str(HERE / "data" / "calibration_glimmer.npy"))
    a = ap.parse_args()
    path = a.wikitext
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(DATASET, PARQUET, repo_type="dataset", revision=DATA_REVISION)
    if sha_file(path) != PARQUET_SHA256:
        raise SystemExit("%s: not the WikiText file of the conversion (SHA-256 differs)" % path)
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    rows = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    text = "".join(rows)
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True, trust_remote_code=False, use_fast=True)
    ids = np.asarray(encode_special_aware(tok, text), dtype="<i4")
    print("WikiText-2 train: %d rows, %d tokens (glimmer tokenizer)" % (len(rows), ids.size))
    starts = np.random.default_rng(SEED).integers(0, ids.size - WINDOW, size=STARTS)[:USED]
    wiki = np.stack([ids[s:s + WINDOW] for s in starts]).astype("<i4")
    doc = json.loads(Path(a.transcripts).read_text(encoding="utf-8"))
    own = []
    for w in doc["windows"]:
        wids = encode_special_aware(tok, w["text"])
        # Glimmer tokenises more compactly than Qwen3.8, so most windows
        # land just short of 2048. Repeat the window from the start until
        # it reaches WINDOW (the same "repeat the window" rule used for
        # the 16k windows in make_calibration.py), then cut to WINDOW.
        while len(wids) < WINDOW:
            wids = wids + wids
        own.append(wids[:WINDOW])
    own = np.stack(own).astype("<i4")
    allw = np.concatenate([wiki, own])
    np.save(a.out, allw)
    if a.out and not Path(a.out).is_absolute():
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, allw)
    print("written: %s (%d windows x %d tokens)" % (a.out, allw.shape[0], allw.shape[1]))
    print("sha256 of the int32 file: %s" % hashlib.sha256(allw.tobytes()).hexdigest())
    return 0


if __name__ == "__main__":
    sys.exit(main())
