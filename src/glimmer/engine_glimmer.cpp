// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "engine_glimmer.hpp"
#include "glimmer_kernels.hpp"
#include "signs.hpp"
#include "devmem.hpp"
#include "gpu_caps.hpp"
#include "core/utf8_path.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#ifndef _WIN32
#define _fseeki64 fseeko
#define _ftelli64 ftello
#endif

namespace yskn {

thread_local int g_pdl_rows = 1;
bool pdl_enabled() {
  static const bool on = [] { const char* e = std::getenv("YSKN_NO_PDL"); return !(e && e[0] == '1'); }();
  static const int max_m = [] { const char* e = std::getenv("YSKN_PDL_MAX_M"); return e ? std::atoi(e) : 16; }();
  return on && g_pdl_rows <= max_m && gpu_sm90_features();
}

// Host-stub forward declarations for the 13-CTA cooperative RMSNorm kernels in glimmer_kernels.cu,
// used solely to query real per-SM/CU resident occupancy via cudaOccupancyMaxActiveBlocksPerMultiprocessor.
// MSVC includes pointer __restrict qualifiers in C++ name mangling, so match glimmer_kernels.cu exactly.
#if defined(_MSC_VER)
#define YSKN_GLM_RESTRICT __restrict
#else
#define YSKN_GLM_RESTRICT __restrict__
#endif

void glm_embed_ln1_a8_13_kernel(
    const uint32_t* YSKN_GLM_RESTRICT codes, int K, const uint16_t* YSKN_GLM_RESTRICT lut16,
    const uint16_t* YSKN_GLM_RESTRICT scale16, const int8_t* YSKN_GLM_RESTRICT emb_sg,
    const int* YSKN_GLM_RESTRICT d_toks, float* YSKN_GLM_RESTRICT h,
    const uint16_t* YSKN_GLM_RESTRICT ln1, float eps, const int8_t* YSKN_GLM_RESTRICT q_sg_in,
    int8_t* YSKN_GLM_RESTRICT qx, float* YSKN_GLM_RESTRICT alpha,
    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep);

void glm_post_attn_pre_mlp_a8_13_kernel(
    long long* YSKN_GLM_RESTRICT ao, const float* YSKN_GLM_RESTRICT us,
    const float* YSKN_GLM_RESTRICT tau_o, const int8_t* YSKN_GLM_RESTRICT sg_o_out,
    float* YSKN_GLM_RESTRICT h, const uint16_t* YSKN_GLM_RESTRICT post_attn_ln,
    const uint16_t* YSKN_GLM_RESTRICT pre_ffn_ln, float post_eps, float eps,
    const int8_t* YSKN_GLM_RESTRICT sg_gu_in, int8_t* YSKN_GLM_RESTRICT qx,
    float* YSKN_GLM_RESTRICT alpha, float* norm_ss, unsigned* norm_cnt,
    unsigned* norm_ep, int M);

void glm_post_mlp_next_ln_a8_13_kernel(
    long long* YSKN_GLM_RESTRICT ad, const float* YSKN_GLM_RESTRICT us,
    const float* YSKN_GLM_RESTRICT tau_d, const int8_t* YSKN_GLM_RESTRICT sg_d_out,
    float* YSKN_GLM_RESTRICT h, const uint16_t* YSKN_GLM_RESTRICT post_ffn_ln, float post_eps,
    const uint16_t* YSKN_GLM_RESTRICT next_ln, float eps, const int8_t* YSKN_GLM_RESTRICT sg_next_in,
    int8_t* YSKN_GLM_RESTRICT qx, float* YSKN_GLM_RESTRICT alpha,
    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int M);

#undef YSKN_GLM_RESTRICT

namespace {

template <class T2>
T2* dz_glm(size_t bytes) {
  T2* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) throw std::runtime_error("EngineGlimmer: cudaMalloc failed");
  cudaMemset(p, 0, bytes);
  cudaDeviceSynchronize();
  return p;
}

void upload_glm(void* dst, const void* src, size_t bytes) {
  const cudaError_t e = copy_weight_to_device(dst, src, bytes);
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGlimmer: weight upload failed: ") + cudaGetErrorString(e));
}

struct GlmGraphCaptureGuard {
  cudaStream_t st = nullptr;
  bool capturing = false;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;

  explicit GlmGraphCaptureGuard(cudaStream_t s) : st(s) {}

  void begin(cudaStreamCaptureMode mode, const char* where) {
    const cudaError_t e = cudaStreamBeginCapture(st, mode);
    if (e != cudaSuccess) {
      throw std::runtime_error(std::string(where) + ": cudaStreamBeginCapture failed: " + cudaGetErrorString(e));
    }
    capturing = true;
  }

  void end_and_instantiate(const char* where) {
    capturing = false;
    const cudaError_t ec = cudaStreamEndCapture(st, &graph);
    if (ec != cudaSuccess) {
      if (graph) { (void)cudaGraphDestroy(graph); graph = nullptr; }
      throw std::runtime_error(std::string(where) + ": cudaStreamEndCapture failed: " + cudaGetErrorString(ec));
    }
    const cudaError_t ei = cudaGraphInstantiate(&exec, graph, 0);
    if (graph) { (void)cudaGraphDestroy(graph); graph = nullptr; }
    if (ei != cudaSuccess) {
      exec = nullptr;
      throw std::runtime_error(std::string(where) + ": cudaGraphInstantiate failed: " + cudaGetErrorString(ei));
    }
  }

  cudaGraphExec_t release_exec() noexcept {
    cudaGraphExec_t out = exec;
    exec = nullptr;
    return out;
  }

  ~GlmGraphCaptureGuard() noexcept {
    if (capturing && st) {
      cudaGraph_t discarded = nullptr;
      (void)cudaStreamEndCapture(st, &discarded);
      if (discarded) (void)cudaGraphDestroy(discarded);
    }
    if (graph) { (void)cudaGraphDestroy(graph); graph = nullptr; }
    if (exec) { (void)cudaGraphExecDestroy(exec); exec = nullptr; }
  }
};

constexpr int GLM_PIN_IDS = 0, GLM_PIN_AM = 2048, GLM_PIN_TI = 4096, GLM_PIN_VT = 22528, GLM_PIN_N = 23040;
constexpr int GLM_PINF_TV = 0, GLM_PINF_NLL = 16384, GLM_PINF_N = 18432;
constexpr int GLM_HEAD_NONE = 0, GLM_HEAD_LAST = 1, GLM_HEAD_ALL = 2;

int glm_nw_override(const std::string& name, int cols, int* out_big = nullptr) {
  (void)cols;
  auto ends = [&](const char* s) {
    const size_t n = std::strlen(s);
    return name.size() >= n && name.compare(name.size() - n, n, s) == 0;
  };
  if (name == "lm_head") { if (out_big) *out_big = 2; return 6; }
  if (ends("self_attn.q_proj") || ends("self_attn.k_proj") || ends("self_attn.v_proj") ||
      ends("self_attn.gate_proj")) { if (out_big) *out_big = 4; return 4; }
  if (ends("self_attn.o_proj")) { if (out_big) *out_big = 6; return 6; }
  if (ends("mlp.gate_proj") || ends("mlp.up_proj")) { if (out_big) *out_big = 3; return 5; }
  if (ends("mlp.down_proj")) { if (out_big) *out_big = 9; return 9; }
  return 0;
}

}  // namespace

DevTensor EngineGlimmer::up(const std::string& name, int force_workers) {
  const TensorDesc& d = m_.c.tensor(name);
  int nw_big = 0;
  if (!force_workers) force_workers = glm_nw_override(name, d.cols, &nw_big);
  DevTensor t = m_.upload_linear(d, 1, want_, force_workers);
  if (t.tile_k || t.dev.tile_u4off) throw std::runtime_error("EngineGlimmer: RAR tensors not supported (" + name + ")");
  if (t.part) { cudaFree(t.part); t.part = nullptr; }
  const size_t sz = lnord_bytes(t.dev.N, t.dev.Kc, t.bits);
  if (cudaMalloc(&t.lno, sz) != cudaSuccess) throw std::runtime_error("EngineGlimmer: out of memory (LNORD " + name + ")");
  lnord_build(t.frag, t.dev.N, t.dev.Kc, t.bits, t.lno, st_);
  cudaStreamSynchronize(st_);
  cudaFree(t.frag); t.frag = nullptr; t.dev.frag = nullptr; t.dev.lno = t.lno;
  t.nw_big = nw_big;
  lno_bytes_ += sz;
  return t;
}

uint16_t* EngineGlimmer::vec(const std::string& name, size_t n) {
  const VectorDesc& v = m_.c.vector(name);
  if ((size_t)v.n != n || v.dtype != "bf16") {
    throw std::runtime_error("EngineGlimmer vector " + name + ": expected bf16 [" + std::to_string(n) + "]");
  }
  uint16_t* d = nullptr;
  if (cudaMalloc(&d, n * 2) != cudaSuccess) throw std::runtime_error("EngineGlimmer: out of memory (" + name + ")");
  try { upload_glm(d, m_.c.at<uint16_t>(v.off), n * 2); } catch (...) { cudaFree(d); throw; }
  return d;
}

EngineGlimmer::EngineGlimmer(const std::string& path, int max_ctx, int flags) : flags_(flags) {
  DevMemScope dm_scope(this);
  struct CtorCleanupGuard {
    EngineGlimmer* self = nullptr;
    bool committed = false;
    ~CtorCleanupGuard() noexcept {
      if (!committed && self) self->release_resources();
    }
  } ctor_guard{this, false};
  if (cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking) != cudaSuccess || !st_) {
    st_ = nullptr;
    throw std::runtime_error("EngineGlimmer: cudaStreamCreateWithFlags failed");
  }

  auto ienv = [](const char* k, int d) { const char* e = std::getenv(k); return (e && e[0]) ? std::atoi(e) : d; };

  int dev = 0; cudaGetDevice(&dev);
  m_.c.open(path); m_.cfg = m_.c.model; const ModelDesc& c = m_.cfg;
  if (c.arch != "glimmer") throw std::runtime_error("EngineGlimmer: unsupported arch " + c.arch);
  const json& J = m_.c.raw.at("model");
  if (c.hidden != GLM_H || c.ffn != GLM_FFN || c.heads != GLM_NH || c.kv_heads != GLM_KV ||
      c.head_dim != GLM_HD) {
    throw std::runtime_error("EngineGlimmer: built for Muse Glimmer shapes (hidden 6656, ffn 19968, 32 heads, 2 KV heads, head_dim 128)");
  }
  V_ = c.vocab; H_ = c.hidden; F_ = c.ffn; nlayers_ = c.layers; eps_ = c.eps;
  post_eps_ = J.value("post_norm_eps", 1e-8f);
  qk_scale_ = J.value("qk_scale_factor", 3.87f);
  output_multiplier_ = J.value("output_multiplier", 0.19611613513818404f);
  softcap_ = J.value("final_logit_softcapping", 20.0f);
  rope_theta_ = (float)c.rope_theta;

  max_ctx_ = ((std::max(max_ctx, 2048) + 63) / 64) * 64;
  m_.max_ctx = max_ctx_;
  cudaDeviceGetAttribute(&m_.sm_count, cudaDevAttrMultiProcessorCount, dev);
  want_ = m_.sm_count * 8;
  if (const int w = ienv("YSKN_GLM_WANT", 0); w > 0) want_ = w;

  const json& types = J.at("layer_types");
  if ((int)types.size() != nlayers_) throw std::runtime_error("EngineGlimmer: layer_types size mismatch");
  const json& rope_thetas = J.at("layer_rope_theta");
  if ((int)rope_thetas.size() != nlayers_) throw std::runtime_error("EngineGlimmer: layer_rope_theta size mismatch");
  L_.resize(nlayers_);

  int n_full = 0;
  for (int l = 0; l < nlayers_; ++l) {
    if (types[l].get<std::string>() == "full_attention") ++n_full;
  }
  n_full_ = n_full;
  n_sliding_ = nlayers_ - n_full;
  const size_t sl_stride = (size_t)GLM_KV * GLM_KV_RING * GLM_HD;
  size_t kv_bytes = 0;
  uint16_t* sl_kv_pool = nullptr;
  if (n_sliding_ > 0) {
    // sl_stride covers one ring (GLM_KV heads x GLM_KV_RING slots x GLM_HD).
    // Each sliding layer owns two such rings (K and V), addressed by
    // (2*sl_idx) and (2*sl_idx+1) rings.
    const size_t sl_bytes = (size_t)n_sliding_ * 2 * sl_stride * sizeof(uint16_t);
    sl_kv_pool = dz_glm<uint16_t>(sl_bytes);
    kv_bytes += sl_bytes;
  }

  int sl_idx = 0;
  for (int l = 0; l < nlayers_; ++l) {
    GLMLayer& Y = L_[l];
    const std::string p = "layers." + std::to_string(l) + ".";
    Y.full = types[l].get<std::string>() == "full_attention";
    Y.rope = rope_thetas[l].get<double>() != 0.0;
    Y.q = up(p + "self_attn.q_proj");
    Y.k = up(p + "self_attn.k_proj");
    Y.v = up(p + "self_attn.v_proj");
    Y.sgate = up(p + "self_attn.gate_proj");
    Y.o = up(p + "self_attn.o_proj");
    Y.gate = up(p + "mlp.gate_proj");
    Y.up = up(p + "mlp.up_proj");
    Y.down = up(p + "mlp.down_proj");

    Y.ln1 = vec(p + "input_layernorm", H_);
    Y.post_attn_ln = vec(p + "post_attention_layernorm", H_);
    Y.pre_ffn_ln = vec(p + "pre_feedforward_layernorm", H_);
    Y.post_ffn_ln = vec(p + "post_feedforward_layernorm", H_);

    if (!Y.full) {
      Y.kc = sl_kv_pool + (size_t)(2 * sl_idx) * sl_stride;
      Y.vc = sl_kv_pool + (size_t)(2 * sl_idx + 1) * sl_stride;
      ++sl_idx;
    } else {
      const size_t rows = (size_t)GLM_KV * max_ctx_;
      Y.kf = dz_glm<uint16_t>(rows * GLM_HD * sizeof(uint16_t));
      Y.vf = dz_glm<uint16_t>(rows * GLM_HD * sizeof(uint16_t));
      kv_bytes += rows * 2 * GLM_HD * sizeof(uint16_t);
    }
  }

  head_ = up("lm_head");
  fnorm_ = vec("norm", H_);

  // Coded embedding (row layout)
  {
    const TensorDesc& d = m_.c.tensor("embed_tokens");
    const size_t nwords = (size_t)V_ * (H_ / 256) * 4 * d.bits;
    if (d.role != "embedding" || d.layout != "row" || d.rows != V_ || d.cols != H_ || d.bits > 8) {
      throw std::runtime_error("EngineGlimmer: unsupported embed_tokens layout");
    }
    emb_K_ = d.bits;
    emb_codes_ = dz_glm<uint32_t>(nwords * 4); upload_glm(emb_codes_, m_.c.at<uint32_t>(d.stream_off), nwords * 4);
    emb_lut_ = dz_glm<uint16_t>(4096 * 2 * 2); upload_glm(emb_lut_, m_.c.at<uint16_t>(d.lut_off), 4096 * 2 * 2);
    emb_sc_ = dz_glm<uint16_t>((size_t)V_ * 2); upload_glm(emb_sc_, m_.c.at<uint16_t>(d.scale_off), (size_t)V_ * 2);
    const std::vector<int8_t> sg = sign_stream_rule(d.rot_in.rule, d.rot_in.sign_seed, d.rot_in.sign_offset, (size_t)H_);
    emb_sg_ = dz_glm<int8_t>((size_t)H_);
    cudaMemcpy(emb_sg_, sg.data(), (size_t)H_, cudaMemcpyHostToDevice);
  }

  // Exact-sum int64 partial accumulators (Mmax_ = 64; prefill runs in slices of Mmax_)
  {
    auto n64 = [&](const DevTensor& t) { return (size_t)Mmax_ * t.dev.N; };
    size_t need = 0;
    for (const GLMLayer& Y : L_) {
      const size_t qkv = n64(Y.q) + n64(Y.k) + n64(Y.v) + n64(Y.sgate);
      need = std::max({need, qkv, n64(Y.o), n64(Y.gate) + n64(Y.up), n64(Y.down)});
    }
    part_i64_ = need;
    part_ = dz_glm<long long>(need * sizeof(long long));
    for (GLMLayer& Y : L_) {
      Y.q.part = reinterpret_cast<float*>(part_);
      Y.k.part = reinterpret_cast<float*>(part_ + n64(Y.q));
      Y.v.part = reinterpret_cast<float*>(part_ + n64(Y.q) + n64(Y.k));
      Y.sgate.part = reinterpret_cast<float*>(part_ + n64(Y.q) + n64(Y.k) + n64(Y.v));
      Y.o.part = reinterpret_cast<float*>(part_);
      Y.gate.part = reinterpret_cast<float*>(part_);
      Y.up.part = reinterpret_cast<float*>(part_ + n64(Y.gate));
      Y.down.part = reinterpret_cast<float*>(part_);
    }
    head_part_ = dz_glm<long long>((size_t)Mmax_ * V_ * sizeof(long long));
    head_.part = reinterpret_cast<float*>(head_part_);
  }

  const int M = Pmax_;
  // Query true resident occupancy across the three 13-CTA spin-barrier RMSNorm kernels (256 threads/CTA).
  // Assuming 5 CTA/SM deadlocks AMD RDNA 3/4 GPUs where 256-thread max residency is <= 2 CTA/CU.
  {
    int b0 = 0, b1 = 0, b2 = 0;
    const bool ok0 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b0, glm_embed_ln1_a8_13_kernel, 256, 0) == cudaSuccess && b0 > 0;
    const bool ok1 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b1, glm_post_attn_pre_mlp_a8_13_kernel, 256, 0) == cudaSuccess && b1 > 0;
    const bool ok2 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b2, glm_post_mlp_next_ln_a8_13_kernel, 256, 0) == cudaSuccess && b2 > 0;
    cudaGetLastError();
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)
    const int fallback_blk = 1;
#else
    const int fallback_blk = 5;
#endif
    int occ_blk = fallback_blk;
    if (ok0 || ok1 || ok2) {
      occ_blk = std::min({ok0 ? b0 : fallback_blk, ok1 ? b1 : fallback_blk, ok2 ? b2 : fallback_blk});
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(YSKN_HIP)
    // Reserve 1 CTA/CU headroom on AMD RDNA WGP scheduling when occupancy >= 2 so 13-CTA barriers never stall.
    const int eff_blk = (occ_blk > 1) ? (occ_blk - 1) : occ_blk;
    max_co_m_ = std::max(0, std::min(Pmax_, (m_.sm_count * eff_blk) / GLM_NBLK));
#else
    // Keep NVIDIA RTX 30/40/50 & V100 behavior identical (capped at 5 CTA/SM matching __launch_bounds__(256, 5)).
    const int eff_blk = std::min(occ_blk, 5);
    max_co_m_ = std::max(0, std::min(Pmax_, (m_.sm_count * eff_blk) / GLM_NBLK));
#endif
  }
  // Debug escape hatch: YSKN_GLM_NO13 forces the single-CTA row fallback for
  // every 13-CTA norm kernel, so a fault in the cross-CTA barrier is told apart
  // from a fault in the GEMV / post kernels (debug only; default unchanged).
  if (const char* e = std::getenv("YSKN_GLM_NO13")) {
    if (e[0] == '1') max_co_m_ = 0;
  }
  std::fprintf(stderr, "[glimmer] max_co_m_=%d (13-CTA norm kernels %s for M=%d)\n", max_co_m_,
               max_co_m_ > 0 ? "enabled" : "disabled", Mmax_);
  norm_ss_ = dz_glm<float>((size_t)M * 32 * sizeof(float));
  norm_cnt_ = dz_glm<unsigned>((size_t)M * sizeof(unsigned));
  norm_ep_ = dz_glm<unsigned>((size_t)M * sizeof(unsigned));
  h_ = dz_glm<float>((size_t)M * H_ * 4);
  us_ = dz_glm<float>((size_t)M * 4);
  qx_ = dz_glm<int8_t>((size_t)M * F_);
  alpha_ = dz_glm<float>((size_t)M * (F_ / 512) * 4);
  q16_ = dz_glm<uint16_t>((size_t)M * GLM_NH * GLM_HD * 2);

  // Attention partials are indexed [Mmax, GLM_SPLITS, GLM_NH, (GLM_HD)].
  // dz_glm takes a byte size (see h_/qx_ above), so each entry costs 4 bytes.
  const size_t pm_bytes = (size_t)Mmax_ * GLM_SPLITS * GLM_NH * sizeof(float);
  const size_t pacc_bytes = (size_t)Mmax_ * GLM_SPLITS * GLM_NH * GLM_HD * sizeof(float);
  pm_ = dz_glm<float>(pm_bytes);
  pl_ = dz_glm<float>(pm_bytes);
  pacc_ = dz_glm<float>(pacc_bytes);
  if (const char* de = std::getenv("YSKN_GLM_DEBUG"); de && de[0] != '\0' && de[0] != '0' && std::atoi(de) >= 2) {
    std::fprintf(stderr, "[glimmer][dbg] partials: pm_bytes=%zu pacc_bytes=%zu pm=%p pl=%p pacc=%p pm->pl=%zd pl->pacc=%zd\n",
                 pm_bytes, pacc_bytes, (const void*)pm_, (const void*)pl_, (const void*)pacc_,
                 (const char*)pl_ - (const char*)pm_, (const char*)pacc_ - (const char*)pl_);
    std::fflush(stderr);
  }

  inv_freq_ = dz_glm<float>(64 * 4);
  launch_glm_init_rope(inv_freq_, rope_theta_, st_);

  logits_ = dz_glm<float>((size_t)HM_ * V_ * 4);
  blk_val_ = dz_glm<float>((size_t)HM_ * 256 * 4);
  blk_idx_ = dz_glm<int>((size_t)HM_ * 256 * 4);
  blk_max_ = dz_glm<float>((size_t)HM_ * 256 * 4);
  blk_sum_ = dz_glm<float>((size_t)HM_ * 256 * 4);
  tk_val_ = dz_glm<float>((size_t)HM_ * 256 * 8 * 4);
  tk_idx_ = dz_glm<int>((size_t)HM_ * 256 * 8 * 4);
  top_val_ = dz_glm<float>((size_t)M * 8 * 4);
  top_idx_ = dz_glm<int>((size_t)M * 8 * 4);

  d_pos_ = dz_glm<int>(4);
  d_toks_ = dz_glm<int>((size_t)M * 4);
  d_next8_ = dz_glm<int>((size_t)M * 4);
  d_target8_ = dz_glm<int>((size_t)M * 4);
  d_nll8_ = dz_glm<float>((size_t)M * 4);
  am_cnt_ = dz_glm<unsigned>((size_t)HM_ * 4);
  tk_cnt_ = dz_glm<unsigned>((size_t)HM_ * 4);
  kj_cnt_ = dz_glm<unsigned>((size_t)HM_ * 4);

  d_smp_ = dz_glm<Q35SmpParams>(sizeof(Q35SmpParams));
  kj_val_ = dz_glm<float>((size_t)HM_ * 256 * Q35_SMP_K * 4);
  kj_idx_ = dz_glm<int>((size_t)HM_ * 256 * Q35_SMP_K * 4);
  cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);

  if (cudaMallocHost(&h_pin_, (size_t)GLM_PIN_N * 4) != cudaSuccess || !h_pin_) {
    h_pin_ = nullptr;
    throw std::runtime_error("EngineGlimmer: cudaMallocHost(h_pin_) failed");
  }
  if (cudaMallocHost(&h_pinf_, (size_t)GLM_PINF_N * 4) != cudaSuccess || !h_pinf_) {
    h_pinf_ = nullptr;
    throw std::runtime_error("EngineGlimmer: cudaMallocHost(h_pinf_) failed");
  }

  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGlimmer load: ") + cudaGetErrorString(e));
  size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot);
  std::fprintf(stderr, "[glimmer] %d layers loaded (%d sliding + %d full), LNORD %.2f GB, KV %.2f GB, free %.1f / %.1f GB\n",
               nlayers_, n_sliding_, n_full_, lno_bytes_ / 1e9, kv_bytes / 1e9, fr / 1e9, tot / 1e9);
  ctor_guard.committed = true;
}

EngineGlimmer::~EngineGlimmer() {
  release_resources();
}

void EngineGlimmer::release_resources() noexcept {
  if (st_) (void)cudaStreamSynchronize(st_);
  drop_graphs();
  for (GLMLayer& Y : L_) {
    for (DevTensor* t : {&Y.q, &Y.k, &Y.v, &Y.sgate, &Y.o, &Y.gate, &Y.up, &Y.down}) {
      if (t->lno) { (void)cudaFree(t->lno); t->lno = nullptr; }
      if (t->lut8) { (void)cudaFree(t->lut8); t->lut8 = nullptr; }
      if (t->tau) { (void)cudaFree(t->tau); t->tau = nullptr; }
      if (t->tile_off) { (void)cudaFree(t->tile_off); t->tile_off = nullptr; }
      if (t->tile_k) { (void)cudaFree(t->tile_k); t->tile_k = nullptr; }
      if (t->signs_in) { (void)cudaFree(t->signs_in); t->signs_in = nullptr; }
      if (t->signs_out) { (void)cudaFree(t->signs_out); t->signs_out = nullptr; }
      if (t->qm_in) { (void)cudaFree(t->qm_in); t->qm_in = nullptr; }
      if (t->frag) { (void)cudaFree(t->frag); t->frag = nullptr; }
    }
    for (uint16_t** p : {&Y.ln1, &Y.post_attn_ln, &Y.pre_ffn_ln, &Y.post_ffn_ln}) {
      if (*p) { (void)cudaFree(*p); *p = nullptr; }
    }
    for (uint16_t** p : {&Y.kf, &Y.vf}) {
      if (*p) { (void)cudaFree(*p); *p = nullptr; }
    }
  }
  if (head_.lno) { (void)cudaFree(head_.lno); head_.lno = nullptr; }
  if (head_.lut8) { (void)cudaFree(head_.lut8); head_.lut8 = nullptr; }
  if (head_.tau) { (void)cudaFree(head_.tau); head_.tau = nullptr; }
  if (head_.tile_off) { (void)cudaFree(head_.tile_off); head_.tile_off = nullptr; }
  if (head_.tile_k) { (void)cudaFree(head_.tile_k); head_.tile_k = nullptr; }
  if (head_.signs_in) { (void)cudaFree(head_.signs_in); head_.signs_in = nullptr; }
  if (head_.signs_out) { (void)cudaFree(head_.signs_out); head_.signs_out = nullptr; }
  if (head_.qm_in) { (void)cudaFree(head_.qm_in); head_.qm_in = nullptr; }
  if (head_.frag) { (void)cudaFree(head_.frag); head_.frag = nullptr; }
  if (fnorm_) { (void)cudaFree(fnorm_); fnorm_ = nullptr; }
  if (emb_codes_) { (void)cudaFree(emb_codes_); emb_codes_ = nullptr; }
  if (emb_lut_) { (void)cudaFree(emb_lut_); emb_lut_ = nullptr; }
  if (emb_sc_) { (void)cudaFree(emb_sc_); emb_sc_ = nullptr; }
  if (emb_sg_) { (void)cudaFree(emb_sg_); emb_sg_ = nullptr; }
  if (part_) { (void)cudaFree(part_); part_ = nullptr; }
  if (head_part_) { (void)cudaFree(head_part_); head_part_ = nullptr; }
  if (norm_ss_) { (void)cudaFree(norm_ss_); norm_ss_ = nullptr; }
  if (norm_cnt_) { (void)cudaFree(norm_cnt_); norm_cnt_ = nullptr; }
  if (norm_ep_) { (void)cudaFree(norm_ep_); norm_ep_ = nullptr; }
  if (h_) { (void)cudaFree(h_); h_ = nullptr; }
  if (us_) { (void)cudaFree(us_); us_ = nullptr; }
  if (qx_) { (void)cudaFree(qx_); qx_ = nullptr; }
  if (alpha_) { (void)cudaFree(alpha_); alpha_ = nullptr; }
  if (q16_) { (void)cudaFree(q16_); q16_ = nullptr; }
  if (pm_) { (void)cudaFree(pm_); pm_ = nullptr; }
  if (pl_) { (void)cudaFree(pl_); pl_ = nullptr; }
  if (pacc_) { (void)cudaFree(pacc_); pacc_ = nullptr; }
  if (inv_freq_) { (void)cudaFree(inv_freq_); inv_freq_ = nullptr; }
  if (logits_) { (void)cudaFree(logits_); logits_ = nullptr; }
  if (blk_val_) { (void)cudaFree(blk_val_); blk_val_ = nullptr; }
  if (blk_idx_) { (void)cudaFree(blk_idx_); blk_idx_ = nullptr; }
  if (blk_max_) { (void)cudaFree(blk_max_); blk_max_ = nullptr; }
  if (blk_sum_) { (void)cudaFree(blk_sum_); blk_sum_ = nullptr; }
  if (tk_val_) { (void)cudaFree(tk_val_); tk_val_ = nullptr; }
  if (tk_idx_) { (void)cudaFree(tk_idx_); tk_idx_ = nullptr; }
  if (top_val_) { (void)cudaFree(top_val_); top_val_ = nullptr; }
  if (top_idx_) { (void)cudaFree(top_idx_); top_idx_ = nullptr; }
  if (d_pos_) { (void)cudaFree(d_pos_); d_pos_ = nullptr; }
  if (d_toks_) { (void)cudaFree(d_toks_); d_toks_ = nullptr; }
  if (d_next8_) { (void)cudaFree(d_next8_); d_next8_ = nullptr; }
  if (d_target8_) { (void)cudaFree(d_target8_); d_target8_ = nullptr; }
  if (d_nll8_) { (void)cudaFree(d_nll8_); d_nll8_ = nullptr; }
  if (am_cnt_) { (void)cudaFree(am_cnt_); am_cnt_ = nullptr; }
  if (tk_cnt_) { (void)cudaFree(tk_cnt_); tk_cnt_ = nullptr; }
  if (kj_cnt_) { (void)cudaFree(kj_cnt_); kj_cnt_ = nullptr; }
  if (d_smp_) { (void)cudaFree(d_smp_); d_smp_ = nullptr; }
  if (kj_val_) { (void)cudaFree(kj_val_); kj_val_ = nullptr; }
  if (kj_idx_) { (void)cudaFree(kj_idx_); kj_idx_ = nullptr; }
  if (suppressed_) { (void)cudaFree(suppressed_); suppressed_ = nullptr; }
  if (h_pin_) { (void)cudaFreeHost(h_pin_); h_pin_ = nullptr; }
  if (h_pinf_) { (void)cudaFreeHost(h_pinf_); h_pinf_ = nullptr; }
  devmem_release(this);
  if (st_) { (void)cudaStreamDestroy(st_); st_ = nullptr; }
}

void EngineGlimmer::drop_graphs() {
  for (auto& kv : pgraph_) cudaGraphExecDestroy(kv.second);
  pgraph_.clear();
}

static void check_state_cuda(cudaError_t status, const char* where) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}

void EngineGlimmer::reset() {
  check_state_cuda(cudaStreamSynchronize(st_), "EngineGlimmer::reset");
  pos_ = 0; last_M_ = 0;
  launch_set_int(d_pos_, 0, st_);
  check_state_cuda(cudaGetLastError(), "EngineGlimmer::reset");
  auto zero = [&](void* dst, size_t bytes) {
    check_state_cuda(cudaMemsetAsync(dst, 0, bytes, st_), "EngineGlimmer::reset");
  };
  zero(part_, part_i64_ * sizeof(long long));
  zero(head_part_, (size_t)Mmax_ * V_ * sizeof(long long));
  zero(norm_cnt_, (size_t)Pmax_ * sizeof(unsigned));
  zero(norm_ep_, (size_t)Pmax_ * sizeof(unsigned));
  check_state_cuda(cudaStreamSynchronize(st_), "EngineGlimmer::reset");
}

int EngineGlimmer::xw_pick(const GemvLaunch& P, int cols_per_cta, int slots) {
  const int G = P.seg[0].t.Kc / 512;
  std::vector<int> key{G, cols_per_cta, slots};
  std::vector<int> ctas;
  for (int s = 0; s < P.n_seg; ++s) {
    const int c = (P.seg[s].t.N + cols_per_cta - 1) / cols_per_cta;
    ctas.push_back(c);
    key.push_back(c);
  }
  const auto it = xw_pick_cache_.find(key);
  if (it != xw_pick_cache_.end()) return it->second;
  int best = 1;
  double best_t = 1e300;
  for (int nw = 1; nw <= G; ++nw) {
    std::vector<double> h((size_t)std::max(1, slots), 0.0);
    auto later = [](double a, double b) { return a > b; };
    long long n = 0;
    for (int w = 0; w < nw; ++w) {
      const double work = (double)((G - w + nw - 1) / nw);
      for (int c : ctas) {
        for (int i = 0; i < c; ++i) {
          std::pop_heap(h.begin(), h.end(), later);
          h.back() += work;
          std::push_heap(h.begin(), h.end(), later);
          ++n;
        }
      }
    }
    const double span = *std::max_element(h.begin(), h.end());
    const double waves = (double)((n + slots - 1) / std::max(1, slots));
    const double t = span + 0.08 * waves;
    if (t < best_t - 1e-9) { best_t = t; best = nw; }
  }
  xw_pick_cache_.emplace(key, best);
  return best;
}

void EngineGlimmer::gemv_xsm(std::initializer_list<DevTensor*> ts, int M, const char* dbg_name) {
  if (dbg_name && dbg_stage_global_ >= 3)
    std::fprintf(stderr, "[glimmer][dbg] gemv_xsm %s M=%d\n", dbg_name, M);
  const int in_cols = (*ts.begin())->dev.Kc;
  // Width-invariant exact-sum execution: M <= 16 uses launch_lnord,
  // M = 17..64 uses launch_lnord_xw on Volta/AMD HIP and launch_pfa_xw on Ampere+.
  for (int r0 = 0; r0 < M; r0 += 64) {
    const int mr = std::min(64, M - r0);
    GemvLaunch P{};
    P.M = mr;
    P.stage_bytes = 0;
    for (DevTensor* t : ts) {
      const int ctas = (t->dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
      float* p_off = reinterpret_cast<float*>(reinterpret_cast<long long*>(t->part) + (size_t)r0 * t->dev.N);
      P.seg[P.n_seg] = GemvSeg{t->dev, p_off, P.n_ctas};
      if (mr <= 16 && mr >= 4 && t->nw_big > 0) P.seg[P.n_seg].t.n_workers = t->nw_big;
      P.max_workers = std::max(P.max_workers, P.seg[P.n_seg].t.n_workers);
      P.n_seg++;
      P.n_ctas += ctas;
    }
    P.qx = qx_ + (size_t)r0 * in_cols;
    P.alpha = alpha_ + (size_t)r0 * (in_cols / 512);
    P.xsum = 1;
    P.us_out = us_ + r0;
    if (mr <= 16) {
      launch_lnord(P, st_);
    } else {
      const int nw = xw_pick(P, 64, 2 * m_.sm_count);
      P.max_workers = 0;
      for (int s = 0; s < P.n_seg; ++s) {
        P.seg[s].t.n_workers = std::min(nw, P.seg[s].t.Kc / 512);
        P.max_workers = std::max(P.max_workers, P.seg[s].t.n_workers);
      }
      if (gpu_volta_path()) launch_lnord_xw(P, st_);
      else launch_pfa_xw(P, 4, st_);
    }
  }
}

void EngineGlimmer::head_rows(int row0, int rows, bool advance, bool topk, bool nll) {
  GemvLaunch P{};
  P.M = rows;
  P.stage_bytes = 0;
  P.seg[0] = GemvSeg{head_.dev, head_.part, 0};
  if (rows >= 4 && head_.nw_big > 0) P.seg[0].t.n_workers = head_.nw_big;
  P.n_seg = 1;
  P.n_ctas = (head_.dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
  P.max_workers = P.seg[0].t.n_workers;
  P.qx = qx_ + (size_t)row0 * H_;
  P.alpha = alpha_ + (size_t)row0 * (H_ / 512);
  P.xsum = 1;
  P.us_out = us_ + row0;
  launch_lnord(P, st_);

  const bool adv_g = advance && smp_ == 0;
  launch_glm_head_argmax(head_part_, us_, head_.tau, V_, softcap_, output_multiplier_,
                         suppress_on_ ? suppressed_ : nullptr, row0, rows,
                         logits_, d_next8_ + row0, blk_val_, blk_idx_, am_cnt_,
                         adv_g ? d_pos_ : nullptr, adv_g ? d_toks_ : nullptr, adv_g ? 1 : 0, st_);

  if (smp_ != 0) {
    Q35SmpArgs KA{logits_, V_, rows, row0, d_next8_ + row0, d_pos_, nullptr, d_smp_, kj_val_, kj_idx_, kj_cnt_};
    if (advance) { KA.adv_pos = d_pos_; KA.adv_tok = d_toks_; }
    if (topk && q35_smp2_on()) { KA.top_val = top_val_ + (size_t)row0 * 8; KA.top_idx = top_idx_ + (size_t)row0 * 8; }
    launch_q35_smp(KA, st_);
  }
  if (topk && !(smp_ != 0 && q35_smp2_on())) {
    TopkArgs TA{logits_, V_, tk_val_, tk_idx_, top_val_ + (size_t)row0 * 8, top_idx_ + (size_t)row0 * 8, rows};
    TA.cnt = tk_cnt_;
    launch_topk8(TA, st_);
  }
  if (nll) {
    launch_nll(NllArgs{logits_, V_, d_target8_ + row0, d_nll8_ + row0, blk_max_, blk_sum_, rows}, st_);
  }
}

void EngineGlimmer::pass_body(int M, bool advance, int head_mode, bool topk, bool nll) {
  g_pdl_rows = M;
  launch_glm_embed_ln1_a8(emb_codes_, emb_K_, emb_lut_, emb_sc_, emb_sg_, d_toks_, M, h_,
                          L_[0].ln1, eps_, L_[0].q.signs_in, qx_, alpha_,
                          norm_ss_, norm_cnt_, norm_ep_, max_co_m_, st_);
  const char* dbg_env = std::getenv("YSKN_GLM_DEBUG");
  const bool dbg = (dbg_env != nullptr) && dbg_env[0] != '\0' && dbg_env[0] != '0';
  // Stage granularity: 0 = every 4th layer, 1 = every layer, 2 = every stage
  // of layer 0 (embed / qkv gemv / q_post / kv_post / attn / gate gemv / comb /
  // o gemv / post_attn / gate-up gemv / silu / down gemv / post_mlp), 3 = also name GEMVs.
  const int dbg_stage = dbg_env ? std::atoi(dbg_env) : 0;
  dbg_stage_global_ = dbg_stage;
  auto dbg_sync = [&](const char* what) {
    if (!dbg) return;
    cudaStreamCaptureStatus cap;
    if (cudaStreamIsCapturing(st_, &cap) != cudaSuccess || cap == cudaStreamCaptureStatusActive)
      return;  // stream sync is forbidden during graph capture
    cudaError_t st = cudaStreamSynchronize(st_);
    std::fprintf(stderr, "[glimmer][dbg] %s (sync=%d %s)\n", what, (int)st,
                 cudaGetErrorString(st));
    std::fflush(stderr);
  };
  dbg_sync("pass_body start");
  if (dbg) std::fprintf(stderr, "[glimmer][dbg] pass_body M=%d head_mode=%d stage=%d\n", M, head_mode, dbg_stage);
  for (int l = 0; l < nlayers_; ++l) {
    if (dbg && (dbg_stage >= 1 && (l == 0 || l % 4 == 0 || l == nlayers_ - 1)))
      dbg_sync(("layer " + std::to_string(l) + "/" + std::to_string(nlayers_)).c_str());
    GLMLayer& Y = L_[l];
    // q/k/v and the attention gate share the post-input_layernorm A8 input.
    // GemvLaunch holds at most 3 segments, so gate goes in a second GEMV.
    gemv_xsm({&Y.q, &Y.k, &Y.v}, M, "qkv");
    if (dbg_stage >= 2 && l == 0) dbg_sync("L0 after qkv gemv");
    launch_glm_q_post(reinterpret_cast<long long*>(Y.q.part), us_, Y.q.tau, Y.q.signs_out,
                      eps_, qk_scale_, inv_freq_, Y.rope ? 1 : 0, d_pos_, M, q16_, st_);
    if (dbg_stage >= 2 && l == 0) dbg_sync("L0 after q_post");
    launch_glm_kv_post(reinterpret_cast<long long*>(Y.k.part), reinterpret_cast<long long*>(Y.v.part),
                       us_, Y.k.tau, Y.v.tau, eps_, inv_freq_, Y.rope ? 1 : 0, d_pos_, M,
                       Y.full ? 0 : 1, max_ctx_, Y.full ? Y.kf : Y.kc, Y.full ? Y.vf : Y.vc, st_);
    if (dbg_stage >= 2 && l == 0) {
      const size_t sl_stride = (size_t)GLM_KV * GLM_KV_RING * GLM_HD;
      std::fprintf(stderr, "[glimmer][dbg] L0 kv_post wrote ring slots 0..%d, kc=%p vc=%p q16=%p pm=%p pl=%p pacc=%p\n",
                   M - 1, (const void*)Y.kc, (const void*)Y.vc, (const void*)q16_,
                   (const void*)pm_, (const void*)pl_, (const void*)pacc_);
      std::fprintf(stderr, "[glimmer][dbg]   sl_stride=%zu kc->vc diff=%zd\n", sl_stride,
                   (const char*)Y.vc - (const char*)Y.kc);
    }
    if (dbg_stage >= 2 && l == 0) dbg_sync("L0 after kv_post");
    if (dbg_stage >= 2 && l == 0)
      std::fprintf(stderr, "[glimmer][dbg] L0 attn: full=%d kc=%p vc=%p kf=%p vf=%p q16=%p pm=%p pl=%p pacc=%p\n",
                   (int)Y.full, (const void*)Y.kc, (const void*)Y.vc, (const void*)Y.kf, (const void*)Y.vf,
                   (const void*)q16_, (const void*)pm_, (const void*)pl_, (const void*)pacc_);
    if (Y.full) {
      launch_glm_attn_full(q16_, Y.kf, Y.vf, d_pos_, M, max_ctx_, pm_, pl_, pacc_, st_);
    } else {
      launch_glm_attn_sl(q16_, Y.kc, Y.vc, d_pos_, M, pm_, pl_, pacc_, st_);
    }
    if (dbg_stage >= 2 && l == 0) dbg_sync("L0 after attn");
    gemv_xsm({&Y.sgate}, M, "sgate");
    launch_glm_attn_comb_gate_a8(reinterpret_cast<long long*>(Y.sgate.part), us_, Y.sgate.tau, Y.sgate.signs_out,
                                 pm_, pl_, pacc_, GLM_SPLITS, Y.o.signs_in, qx_, alpha_, M, st_);
    if (dbg_stage >= 2 && l == 0) dbg_sync("L0 after attn_comb_gate");

    gemv_xsm({&Y.o}, M, "o");
    if (dbg_stage >= 2 && l == 0) dbg_sync("L0 after o gemv");
    launch_glm_post_attn_pre_mlp_a8(reinterpret_cast<long long*>(Y.o.part), us_, Y.o.tau, Y.o.signs_out,
                                    h_, Y.post_attn_ln, Y.pre_ffn_ln, post_eps_, eps_, Y.gate.signs_in, qx_, alpha_,
                                    norm_ss_, norm_cnt_, norm_ep_, max_co_m_, M, st_);
    if (dbg_stage >= 2 && l == 0) dbg_sync("L0 after post_attn_pre_mlp");

    gemv_xsm({&Y.gate, &Y.up}, M, "gate_up");
    if (dbg_stage >= 2 && l == 0) dbg_sync("L0 after gate/up gemv");
    launch_glm_silu_mul_a8(reinterpret_cast<long long*>(Y.gate.part), reinterpret_cast<long long*>(Y.up.part),
                           us_, Y.gate.tau, Y.up.tau, Y.gate.signs_out, Y.up.signs_out, Y.down.signs_in, qx_, alpha_, M, st_);
    if (dbg_stage >= 2 && l == 0) dbg_sync("L0 after silu_mul");

    gemv_xsm({&Y.down}, M, "down");
    if (dbg_stage >= 2 && l == 0) dbg_sync("L0 after down gemv");
    const uint16_t* next_ln = (l + 1 < nlayers_) ? L_[l + 1].ln1 : nullptr;
    const int8_t* sg_next = (l + 1 < nlayers_) ? L_[l + 1].q.signs_in : head_.signs_in;
    launch_glm_post_mlp_next_ln_a8(reinterpret_cast<long long*>(Y.down.part), us_, Y.down.tau, Y.down.signs_out,
                                   h_, Y.post_ffn_ln, post_eps_, next_ln, eps_, sg_next, qx_, alpha_,
                                   norm_ss_, norm_cnt_, norm_ep_, max_co_m_, M, st_);
  }

  if (head_mode != GLM_HEAD_NONE) {
    launch_glm_final_norm_a8(h_, fnorm_, eps_, head_.signs_in, qx_, alpha_,
                             norm_ss_, norm_cnt_, norm_ep_, max_co_m_, M, st_);
    dbg_sync("after final_norm");
  }

  g_pdl_rows = std::min(M, HM_);
  if (head_mode == GLM_HEAD_LAST) {
    head_rows(M - 1, 1, advance, topk, nll);
  } else if (head_mode == GLM_HEAD_ALL) {
    for (int c0 = 0; c0 < M; c0 += 64) {
      const int mc = std::min(64, M - c0);
      if (mc <= HM_) {
        head_rows(c0, mc, advance && (c0 + mc == M), topk, nll);
      } else {
        GemvLaunch P{};
        P.M = mc;
        P.stage_bytes = 0;
        P.seg[0] = GemvSeg{head_.dev, head_.part, 0};
        P.n_seg = 1;
        P.n_ctas = (head_.dev.N / 64 + GEMV_WARPS - 1) / GEMV_WARPS;
        const int nw = xw_pick(P, 64, 2 * m_.sm_count);
        P.seg[0].t.n_workers = std::min(nw, head_.dev.Kc / 512);
        P.max_workers = P.seg[0].t.n_workers;
        P.qx = qx_ + (size_t)c0 * H_;
        P.alpha = alpha_ + (size_t)c0 * (H_ / 512);
        P.xsum = 1;
        P.us_out = us_ + c0;
        if (gpu_volta_path()) launch_lnord_xw(P, st_);
        else launch_pfa_xw(P, 4, st_);

        for (int s = 0; s < mc; s += HM_) {
          const int rows = std::min(HM_, mc - s);
          const int row0 = c0 + s;
          const bool adv_s = advance && (row0 + rows == M);
          const bool adv_g = adv_s && smp_ == 0;
          launch_glm_head_argmax(head_part_ + (size_t)s * V_, us_, head_.tau, V_, softcap_, output_multiplier_,
                                 suppress_on_ ? suppressed_ : nullptr, row0, rows,
                                 logits_, d_next8_ + row0, blk_val_, blk_idx_, am_cnt_,
                                 adv_g ? d_pos_ : nullptr, adv_g ? d_toks_ : nullptr, adv_g ? 1 : 0, st_);
          if (smp_ != 0) {
            Q35SmpArgs KA{logits_, V_, rows, row0, d_next8_ + row0, d_pos_, nullptr, d_smp_, kj_val_, kj_idx_, kj_cnt_};
            if (adv_s) { KA.adv_pos = d_pos_; KA.adv_tok = d_toks_; }
            if (topk && q35_smp2_on()) { KA.top_val = top_val_ + (size_t)row0 * 8; KA.top_idx = top_idx_ + (size_t)row0 * 8; }
            launch_q35_smp(KA, st_);
          }
          if (topk && !(smp_ != 0 && q35_smp2_on())) {
            TopkArgs TA{logits_, V_, tk_val_, tk_idx_, top_val_ + (size_t)row0 * 8, top_idx_ + (size_t)row0 * 8, rows};
            TA.cnt = tk_cnt_;
            launch_topk8(TA, st_);
          }
          if (nll) {
            launch_nll(NllArgs{logits_, V_, d_target8_ + row0, d_nll8_ + row0, blk_max_, blk_sum_, rows}, st_);
          }
        }
      }
    }
  }
}

void EngineGlimmer::run_pass(int M, bool advance, int head_mode, bool topk, bool nll, bool use_graph) {
  if (!use_graph || M > Mmax_ || nll) {
    pass_body(M, advance, head_mode, topk, nll);
    return;
  }
  const int key = M * 64 + head_mode * 8 + (advance ? 4 : 0) + (topk ? 2 : 0)
                  + (smp_ ? (1 << 20) : 0) + (suppress_on_ ? (1 << 21) : 0);
  auto it = pgraph_.find(key);
  if (it == pgraph_.end()) {
    GlmGraphCaptureGuard cg(st_);
    cg.begin(cudaStreamCaptureModeThreadLocal, "EngineGlimmer::run_pass");
    pass_body(M, advance, head_mode, topk, false);
    cg.end_and_instantiate("EngineGlimmer::run_pass");
    auto res = pgraph_.emplace(key, nullptr);
    res.first->second = cg.release_exec();
    it = res.first;
  }
  cudaGraphLaunch(it->second, st_);
}

int EngineGlimmer::prefill(const int32_t* ids, int n) {
  if (!ids || n < 1 || pos_ + n > max_ctx_) throw std::runtime_error("EngineGlimmer::prefill: bad length or context overflow");
  last_M_ = 0;
  int last_m = 0;
  for (int done = 0; done < n;) {
    check_prefill_cancel("prefill");
    const int m = std::min(Mmax_, n - done);
    const bool last = (done + m == n);
    std::memcpy(h_pin_ + GLM_PIN_IDS, ids + done, (size_t)m * 4);
    cudaMemcpyAsync(d_toks_, h_pin_ + GLM_PIN_IDS, (size_t)m * 4, cudaMemcpyHostToDevice, st_);
    launch_set_int(d_pos_, pos_, st_);
    run_pass(m, false, last ? GLM_HEAD_LAST : GLM_HEAD_NONE, false, false, false);
    pos_ += m;
    done += m;
    last_m = m;
    if (!last) {
      check_state_cuda(cudaStreamSynchronize(st_), "EngineGlimmer::prefill");
      check_prefill_cancel("prefill");
    }
  }
  cudaMemcpyAsync(h_pin_ + GLM_PIN_AM, d_next8_ + (last_m - 1), 4, cudaMemcpyDeviceToHost, st_);
  cudaMemcpyAsync(d_toks_, d_next8_ + (last_m - 1), 4, cudaMemcpyDeviceToDevice, st_);
  launch_set_int(d_pos_, pos_, st_);
  check_state_cuda(cudaStreamSynchronize(st_), "EngineGlimmer::prefill");
  check_prefill_cancel("prefill");
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGlimmer::prefill: ") + cudaGetErrorString(e));
  last_M_ = 0;
  return h_pin_[GLM_PIN_AM];
}

void EngineGlimmer::decode(int32_t* out, int steps) {
  if (steps < 0 || (steps > 0 && !out) || pos_ + steps > max_ctx_) throw std::runtime_error("EngineGlimmer::decode: context overflow");
  last_M_ = 0;
  launch_set_int(d_pos_, pos_, st_);
  for (int s = 0; s < steps; ++s) {
    run_pass(1, true, GLM_HEAD_LAST, false, false, true);
    cudaMemcpyAsync(h_pin_ + GLM_PIN_AM + (s % 1024), d_toks_, 4, cudaMemcpyDeviceToHost, st_);
    if ((s % 1024) == 1023 || s + 1 == steps) {
      cudaStreamSynchronize(st_);
      const int base = (s / 1024) * 1024, cnt = s - base + 1;
      std::memcpy(out + base, h_pin_ + GLM_PIN_AM, (size_t)cnt * 4);
    }
    ++pos_;
  }
  last_M_ = 0;
}

void EngineGlimmer::verify(const int32_t* ids, int M, int use_graph, int32_t* out_argmax, int32_t* top_ids, float* top_vals,
                           const int32_t* targets, float* out_nll) {
  if (!ids || M < 1 || M > Mmax_ || pos_ + M > max_ctx_) throw std::runtime_error("EngineGlimmer::verify: bad M or context overflow");
  last_M_ = 0;
  std::memcpy(h_pin_ + GLM_PIN_IDS, ids, (size_t)M * 4);
  cudaMemcpyAsync(d_toks_, h_pin_ + GLM_PIN_IDS, (size_t)M * 4, cudaMemcpyHostToDevice, st_);
  if (targets) {
    std::memcpy(h_pin_ + GLM_PIN_VT, targets, (size_t)M * 4);
    cudaMemcpyAsync(d_target8_, h_pin_ + GLM_PIN_VT, (size_t)M * 4, cudaMemcpyHostToDevice, st_);
  }
  launch_set_int(d_pos_, pos_, st_);
  run_pass(M, false, GLM_HEAD_ALL, top_ids != nullptr, targets != nullptr, use_graph != 0 && targets == nullptr);
  cudaMemcpyAsync(h_pin_ + GLM_PIN_AM, d_next8_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
  if (top_ids) cudaMemcpyAsync(h_pin_ + GLM_PIN_TI, top_idx_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
  if (top_vals) cudaMemcpyAsync(h_pinf_ + GLM_PINF_TV, top_val_, (size_t)M * 32, cudaMemcpyDeviceToHost, st_);
  if (out_nll) cudaMemcpyAsync(h_pinf_ + GLM_PINF_NLL, d_nll8_, (size_t)M * 4, cudaMemcpyDeviceToHost, st_);
  cudaStreamSynchronize(st_);
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGlimmer::verify: ") + cudaGetErrorString(e));
  if (out_argmax) std::memcpy(out_argmax, h_pin_ + GLM_PIN_AM, (size_t)M * 4);
  if (top_ids) std::memcpy(top_ids, h_pin_ + GLM_PIN_TI, (size_t)M * 32);
  if (top_vals) std::memcpy(top_vals, h_pinf_ + GLM_PINF_TV, (size_t)M * 32);
  if (out_nll) std::memcpy(out_nll, h_pinf_ + GLM_PINF_NLL, (size_t)M * 4);
  last_M_ = M;
}

void EngineGlimmer::commit(int n_accept) {
  if (last_M_ <= 0 || n_accept < 0 || n_accept >= last_M_) {
    throw std::runtime_error("EngineGlimmer::commit: n_accept out of range of the last verify pass");
  }
  if (pos_ + n_accept + 1 > max_ctx_) {
    throw std::runtime_error("EngineGlimmer::commit: context overflow");
  }
  pos_ += n_accept + 1;
  launch_set_int(d_pos_, pos_, st_);
  cudaMemcpyAsync(d_toks_, d_next8_ + n_accept, 4, cudaMemcpyDeviceToDevice, st_);
  const int last_s0 = ((last_M_ - 1) / HM_) * HM_;
  if (n_accept >= last_s0) {
    const int src_row = n_accept - last_s0;
    if (src_row != 0) {
      cudaMemcpyAsync(logits_, logits_ + (size_t)src_row * V_, (size_t)V_ * sizeof(float),
                      cudaMemcpyDeviceToDevice, st_);
    }
  } else {
    head_rows(n_accept, 1, false, false, false);
  }
  last_M_ = 0;
}

void EngineGlimmer::nll(const int32_t* ids, int n, float* out) {
  if (n < 2) return;
  if (!ids || !out || n - 1 > max_ctx_) throw std::runtime_error("EngineGlimmer::nll: bad args or context overflow");
  reset();
  int done = 0;
  while (done < n - 1) {
    const int rem = (n - 1) - done;
    int m = std::min(HM_, rem);
    if (rem > HM_ && rem - m == 1) m -= 1;
    std::vector<int32_t> dummy(m);
    verify(ids + done, m, 0, dummy.data(), nullptr, nullptr, ids + done + 1, out + done);
    pos_ += m;
    done += m;
  }
  last_M_ = 0;
}

void EngineGlimmer::logits(float* out) {
  cudaStreamSynchronize(st_);
  const int r = (last_M_ > 0 && last_M_ <= HM_) ? (last_M_ - 1) : 0;
  cudaMemcpy(out, logits_ + (size_t)r * V_, (size_t)V_ * 4, cudaMemcpyDeviceToHost);
}

void EngineGlimmer::logits_rows(int row0, int n, float* out) {
  if (row0 < 0 || n < 1 || row0 + n > HM_) throw std::runtime_error("logits_rows: out of range");
  cudaStreamSynchronize(st_);
  cudaMemcpy(out, logits_ + (size_t)row0 * V_, (size_t)n * V_ * 4, cudaMemcpyDeviceToHost);
}

int EngineGlimmer::state_hash(uint64_t* out, int max_out) {
  if (!out || max_out < 1) {
    throw std::runtime_error("EngineGlimmer::state_hash: invalid output buffer");
  }
  cudaStreamSynchronize(st_);
  auto fnv1a_raw = [](uint64_t h, const void* data, size_t nbytes) noexcept -> uint64_t {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nbytes; ++i) {
      h ^= static_cast<uint64_t>(p[i]);
      h *= 1099511628211ULL;
    }
    return h;
  };
  int n = 0;
  out[n++] = static_cast<uint64_t>(pos_);
  if (n < max_out) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_raw(h, "glimmer", 7);
    const int32_t meta[3] = {pos_, V_, max_ctx_};
    h = fnv1a_raw(h, meta, sizeof(meta));
    if (pos_ > 0) {
      std::vector<float> buf(static_cast<size_t>(V_));
      logits(buf.data());
      h = fnv1a_raw(h, buf.data(), buf.size() * sizeof(float));
    }
    out[n++] = h;
  }
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("EngineGlimmer::state_hash: ") + cudaGetErrorString(e));
  return n;
}

void EngineGlimmer::set_suppress(const int32_t* ids, int n) {
  DevMemScope dm_scope(this);
  drop_graphs();
  if (n <= 0 || !ids) { suppress_on_ = false; return; }
  if (!suppressed_) suppressed_ = dz_glm<uint8_t>((size_t)V_);
  std::vector<uint8_t> mask((size_t)V_, 0);
  for (int i = 0; i < n; ++i) if (ids[i] >= 0 && ids[i] < V_) mask[(size_t)ids[i]] = 1;
  cudaMemcpy(suppressed_, mask.data(), (size_t)V_, cudaMemcpyHostToDevice);
  suppress_on_ = true;
}

void EngineGlimmer::abort_prefill_cancelled(const char* where) {
  check_state_cuda(cudaGetLastError(), "EngineGlimmer prefill cleanup");
  reset();
  throw core::PrefillInterrupted(std::string("EngineGlimmer::") + where + " cancelled");
}

void EngineGlimmer::set_opt(int key, int value) {
  if (key == 10) {
    const double t = value / 1000.0;
    const int ns = value > 0 ? 1 : 0;
    if (ns != smp_) drop_graphs();
    smp_ = ns;
    smp_p_.temp = ns ? t : 1.0;
    cudaStreamSynchronize(st_);
    cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  } else if (key == 11) {
    if (value <= 0 || value > 1000) throw std::runtime_error("set_opt: top-p x 1000 must be 1..1000");
    smp_p_.top_p = value / 1000.0;
    cudaStreamSynchronize(st_);
    cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  } else if (key == 12) {
    smp_p_.top_k = std::max(1, std::min(Q35_SMP_K, value));
    cudaStreamSynchronize(st_);
    cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  } else if (key == 13) {
    smp_p_.seed = (unsigned long long)(uint32_t)value;
    cudaStreamSynchronize(st_);
    cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  } else if (key == 16) {
    if (value != 2 && value != 3) throw std::runtime_error("set_opt: SMP version must be 2 or 3");
    smp_p_.version = value;
    cudaStreamSynchronize(st_);
    cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  } else if (key == 29) {
    if (value < 0 || value > 1000) throw std::runtime_error("set_opt 29: min-p x 1000 must be 0..1000");
    smp_p_.min_p = value / 1000.0;
    cudaStreamSynchronize(st_);
    cudaMemcpy(d_smp_, &smp_p_, sizeof(Q35SmpParams), cudaMemcpyHostToDevice);
  }
}

}  // namespace yskn
