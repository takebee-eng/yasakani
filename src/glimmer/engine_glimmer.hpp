// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "model.hpp"
#include "q35.hpp"
#include "args.hpp"
#include "core/cancel_token.hpp"

#ifndef YSKN_UNLIKELY
#  if defined(__GNUC__) || defined(__clang__)
#    define YSKN_UNLIKELY(x) __builtin_expect(!!(x), 0)
#  else
#    define YSKN_UNLIKELY(x) (!!(x))
#  endif
#endif

namespace yskn {

constexpr int GLM_H = 6656;        // hidden (13 * 512, no padding needed)
constexpr int GLM_FFN = 19968;     // 39 * 512
constexpr int GLM_NH = 32;
constexpr int GLM_KV = 2;          // 16 query heads per KV head
constexpr int GLM_HD = 128;
constexpr int GLM_SW = 2048;
constexpr int GLM_KV_RING = 4096;  // power-of-2 ring >= SW + kVerifyMax (2048 + 64)
constexpr int GLM_SPLITS = 8;      // split-K buckets of 32 positions
constexpr int GLM_NBLK = 13;       // GLM_H / 512

struct GLMLayer {
  bool full = false;               // true = full_attention (13 layers), false = sliding_attention (39)
  bool rope = false;               // false = NoPE layer (layer_rope_theta == 0)
  DevTensor q, k, v, sgate, o, gate, up, down;  // sgate = self_attn.gate_proj (input = post input_layernorm), gate = mlp.gate_proj
  uint16_t *ln1 = nullptr, *post_attn_ln = nullptr, *pre_ffn_ln = nullptr, *post_ffn_ln = nullptr;
  // KV ring for sliding layers: bf16 [GLM_KV, GLM_KV_RING, GLM_HD]
  uint16_t *kc = nullptr, *vc = nullptr;
  // Full-attention KV: bf16 [GLM_KV, max_ctx, GLM_HD] at absolute positions
  uint16_t *kf = nullptr, *vf = nullptr;
};

// Engine for Muse Glimmer 1.5 30B (.yskn "glimmer").  Mirrors EngineGemma4's pass structure
// but with glimmer-specific math: centered ("1 + weight") RMSNorms, whole-head scaleless qk_norm,
// qk_scale_factor, sigmoid(gate_proj) attention gating, SiLU MLP, and the final head
// 20.0 * tanh(raw * output_multiplier / 20.0).  Full-attention layers keep plain bf16 KV
// (no RotG4); sliding layers use a bf16 ring of 4096.
class EngineGlimmer {
 public:
  static constexpr bool kVerifyRows = false;
  static constexpr int kVerifyMax = 64;

  EngineGlimmer(const std::string& path, int max_ctx, int flags);
  ~EngineGlimmer();

  void reset();
  int  prefill(const int32_t* ids, int n);
  void decode(int32_t* out, int steps);
  void nll(const int32_t* ids, int n, float* out);
  void logits(float* out);
  void logits_rows(int row0, int n, float* out);

  int  position() const { return pos_; }
  int  vocab() const { return V_; }
  int  max_ctx() const { return max_ctx_; }
  int  state_hash(uint64_t* out, int max_out);

  void verify(const int32_t* ids, int M, int use_graph, int32_t* out_argmax, int32_t* top_ids, float* top_vals,
              const int32_t* targets = nullptr, float* out_nll = nullptr);
  void commit(int n_accept);

  void set_opt(int key, int value);
  void set_suppress(const int32_t* ids, int n);
  void request_cancel() noexcept { cancel_.request(); }
  void clear_cancel() noexcept { cancel_.clear(); }
  bool is_cancelled() const noexcept { return cancel_.is_cancelled(); }
  void check_prefill_cancel(const char* where) {
    if (YSKN_UNLIKELY(cancel_.is_cancelled())) abort_prefill_cancelled(where);
  }

 private:
  DevTensor up(const std::string& name, int force_workers = 0);
  uint16_t* vec(const std::string& name, size_t n);
  void gemv_xsm(std::initializer_list<DevTensor*> ts, int M, const char* dbg_name = nullptr);
  int  xw_pick(const GemvLaunch& P, int cols_per_cta, int slots);
  void pass_body(int M, bool advance, int head_mode, bool topk, bool nll);
  void run_pass(int M, bool advance, int head_mode, bool topk, bool nll, bool use_graph);
  void head_rows(int row0, int rows, bool advance, bool topk, bool nll);
  void drop_graphs();
  void release_resources() noexcept;
  [[noreturn]] void abort_prefill_cancelled(const char* where);

  Model m_;
  int flags_ = 0, V_ = 202048, H_ = GLM_H, F_ = GLM_FFN, nlayers_ = 52;
  float eps_ = 1e-5f, post_eps_ = 1e-8f, qk_scale_ = 3.87f;
  float output_multiplier_ = 0.19611613513818404f, softcap_ = 20.0f, rope_theta_ = 500000.f;
  int max_ctx_ = 8192, pos_ = 0, last_M_ = 0, want_ = 0;
  int Mmax_ = 64, HM_ = 16, Pmax_ = 256;
  int n_sliding_ = 0, n_full_ = 0;
  size_t lno_bytes_ = 0;

  std::vector<GLMLayer> L_;
  DevTensor head_;
  uint16_t* fnorm_ = nullptr;

  // Coded embedding (row layout, K=6)
  int emb_K_ = 6;
  uint32_t* emb_codes_ = nullptr;
  uint16_t *emb_lut_ = nullptr, *emb_sc_ = nullptr;
  int8_t* emb_sg_ = nullptr;

  // Scratch buffers
  long long *part_ = nullptr, *head_part_ = nullptr;
  size_t part_i64_ = 0;
  float *h_ = nullptr, *us_ = nullptr, *alpha_ = nullptr;
  int8_t *qx_ = nullptr;
  uint16_t *q16_ = nullptr;         // [Pmax, GLM_NH, GLM_HD]
  float *pm_ = nullptr, *pl_ = nullptr, *pacc_ = nullptr;
  float *inv_freq_ = nullptr;

  float *logits_ = nullptr, *blk_val_ = nullptr, *blk_max_ = nullptr, *blk_sum_ = nullptr;
  int *blk_idx_ = nullptr, *tk_idx_ = nullptr, *top_idx_ = nullptr;
  float *tk_val_ = nullptr, *top_val_ = nullptr;
  int *d_pos_ = nullptr, *d_toks_ = nullptr, *d_next8_ = nullptr, *d_target8_ = nullptr;
  float *d_nll8_ = nullptr;
  unsigned *am_cnt_ = nullptr, *tk_cnt_ = nullptr, *kj_cnt_ = nullptr;

  // Sampling & suppression
  int smp_ = 0;
  Q35SmpParams smp_p_{1.0, 0.95, 20, 3, 0ull, 0, 0.0};
  Q35SmpParams* d_smp_ = nullptr;
  float* kj_val_ = nullptr;
  int* kj_idx_ = nullptr;
  bool suppress_on_ = false;
  uint8_t* suppressed_ = nullptr;

  // Debug: YSKN_GLM_DEBUG level (>=2 syncs around layer 0 stages; >=3 adds gemv names).
  int dbg_stage_global_ = 0;
  // Multi-CTA norm barrier & exact-wide K-split cache
  int max_co_m_ = 64;
  float* norm_ss_ = nullptr;
  unsigned *norm_cnt_ = nullptr, *norm_ep_ = nullptr;
  std::map<std::vector<int>, int> xw_pick_cache_;

  // Pinned host staging & CUDA Graphs
  int32_t* h_pin_ = nullptr;
  float* h_pinf_ = nullptr;
  cudaStream_t st_ = nullptr;
  std::map<int, cudaGraphExec_t> pgraph_;

  yskn::core::CancelToken cancel_;
};

}  // namespace yskn
