// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include "engine_glimmer.hpp"

namespace yskn {

void launch_glm_init_rope(float* inv_freq, float theta, cudaStream_t st);

// Embedding (row layout) + scaleless RMSNorm + first-layer input_layernorm
// ("1 + weight") + H512 A8.  When ln1 is nullptr, only the embedding norm
// is applied and no A8 output is written.
void launch_glm_embed_ln1_a8(const uint32_t* codes, int K, const uint16_t* lut16, const uint16_t* scale16,
                             const int8_t* emb_sg, const int* d_toks, int M, float* h,
                             const uint16_t* ln1, float eps, const int8_t* q_sg_in,
                             int8_t* qx, float* alpha,
                             float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m,
                             cudaStream_t st);

// Q post: dequantize + inverse H512, whole-head (128) scaleless RMSNorm,
// q *= qk_scale_factor, RoPE (skipped when rope_on == 0: NoPE layers).
// q16 is [M, GLM_NH, GLM_HD] bf16.
void launch_glm_q_post(long long* aq, const float* us, const float* tq, const int8_t* sg_q,
                       float eps, float qk_scale, const float* inv_freq, int rope_on,
                       const int* d_pos, int M, uint16_t* q16, cudaStream_t st);

// K/V post: dequantize (no output rotation for k/v), whole-head (128)
// scaleless RMSNorm, RoPE for K only.  When use_ring, kc/vc are
// [GLM_KV, GLM_KV_RING, GLM_HD] bf16 rings indexed by
// (pos0+tok) & (GLM_KV_RING-1); otherwise they are
// [GLM_KV, max_ctx, GLM_HD] at absolute positions.
void launch_glm_kv_post(long long* ak, long long* av, const float* us, const float* tk, const float* tv,
                        float eps, const float* inv_freq, int rope_on, const int* d_pos, int M,
                        int use_ring, int max_ctx, uint16_t* kc, uint16_t* vc, cudaStream_t st);

// Attention split-K partials: pm/pl/pacc indexed
// [((tok * GLM_SPLITS) + sp) * GLM_NH + hq].  Scores are scaled by
// 1/sqrt(GLM_HD).
void launch_glm_attn_sl(const uint16_t* q16, const uint16_t* kc, const uint16_t* vc,
                        const int* d_pos, int M,
                        float* pm, float* pl, float* pacc, cudaStream_t st);
void launch_glm_attn_full(const uint16_t* q16, const uint16_t* kf, const uint16_t* vf,
                          const int* d_pos, int M, int max_ctx,
                          float* pm, float* pl, float* pacc, cudaStream_t st);

// Combine attention partials, dequantize the self_attn.gate_proj output
// and apply sigmoid(gate) to the attention output, then H512 A8 for
// o_proj.  agate is the self_attn.gate_proj part accumulator.
void launch_glm_attn_comb_gate_a8(long long* agate, const float* us, const float* tau_g, const int8_t* sg_g_out,
                                  const float* pm, const float* pl, const float* pacc, int nsp,
                                  const int8_t* sg_o_in, int8_t* qx, float* alpha, int M,
                                  cudaStream_t st);

// o_proj post: dequantize, post_attention_layernorm ("1 + weight",
// post_eps) + residual, then pre_feedforward_layernorm ("1 + weight",
// eps) + H512 A8.
void launch_glm_post_attn_pre_mlp_a8(long long* ao, const float* us, const float* tau_o, const int8_t* sg_o_out,
                                     float* h, const uint16_t* post_attn_ln, const uint16_t* pre_ffn_ln,
                                     float post_eps, float eps, const int8_t* sg_gu_in,
                                     int8_t* qx, float* alpha,
                                     float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m,
                                     int M, cudaStream_t st);

// SiLU(gate) * up -> H512 A8 for down_proj.
void launch_glm_silu_mul_a8(long long* ag, long long* au, const float* us,
                            const float* tau_g, const float* tau_u,
                            const int8_t* sg_g_out, const int8_t* sg_u_out,
                            const int8_t* sg_dn_in, int8_t* qx, float* alpha, int M,
                            cudaStream_t st);

// down_proj post: dequantize, post_feedforward_layernorm ("1 + weight",
// post_eps) + residual, then the next layer's input_layernorm ("1 +
// weight", eps) + H512 A8.  When next_ln is nullptr (last layer, or a
// partial pass) only the post_ffn norm + residual is applied.
void launch_glm_post_mlp_next_ln_a8(long long* ad, const float* us, const float* tau_d, const int8_t* sg_d_out,
                                    float* h, const uint16_t* post_ffn_ln, float post_eps,
                                    const uint16_t* next_ln, float eps, const int8_t* sg_next_in,
                                    int8_t* qx, float* alpha,
                                    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m,
                                    int M, cudaStream_t st);

// Final norm (scaled RMSNorm, eps) + H512 A8 for the head.  h is the
// post-last-layer residual stream.
void launch_glm_final_norm_a8(float* h, const uint16_t* fnorm, float eps, const int8_t* sg_head_in,
                              int8_t* qx, float* alpha,
                              float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m,
                              int M, cudaStream_t st);

// Head: dequantize, logits * output_multiplier / softcap -> tanh ->
// * softcap, suppression mask, argmax.
void launch_glm_head_argmax(long long* ahead, const float* us, const float* tau_h, int V,
                            float softcap, float output_multiplier,
                            const uint8_t* suppressed, int row0, int rows,
                            float* logits, int* d_tok_out, float* blk_val, int* blk_idx,
                            unsigned* cnt, int* adv_pos, int* adv_tok, int adv_greedy,
                            cudaStream_t st);

}  // namespace yskn
