// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
#include "pdl.cuh"
#include "volta_compat.cuh"
#include "a8_prologue.cuh"
#include "glimmer_kernels.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cfloat>
#include <cmath>

namespace yskn {

namespace {

__device__ __forceinline__ float glm_bf2f(uint16_t u) { return __uint_as_float((unsigned)u << 16); }
__device__ __forceinline__ uint16_t glm_f2bf(float f) { return yskn_f2bf_rne(f); }
__device__ __forceinline__ float glm_rbf(float f) { return glm_bf2f(glm_f2bf(f)); }

__device__ __forceinline__ uint32_t glm_read_win(const uint32_t* w, uint32_t start, uint32_t width) {
  const uint32_t idx = start >> 5, sh = start & 31;
  uint32_t v = w[idx] >> sh;
  if (sh + width > 32) v |= w[idx + 1] << (32 - sh);
  return v & ((1u << width) - 1u);
}

// Inverse H512 over a 512-wide shared buffer (fwht512_v + scale + sign).
// fwht512_v needs two scratch arrays (h == 32 || h == 128 uses buf0, else buf1).
__device__ __forceinline__ void glm_inv_h512(float* buf, const int8_t* sg) {
  __shared__ float fw_tmp[512];
  __shared__ float fw_tmp2[512];
  const float v = fwht512_v(buf[threadIdx.x], fw_tmp, fw_tmp2);
  buf[threadIdx.x] = __fmul_rn(__fmul_rn(v, 0.044194173824159216f), (float)sg[threadIdx.x]);
  __syncthreads();
}

// 256-thread FWHT-512 in registers + 1 shared array: exact same butterfly order as fwht512_blocks / fwht512_v!
__device__ __forceinline__ void glm_fwht512_256(float& v0, float& v1, float* s_fw) {
  const int tid = threadIdx.x, lane = tid & 31;
  #pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
    const float q0 = __shfl_xor_sync(0xffffffffu, v0, h);
    const float q1 = __shfl_xor_sync(0xffffffffu, v1, h);
    v0 = (lane & h) ? __fsub_rn(q0, v0) : __fadd_rn(v0, q0);
    v1 = (lane & h) ? __fsub_rn(q1, v1) : __fadd_rn(v1, q1);
  }
  #pragma unroll
  for (int h = 32; h < 256; h <<= 1) {
    s_fw[tid] = v0;
    s_fw[tid + 256] = v1;
    __syncthreads();
    const float q0 = s_fw[tid ^ h];
    const float q1 = s_fw[(tid + 256) ^ h];
    v0 = (tid & h) ? __fsub_rn(q0, v0) : __fadd_rn(v0, q0);
    v1 = (tid & h) ? __fsub_rn(q1, v1) : __fadd_rn(v1, q1);
    __syncthreads();
  }
  {
    const float a = v0, b = v1;
    v0 = __fadd_rn(a, b);
    v1 = __fsub_rn(a, b);
  }
}

__device__ __forceinline__ void glm_a8_tail_256(float v0, float v1, float* s_fw, unsigned* s_amax,
                                               int8_t* qx_blk, float* alpha_blk) {
  const int tid = threadIdx.x;
  if (tid == 0) *s_amax = 0u;
  glm_fwht512_256(v0, v1, s_fw);
  v0 = round_f16(__fmul_rn(v0, 0.044194173824159216f));
  v1 = round_f16(__fmul_rn(v1, 0.044194173824159216f));
  unsigned mx = max(__float_as_uint(fabsf(v0)), __float_as_uint(fabsf(v1)));
  #pragma unroll
  for (int o = 16; o; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  if ((tid & 31) == 0) atomicMax(s_amax, mx);
  __syncthreads();
  const float al = __fdiv_rn(__uint_as_float(*s_amax), 127.f);
  if (tid == 0) *alpha_blk = al;
  const float r0 = al > 0.f ? __fdiv_rn(v0, al) : 0.f;
  const float r1 = al > 0.f ? __fdiv_rn(v1, al) : 0.f;
  int q0 = __float2int_rn(r0); q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
  int q1 = __float2int_rn(r1); q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
  qx_blk[tid] = (int8_t)q0;
  qx_blk[tid + 256] = (int8_t)q1;
}

__device__ __forceinline__ float glm_blk_ss_256(float x0, float x1, float* s_red8) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float sq = __fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1));
  #pragma unroll
  for (int o = 16; o; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
  if (lane == 0) s_red8[warp] = sq;
  __syncthreads();
  float sb = 0.f;
  if (tid == 0) {
    #pragma unroll
    for (int w = 0; w < 8; ++w) sb = __fadd_rn(sb, s_red8[w]);
  }
  return sb;
}

__device__ __forceinline__ void glm_st_cg_f32(float* p, float v) {
#if defined(__HIP_PLATFORM_AMD__)
  __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
#endif
}
__device__ __forceinline__ float glm_ld_cg_f32(const float* p) {
#if defined(__HIP_PLATFORM_AMD__)
  return __hip_atomic_load(const_cast<float*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
#endif
}
__device__ __forceinline__ unsigned glm_ld_acq_u32(const unsigned* p) {
#if defined(__HIP_PLATFORM_AMD__)
  return __hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
#endif
}
__device__ __forceinline__ void glm_st_rel_u32(unsigned* p, unsigned v) {
#if defined(__HIP_PLATFORM_AMD__)
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
}

// Lock-step 13-CTA RMSNorm reduction using double-buffered per-token ss_tok[32] (parity = ep & 1).
// eps sits inside the mean (mean(x^2) + eps), matching MuseGlimmerRMSNorm.
__device__ __forceinline__ float glm_sync_rms13(float sb, int blk, float eps, float* ss_tok32,
                                                unsigned* cnt_tok, unsigned* ep_tok, float* s_r) {
  if (threadIdx.x == 0) {
    const unsigned ep = glm_ld_acq_u32(ep_tok);
    float* const ss_buf = ss_tok32 + (ep & 1u) * 16u;
    glm_st_cg_f32(ss_buf + blk, sb);
    __threadfence();
    if (atomicAdd(cnt_tok, 1u) == 12u) {
      atomicExch(cnt_tok, 0u);
      __threadfence();
      glm_st_rel_u32(ep_tok, ep + 1u);
    } else {
      while (glm_ld_acq_u32(ep_tok) == ep) __nanosleep(32);
    }
    float tot = 0.f;
    #pragma unroll
    for (int b = 0; b < 13; ++b) tot = __fadd_rn(tot, glm_ld_cg_f32(ss_buf + b));
    *s_r = rsqrtf(__fadd_rn(__fdiv_rn(tot, (float)GLM_H), eps));
  }
  __syncthreads();
  return *s_r;
}

__device__ __forceinline__ float glm_rms_ss13(const float* ss13, float eps) {
  float tot = 0.f;
  #pragma unroll
  for (int b = 0; b < 13; ++b) tot = __fadd_rn(tot, ss13[b]);
  return rsqrtf(__fadd_rn(__fdiv_rn(tot, (float)GLM_H), eps));
}

// Centered ("1 + weight") RMSNorm, single rounding after the final multiply:
//   out = bf16(x * rsqrt(mean(x^2) + eps) * (1 + weight)).
// HF computes in float32 and rounds once to the input dtype; no intermediate bf16.
__device__ __forceinline__ float glm_centered(float x, float r, uint16_t w) {
  return glm_rbf(__fmul_rn(__fmul_rn(x, r), 1.0f + glm_bf2f(w)));
}

// Scaleless RMSNorm output (embedding / qk_norm), single rounding after the multiply.
__device__ __forceinline__ float glm_scaleless(float x, float r) {
  return glm_rbf(__fmul_rn(x, r));
}

// RoPE half-rotation for one element d in [0,128): partner is d^64 (d<64 -> d+64, else d-64).
// ang uses inv_freq[d & 63]; cos/sin are bf16-rounded like the gemma4 kernel.
__device__ __forceinline__ float glm_rope_rot(float v, float partner, float ang, bool first_half) {
  float sn, cs;
  sincosf(ang, &sn, &cs);
  cs = glm_rbf(cs);
  sn = glm_rbf(sn);
  return glm_rbf(first_half ? (v * cs - partner * sn) : (v * cs + partner * sn));
}

}  // namespace

__global__ void glm_init_rope_kernel(float* inv_freq, float theta) {
  const int d = threadIdx.x;
  if (d < 64) inv_freq[d] = 1.0f / powf(theta, (float)(2 * d) / 128.0f);
}

void launch_glm_init_rope(float* inv_freq, float theta, cudaStream_t st) {
  glm_init_rope_kernel<<<1, 64, 0, st>>>(inv_freq, theta);
}

// Embedding dequantize (row layout) + scaleless RMSNorm, then first-layer input_layernorm
// ("1 + weight") + H512 A8.  13-CTA lock-step reduction for M <= max_co_m; single-CTA row
// fallback otherwise (exact same reduction order).
__global__ void __launch_bounds__(256, 5) glm_embed_ln1_a8_13_kernel(
    const uint32_t* __restrict__ codes, int K, const uint16_t* __restrict__ lut16, const uint16_t* __restrict__ scale16,
    const int8_t* __restrict__ emb_sg, const int* __restrict__ d_toks, float* __restrict__ h,
    const uint16_t* __restrict__ ln1, float eps, const int8_t* __restrict__ q_sg_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha,
    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_r;
  __shared__ unsigned s_amax;

  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int n0 = blk * 512 + tid, n1 = n0 + 256;
  const int seqs = GLM_H / 256, wps = 4 * K;
  const int id = d_toks[tok];
  const uint32_t* row = codes + (size_t)id * seqs * wps;
  const float sc = h2f(scale16[id]);

  {
    const int q = 2 * blk + (tid >> 7), j = tid & 127;
    const uint32_t* w = row + q * wps;
    const uint32_t e = (uint32_t)K * (j + 1);
    const uint32_t s = (e >= 12u) ? glm_read_win(w, e - 12u, 12u) : (glm_read_win(w, 0u, e) << (12u - e));
    s_fw[(tid >> 7) * 256 + 2 * j] = __fmul_rn(h2f(lut16[2 * s]), sc);
    s_fw[(tid >> 7) * 256 + 2 * j + 1] = __fmul_rn(h2f(lut16[2 * s + 1]), sc);
  }
  __syncthreads();
  float v0 = s_fw[tid], v1 = s_fw[tid + 256];
  __syncthreads();
  glm_fwht512_256(v0, v1, s_fw);

  float h0 = glm_rbf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)emb_sg[n0]));
  float h1 = glm_rbf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)emb_sg[n1]));
  float* const h_row = h + (size_t)tok * GLM_H;
  // Scaleless RMSNorm over the raw row (MuseGlimmerTextNormedEmbedding.embed_norm).
  float* const ss_tok = norm_ss + (size_t)tok * 32;
  const float sb0 = glm_blk_ss_256(h0, h1, s_red8);
  const float r0 = glm_sync_rms13(sb0, blk, eps, ss_tok, norm_cnt + tok, norm_ep + tok, &s_r);
  h0 = glm_scaleless(h0, r0);
  h1 = glm_scaleless(h1, r0);
  h_row[n0] = h0;
  h_row[n1] = h1;
  if (!ln1) return;

  // input_layernorm ("1 + weight") + A8 for the first layer's q/k/v/gate input.
  const float sb1 = glm_blk_ss_256(h0, h1, s_red8);
  const float r1 = glm_sync_rms13(sb1, blk, eps, ss_tok, norm_cnt + tok, norm_ep + tok, &s_r);
  const float x0 = __fmul_rn(glm_centered(h0, r1, ln1[n0]), (float)q_sg_in[n0]);
  const float x1 = __fmul_rn(glm_centered(h1, r1, ln1[n1]), (float)q_sg_in[n1]);
  glm_a8_tail_256(x0, x1, s_fw, &s_amax, qx + (size_t)tok * GLM_H + (size_t)blk * 512,
                  alpha + (size_t)tok * GLM_NBLK + blk);
}

__global__ void __launch_bounds__(256) glm_embed_ln1_a8_row_kernel(
    const uint32_t* __restrict__ codes, int K, const uint16_t* __restrict__ lut16, const uint16_t* __restrict__ scale16,
    const int8_t* __restrict__ emb_sg, const int* __restrict__ d_toks, float* __restrict__ h,
    const uint16_t* __restrict__ ln1, float eps, const int8_t* __restrict__ q_sg_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_ss13[13];
  __shared__ unsigned s_amax;

  const int tok = blockIdx.x, tid = threadIdx.x;
  const int seqs = GLM_H / 256, wps = 4 * K;
  const int id = d_toks[tok];
  const uint32_t* row = codes + (size_t)id * seqs * wps;
  const float sc = h2f(scale16[id]);
  float* const h_row = h + (size_t)tok * GLM_H;

  for (int blk = 0; blk < GLM_NBLK; ++blk) {
    const int n0 = blk * 512 + tid, n1 = n0 + 256;
    const int q = 2 * blk + (tid >> 7), j = tid & 127;
    const uint32_t* w = row + q * wps;
    const uint32_t e = (uint32_t)K * (j + 1);
    const uint32_t s = (e >= 12u) ? glm_read_win(w, e - 12u, 12u) : (glm_read_win(w, 0u, e) << (12u - e));
    s_fw[(tid >> 7) * 256 + 2 * j] = __fmul_rn(h2f(lut16[2 * s]), sc);
    s_fw[(tid >> 7) * 256 + 2 * j + 1] = __fmul_rn(h2f(lut16[2 * s + 1]), sc);
    __syncthreads();
    float v0 = s_fw[tid], v1 = s_fw[tid + 256];
    __syncthreads();
    glm_fwht512_256(v0, v1, s_fw);
    h_row[n0] = glm_rbf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)emb_sg[n0]));
    h_row[n1] = glm_rbf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)emb_sg[n1]));
    const float sb = glm_blk_ss_256(h_row[n0], h_row[n1], s_red8);
    if (tid == 0) s_ss13[blk] = sb;
    __syncthreads();
  }
  const float r0 = glm_rms_ss13(s_ss13, eps);
  for (int blk = 0; blk < GLM_NBLK; ++blk) {
    const int n0 = blk * 512 + tid, n1 = n0 + 256;
    h_row[n0] = glm_scaleless(h_row[n0], r0);
    h_row[n1] = glm_scaleless(h_row[n1], r0);
  }
  if (!ln1) return;
  for (int blk = 0; blk < GLM_NBLK; ++blk) {
    const int n0 = blk * 512 + tid, n1 = n0 + 256;
    const float sb = glm_blk_ss_256(h_row[n0], h_row[n1], s_red8);
    if (tid == 0) s_ss13[blk] = sb;
    __syncthreads();
  }
  const float r1 = glm_rms_ss13(s_ss13, eps);
  for (int blk = 0; blk < GLM_NBLK; ++blk) {
    const int n0 = blk * 512 + tid, n1 = n0 + 256;
    const float x0 = __fmul_rn(glm_centered(h_row[n0], r1, ln1[n0]), (float)q_sg_in[n0]);
    const float x1 = __fmul_rn(glm_centered(h_row[n1], r1, ln1[n1]), (float)q_sg_in[n1]);
    glm_a8_tail_256(x0, x1, s_fw, &s_amax, qx + (size_t)tok * GLM_H + (size_t)blk * 512,
                    alpha + (size_t)tok * GLM_NBLK + blk);
    __syncthreads();
  }
}

void launch_glm_embed_ln1_a8(const uint32_t* codes, int K, const uint16_t* lut16, const uint16_t* scale16,
                             const int8_t* emb_sg, const int* d_toks, int M, float* h,
                             const uint16_t* ln1, float eps, const int8_t* q_sg_in,
                             int8_t* qx, float* alpha,
                             float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m,
                             cudaStream_t st) {
  if (M <= max_co_m) {
    launch_k(glm_embed_ln1_a8_13_kernel, dim3(GLM_NBLK, M), dim3(256), 0, st,
             codes, K, lut16, scale16, emb_sg, d_toks, h, ln1, eps, q_sg_in, qx, alpha,
             norm_ss, norm_cnt, norm_ep);
  } else {
    launch_k(glm_embed_ln1_a8_row_kernel, dim3(M), dim3(256), 0, st,
             codes, K, lut16, scale16, emb_sg, d_toks, h, ln1, eps, q_sg_in, qx, alpha);
  }
}

// Q post: 8 blocks per token (one 512-row chunk each, covering 4 heads).
// Inverse H512 over the chunk, whole-head (128) scaleless RMSNorm,
// q *= qk_scale_factor, RoPE.  q16 is [M, GLM_NH, GLM_HD] bf16.
__global__ void __launch_bounds__(512) glm_q_post_kernel(
    long long* __restrict__ aq, const float* __restrict__ us, const float* __restrict__ tq,
    const int8_t* __restrict__ sg_q,
    float eps, float qk_scale,
    const float* __restrict__ inv_freq, int rope_on, const int* __restrict__ d_pos, int M,
    uint16_t* __restrict__ q16) {
  pdl_wait(); pdl_trigger();
  __shared__ float buf[512];
  __shared__ float s_red[4][4];
  __shared__ float s_pre[512];
  const int chunk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int p = *d_pos + tok;
  const int head = (chunk << 2) + (tid >> 7);   // 0..31
  const int d = tid & 127;
  const int n = (chunk << 9) + tid;

  const float u = us[tok];
  const long long acc = xsum_combine(reinterpret_cast<const float*>(aq), 0, M, 4096, tok, n);
  buf[tid] = __fmul_rn(xsum_y(acc, u), tq[n]);
  __syncthreads();
  glm_inv_h512(buf, sg_q + (chunk << 9));

  float x = glm_rbf(buf[tid]);
  // Whole-head (128) scaleless RMSNorm: 4 warps per head.
  {
    const int sub_head = tid >> 7, warp = (tid & 127) >> 5, lane = tid & 31;
    float sq = __fmul_rn(x, x);
    #pragma unroll
    for (int o = 16; o; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
    if (lane == 0) s_red[sub_head][warp] = sq;
    __syncthreads();
    float tot = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) tot = __fadd_rn(tot, s_red[sub_head][w]);
    const float rr = rsqrtf(__fadd_rn(__fmul_rn(tot, (1.0f / 128.0f)), eps));
    x = glm_scaleless(x, rr);
    // HF: q *= qk_scale_factor BEFORE RoPE, in both the RoPE and the NoPE branch.
    x = glm_rbf(__fmul_rn(x, qk_scale));
    if (rope_on) {
      s_pre[tid] = x;
      __syncthreads();
      const float partner = s_pre[tid ^ 64];
      const float ro = glm_rope_rot(x, partner, (float)p * inv_freq[d & 63], d < 64);
      q16[((size_t)tok * GLM_NH + head) * GLM_HD + d] = glm_f2bf(ro);
    } else {
      q16[((size_t)tok * GLM_NH + head) * GLM_HD + d] = glm_f2bf(x);
    }
  }
}

void launch_glm_q_post(long long* aq, const float* us, const float* tq, const int8_t* sg_q,
                       float eps, float qk_scale, const float* inv_freq, int rope_on,
                       const int* d_pos, int M, uint16_t* q16, cudaStream_t st) {
  launch_k(glm_q_post_kernel, dim3(8, M), dim3(512), 0, st,
           aq, us, tq, sg_q, eps, qk_scale, inv_freq, rope_on, d_pos, M, q16);
}

// K/V post: 2 blocks per token (one 256-row block per KV head).  k/v have
// NO output rotation, so each element is just the accumulator times tau.
// Whole-head (128) scaleless RMSNorm per head; K only gets RoPE.
__global__ void __launch_bounds__(256) glm_kv_post_kernel(
    long long* __restrict__ ak, long long* __restrict__ av, const float* __restrict__ us,
    const float* __restrict__ tk, const float* __restrict__ tv,
    float eps, const float* __restrict__ inv_freq, int rope_on, const int* __restrict__ d_pos, int M,
    int use_ring, int max_ctx, uint16_t* __restrict__ kc, uint16_t* __restrict__ vc) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_red[2][4];
  __shared__ float s_pre[256];
  const int hk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int p = *d_pos + tok;
  const int slot = use_ring ? (p & (GLM_KV_RING - 1)) : p;
  const size_t stride = use_ring ? (size_t)GLM_KV_RING : (size_t)max_ctx;
  const int sub = tid >> 7, d = tid & 127;
  const int n = (hk << 8) + tid;

  const float u = us[tok];
  const long long acck = xsum_combine(reinterpret_cast<const float*>(ak), 0, M, 256, tok, n);
  const long long accv = xsum_combine(reinterpret_cast<const float*>(av), 0, M, 256, tok, n);
  const float xk = __fmul_rn(xsum_y(acck, u), tk[n]);
  const float xv = __fmul_rn(xsum_y(accv, u), tv[n]);

  float rr = 0.f;
  {
    const int warp = d >> 5, lane = d & 31;
    float sq = __fmul_rn(xk, xk);
    #pragma unroll
    for (int o = 16; o; o >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, o));
    if (lane == 0) s_red[sub][warp] = sq;
    __syncthreads();
    float tot = 0.f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) tot = __fadd_rn(tot, s_red[sub][w]);
    rr = rsqrtf(__fadd_rn(__fmul_rn(tot, (1.0f / 128.0f)), eps));
  }
  vc[((size_t)hk * stride + slot) * GLM_HD + d] = glm_f2bf(glm_scaleless(xv, rr));
  if (rope_on) {
    s_pre[tid] = glm_scaleless(xk, rr);
    __syncthreads();
    const float ro = glm_rope_rot(s_pre[tid], s_pre[tid ^ 64], (float)p * inv_freq[d & 63], d < 64);
    kc[((size_t)hk * stride + slot) * GLM_HD + d] = glm_f2bf(ro);
  } else {
    kc[((size_t)hk * stride + slot) * GLM_HD + d] = glm_f2bf(glm_scaleless(xk, rr));
  }
}

void launch_glm_kv_post(long long* ak, long long* av, const float* us, const float* tk, const float* tv,
                        float eps, const float* inv_freq, int rope_on, const int* d_pos, int M,
                        int use_ring, int max_ctx, uint16_t* kc, uint16_t* vc, cudaStream_t st) {
  launch_k(glm_kv_post_kernel, dim3(GLM_KV, M), dim3(256), 0, st,
           ak, av, us, tk, tv, eps, inv_freq, rope_on, d_pos, M, use_ring, max_ctx, kc, vc);
}

// Attention split-K partials.  One warp per query head (4 heads per block,
// 8 blocks = GLM_NH heads), one row per block (grid.z = M).  32-token
// position buckets distributed over GLM_SPLITS splits; partials indexed
// [((tok * GLM_SPLITS) + sp) * GLM_NH + hq].  Scores are scaled by
// 1/sqrt(GLM_HD).
template <int FULL>
__global__ void __launch_bounds__(128) glm_attn_part_kernel(
    const uint16_t* __restrict__ q16, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
    const int* __restrict__ d_pos, int M, int max_ctx,
    float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
  pdl_wait(); pdl_trigger();
  constexpr int TILE = 8;
  __shared__ __align__(16) uint16_t s_k[TILE][128];
  __shared__ __align__(16) uint16_t s_v[TILE][128];

  const int blk = blockIdx.x, sp = blockIdx.y, m = blockIdx.z;
  const int hk = blk >> 2;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int hq = (blk << 2) + warp;
  const int pos0 = *d_pos;
  const int qpos = pos0 + m;

  const int ctx0 = FULL ? 0 : max(0, pos0 - (GLM_SW - 1));
  const int b_min = ctx0 >> 5;
  const int b_hist_max = (pos0 > ctx0) ? ((pos0 - 1) >> 5) : -1;
  int b0 = (b_min & ~(GLM_SPLITS - 1)) + sp;
  if (b0 < b_min) b0 += GLM_SPLITS;
  const bool has_hist = (pos0 > ctx0) && (b0 <= b_hist_max);

  const int bc0 = pos0 >> 5;
  const int bc1 = (pos0 + M - 1) >> 5;
  bool has_cur = false;
  for (int bc = bc0; bc <= bc1; ++bc) {
    if ((bc & (GLM_SPLITS - 1)) == sp) { has_cur = true; break; }
  }
  if (!has_hist && !has_cur) {
    if (lane == 0) pm[((size_t)m * GLM_SPLITS + sp) * GLM_NH + hq] = -INFINITY;
    return;
  }

  float qv[4];
  {
    // HD=128 over 32 lanes = 4 elements/lane; element-wise loads, since
    // 4*lane is 4-byte aligned but not necessarily 8-byte aligned.
    const uint16_t* base = q16 + ((size_t)m * GLM_NH + hq) * GLM_HD + 4 * lane;
    #pragma unroll
    for (int u = 0; u < 4; ++u) qv[u] = glm_bf2f(base[u]);
  }

  float mx = -INFINITY, l = 0.f, o[4] = {};

  // History positions [ctx0, pos0): all are visible to every row in this chunk.
  if (has_hist) {
    for (int b = b0; b <= b_hist_max; b += GLM_SPLITS) {
      const int k_start = max(ctx0, b << 5);
      const int k_end = min(pos0, (b + 1) << 5);
      for (int kb = k_start; kb < k_end; kb += TILE) {
        const int cnt = min(TILE, k_end - kb);
        // 32 chunks of 4 elements = the full GLM_HD=128 row.
        for (int i = threadIdx.x; i < cnt * 32; i += 128) {
          const int r = i >> 5, c = i & 31;
          const int k_abs = kb + r;
          const int slot = FULL ? k_abs : (k_abs & (GLM_KV_RING - 1));
          const size_t src = ((size_t)hk * (FULL ? (size_t)max_ctx : (size_t)GLM_KV_RING) + slot) * GLM_HD + c * 4;
          // Element-wise: c*4 is 4-byte aligned, not 8, so a uint4 store at
          // an odd c would misalign. (HD=128, not gemma4's 256.)
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            s_k[r][c * 4 + j] = kc[src + j];
            s_v[r][c * 4 + j] = vc[src + j];
          }
        }
        __syncthreads();
        for (int r = 0; r < cnt; ++r) {
          const int k_abs = kb + r;
          if (!FULL && qpos - k_abs >= GLM_SW) continue;
          float kv[4], vv[4];
          #pragma unroll
          for (int u = 0; u < 4; ++u) {
            kv[u] = glm_bf2f(s_k[r][4 * lane + u]);
            vv[u] = glm_bf2f(s_v[r][4 * lane + u]);
          }
          float sc = fmaf(qv[0], kv[0], fmaf(qv[1], kv[1], fmaf(qv[2], kv[2], qv[3] * kv[3])));
          #pragma unroll
          for (int of = 16; of; of >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, of);
          sc *= 0.08838834764831843f;  // 1/sqrt(128)
          const float mn = fmaxf(mx, sc);
          const float c_old = (mx == -INFINITY) ? 0.f : __expf(mx - mn);
          const float e_new = __expf(sc - mn);
          l = fmaf(l, c_old, e_new);
          #pragma unroll
          for (int u = 0; u < 4; ++u) o[u] = fmaf(o[u], c_old, e_new * vv[u]);
          mx = mn;
        }
        __syncthreads();
      }
    }
  }

  // Current chunk positions [pos0, pos0 + M): visible iff j <= m.
  if (has_cur) {
    for (int bc = bc0; bc <= bc1; ++bc) {
      if ((bc & (GLM_SPLITS - 1)) != sp) continue;
      for (int jb = 0; jb < M; jb += TILE) {
        const int cnt = min(TILE, M - jb);
        // 32 chunks of 4 elements = the full GLM_HD=128 row.
        for (int i = threadIdx.x; i < cnt * 32; i += 128) {
          const int r = i >> 5, c = i & 31;
          const int k_abs = pos0 + jb + r;
          const int slot = FULL ? k_abs : (k_abs & (GLM_KV_RING - 1));
          const size_t src = ((size_t)hk * (FULL ? (size_t)max_ctx : (size_t)GLM_KV_RING) + slot) * GLM_HD + c * 4;
          // Element-wise: c*4 is 4-byte aligned, not 8, so a uint4 store at
          // an odd c would misalign. (HD=128, not gemma4's 256.)
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            s_k[r][c * 4 + j] = kc[src + j];
            s_v[r][c * 4 + j] = vc[src + j];
          }
        }
        __syncthreads();
        for (int r = 0; r < cnt; ++r) {
          const int j = jb + r;
          if (((pos0 + j) >> 5) != bc) continue;
          if (j > m) continue;
          if (!FULL && qpos - (pos0 + j) >= GLM_SW) continue;
          float kv[4], vv[4];
          #pragma unroll
          for (int u = 0; u < 4; ++u) {
            kv[u] = glm_bf2f(s_k[r][4 * lane + u]);
            vv[u] = glm_bf2f(s_v[r][4 * lane + u]);
          }
          float sc = fmaf(qv[0], kv[0], fmaf(qv[1], kv[1], fmaf(qv[2], kv[2], qv[3] * kv[3])));
          #pragma unroll
          for (int of = 16; of; of >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, of);
          sc *= 0.08838834764831843f;  // 1/sqrt(128)
          const float mn = fmaxf(mx, sc);
          const float c_old = (mx == -INFINITY) ? 0.f : __expf(mx - mn);
          const float e_new = __expf(sc - mn);
          l = fmaf(l, c_old, e_new);
          #pragma unroll
          for (int u = 0; u < 4; ++u) o[u] = fmaf(o[u], c_old, e_new * vv[u]);
          mx = mn;
        }
        __syncthreads();
      }
    }
  }

  const size_t idx = ((size_t)m * GLM_SPLITS + sp) * GLM_NH + hq;
  if (lane == 0) { pm[idx] = mx; if (mx > -INFINITY) pl[idx] = l; }
  if (mx > -INFINITY) {
    float* dst = pacc + idx * GLM_HD + 4 * lane;
    #pragma unroll
    for (int u = 0; u < 4; ++u) dst[u] = o[u];
  }
}

void launch_glm_attn_sl(const uint16_t* q16, const uint16_t* kc, const uint16_t* vc,
                        const int* d_pos, int M,
                        float* pm, float* pl, float* pacc, cudaStream_t st) {
  launch_k(glm_attn_part_kernel<0>, dim3(8, GLM_SPLITS, M), dim3(128), 0, st,
           q16, kc, vc, d_pos, M, 0, pm, pl, pacc);
}

void launch_glm_attn_full(const uint16_t* q16, const uint16_t* kf, const uint16_t* vf,
                          const int* d_pos, int M, int max_ctx,
                          float* pm, float* pl, float* pacc, cudaStream_t st) {
  launch_k(glm_attn_part_kernel<1>, dim3(8, GLM_SPLITS, M), dim3(128), 0, st,
           q16, kf, vf, d_pos, M, max_ctx, pm, pl, pacc);
}

// Combine attention partials, apply sigmoid(gate_proj) to the output, then H512 A8 for o_proj.
// 8 blocks (one 512-row chunk each = 4 query heads) per token.
__global__ void __launch_bounds__(512) glm_attn_comb_gate_a8_kernel(
    long long* __restrict__ agate, const float* __restrict__ us, const float* __restrict__ tau_g,
    const int8_t* __restrict__ sg_g_out,
    const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
    int nsp,
    const int8_t* __restrict__ sg_o_in, int8_t* __restrict__ qx, float* __restrict__ alpha,
    int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float buf[512];
  __shared__ float s_c[4][32];
  __shared__ float s_L[4];
  __shared__ unsigned s_mask[4];
  __shared__ unsigned s_amax;
  __shared__ float s_gate[512];

  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int n = (blk << 9) + tid;

  // Dequantize the gate row chunk (4096 rows) and sigmoid it.
  const long long rg = xsum_combine(reinterpret_cast<const float*>(agate), 0, M, 4096, tok, n);
  buf[tid] = __fmul_rn(xsum_y(rg, us[tok]), tau_g[n]);
  __syncthreads();
  glm_inv_h512(buf, sg_g_out + (blk << 9));
  const float g = glm_rbf(buf[tid]);
  s_gate[tid] = glm_rbf(1.0f / (1.0f + __expf(-g)));
  __syncthreads();

  // Per-head partial combine: warp w handles head (blk*4 + w), lane = split.
  if (warp < 4) {
    const int h_abs = (blk << 2) + warp;
    const size_t idx = ((size_t)tok * nsp + lane) * GLM_NH + h_abs;
    const float ms = (lane < nsp) ? pm[idx] : -INFINITY;
    float mx = ms;
    #pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const bool valid = (lane < nsp) && (ms > -INFINITY);
    const unsigned mask = __ballot_sync(0xffffffffu, valid);
    const float c = valid ? __expf(ms - mx) : 0.f;
    const float plv = valid ? pl[idx] : 0.f;
    s_c[warp][lane] = c;
    float L = 0.f;
    unsigned m_iter = mask;
    while (m_iter) {
      const int s = __ffs(m_iter) - 1;
      m_iter &= m_iter - 1;
      const float cs = __shfl_sync(0xffffffffu, c, s);
      const float pls = __shfl_sync(0xffffffffu, plv, s);
      L = fmaf(pls, cs, L);
    }
    if (lane == 0) { s_mask[warp] = mask; s_L[warp] = L; }
  }
  if (tid == 0) s_amax = 0u;
  __syncthreads();

  const int h_sub = tid >> 7;
  const int hq = (blk << 2) + h_sub;
  const int d = tid & 127;
  unsigned m_iter = s_mask[h_sub];
  float O = 0.f;
  while (m_iter) {
    const int s = __ffs(m_iter) - 1;
    m_iter &= m_iter - 1;
    const size_t idx = ((size_t)tok * nsp + s) * GLM_NH + hq;
    O = fmaf(pacc[idx * GLM_HD + d], s_c[h_sub][s], O);
  }
  const float val = (s_L[h_sub] > 0.f) ? glm_rbf(O / s_L[h_sub]) : 0.f;
  buf[tid] = __fmul_rn(glm_rbf(__fmul_rn(val, s_gate[tid])), (float)sg_o_in[n]);
  __syncthreads();
  a8_group512_tail(buf, &s_amax, qx + (size_t)tok * 4096 + (blk << 9),
                   alpha + (size_t)tok * 8 + blk);
}

void launch_glm_attn_comb_gate_a8(long long* agate, const float* us, const float* tau_g, const int8_t* sg_g_out,
                                  const float* pm, const float* pl, const float* pacc, int nsp,
                                  const int8_t* sg_o_in, int8_t* qx, float* alpha, int M,
                                  cudaStream_t st) {
  launch_k(glm_attn_comb_gate_a8_kernel, dim3(8, M), dim3(512), 0, st,
           agate, us, tau_g, sg_g_out, pm, pl, pacc, nsp, sg_o_in, qx, alpha, M);
}

// o_proj post: dequantize, post_attention_layernorm ("1 + weight", post_eps) + residual,
// then pre_feedforward_layernorm ("1 + weight", eps) + H512 A8.
__global__ void __launch_bounds__(256, 5) glm_post_attn_pre_mlp_a8_13_kernel(
    long long* __restrict__ ao, const float* __restrict__ us, const float* __restrict__ tau_o,
    const int8_t* __restrict__ sg_o_out,
    float* __restrict__ h, const uint16_t* __restrict__ post_attn_ln, const uint16_t* __restrict__ pre_ffn_ln,
    float post_eps, float eps, const int8_t* __restrict__ sg_gu_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha,
    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_r;
  __shared__ unsigned s_amax;

  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int n0 = (blk << 9) + tid, n1 = n0 + 256;
  const float u = us[tok];
  float* const h_row = h + (size_t)tok * GLM_H;

  const long long acc0 = xsum_combine(reinterpret_cast<const float*>(ao), 0, M, GLM_H, tok, n0);
  const long long acc1 = xsum_combine(reinterpret_cast<const float*>(ao), 0, M, GLM_H, tok, n1);
  float v0 = __fmul_rn(xsum_y(acc0, u), tau_o[n0]);
  float v1 = __fmul_rn(xsum_y(acc1, u), tau_o[n1]);
  glm_fwht512_256(v0, v1, s_fw);

  const float y0 = glm_rbf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)sg_o_out[n0]));
  const float y1 = glm_rbf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)sg_o_out[n1]));

  // 1. post_attention_layernorm + residual
  float* const ss_tok = norm_ss + (size_t)tok * 32;
  const float sb1 = glm_blk_ss_256(y0, y1, s_red8);
  const float r1 = glm_sync_rms13(sb1, blk, post_eps, ss_tok, norm_cnt + tok, norm_ep + tok, &s_r);
  const float hm0 = glm_rbf(__fadd_rn(h_row[n0], glm_centered(y0, r1, post_attn_ln[n0])));
  const float hm1 = glm_rbf(__fadd_rn(h_row[n1], glm_centered(y1, r1, post_attn_ln[n1])));
  h_row[n0] = hm0;
  h_row[n1] = hm1;

  // 2. pre_feedforward_layernorm + H512 A8
  const float sb2 = glm_blk_ss_256(hm0, hm1, s_red8);
  const float r2 = glm_sync_rms13(sb2, blk, eps, ss_tok, norm_cnt + tok, norm_ep + tok, &s_r);
  const float x0 = __fmul_rn(glm_centered(hm0, r2, pre_ffn_ln[n0]), (float)sg_gu_in[n0]);
  const float x1 = __fmul_rn(glm_centered(hm1, r2, pre_ffn_ln[n1]), (float)sg_gu_in[n1]);
  glm_a8_tail_256(x0, x1, s_fw, &s_amax, qx + (size_t)tok * GLM_H + (blk << 9),
                  alpha + (size_t)tok * GLM_NBLK + blk);
}

__global__ void __launch_bounds__(256) glm_post_attn_pre_mlp_a8_row_kernel(
    long long* __restrict__ ao, const float* __restrict__ us, const float* __restrict__ tau_o,
    const int8_t* __restrict__ sg_o_out,
    float* __restrict__ h, const uint16_t* __restrict__ post_attn_ln, const uint16_t* __restrict__ pre_ffn_ln,
    float post_eps, float eps, const int8_t* __restrict__ sg_gu_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha, int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_y[GLM_H];
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_ss13[13];
  __shared__ unsigned s_amax;

  const int tok = blockIdx.x, tid = threadIdx.x;
  const float u = us[tok];
  float* const h_row = h + (size_t)tok * GLM_H;

  for (int blk = 0; blk < GLM_NBLK; ++blk) {
    const int n0 = (blk << 9) + tid, n1 = n0 + 256;
    const long long acc0 = xsum_combine(reinterpret_cast<const float*>(ao), 0, M, GLM_H, tok, n0);
    const long long acc1 = xsum_combine(reinterpret_cast<const float*>(ao), 0, M, GLM_H, tok, n1);
    float v0 = __fmul_rn(xsum_y(acc0, u), tau_o[n0]);
    float v1 = __fmul_rn(xsum_y(acc1, u), tau_o[n1]);
    glm_fwht512_256(v0, v1, s_fw);
    const float y0 = glm_rbf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)sg_o_out[n0]));
    const float y1 = glm_rbf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)sg_o_out[n1]));
    s_y[n0] = y0; s_y[n1] = y1;
    const float sb = glm_blk_ss_256(y0, y1, s_red8);
    if (tid == 0) s_ss13[blk] = sb;
    __syncthreads();
  }
  const float r1 = glm_rms_ss13(s_ss13, post_eps);
  for (int blk = 0; blk < GLM_NBLK; ++blk) {
    const int n0 = (blk << 9) + tid, n1 = n0 + 256;
    const float hm0 = glm_rbf(__fadd_rn(h_row[n0], glm_centered(s_y[n0], r1, post_attn_ln[n0])));
    const float hm1 = glm_rbf(__fadd_rn(h_row[n1], glm_centered(s_y[n1], r1, post_attn_ln[n1])));
    h_row[n0] = hm0; h_row[n1] = hm1;
    s_y[n0] = hm0; s_y[n1] = hm1;
    const float sb = glm_blk_ss_256(hm0, hm1, s_red8);
    if (tid == 0) s_ss13[blk] = sb;
    __syncthreads();
  }
  const float r2 = glm_rms_ss13(s_ss13, eps);
  for (int blk = 0; blk < GLM_NBLK; ++blk) {
    const int n0 = (blk << 9) + tid, n1 = n0 + 256;
    const float x0 = __fmul_rn(glm_centered(s_y[n0], r2, pre_ffn_ln[n0]), (float)sg_gu_in[n0]);
    const float x1 = __fmul_rn(glm_centered(s_y[n1], r2, pre_ffn_ln[n1]), (float)sg_gu_in[n1]);
    glm_a8_tail_256(x0, x1, s_fw, &s_amax, qx + (size_t)tok * GLM_H + (blk << 9),
                    alpha + (size_t)tok * GLM_NBLK + blk);
    __syncthreads();
  }
}

void launch_glm_post_attn_pre_mlp_a8(long long* ao, const float* us, const float* tau_o, const int8_t* sg_o_out,
                                     float* h, const uint16_t* post_attn_ln, const uint16_t* pre_ffn_ln,
                                     float post_eps, float eps, const int8_t* sg_gu_in,
                                     int8_t* qx, float* alpha,
                                     float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m,
                                     int M, cudaStream_t st) {
  if (M <= max_co_m) {
    launch_k(glm_post_attn_pre_mlp_a8_13_kernel, dim3(GLM_NBLK, M), dim3(256), 0, st,
             ao, us, tau_o, sg_o_out, h, post_attn_ln, pre_ffn_ln, post_eps, eps, sg_gu_in, qx, alpha,
             norm_ss, norm_cnt, norm_ep, M);
  } else {
    launch_k(glm_post_attn_pre_mlp_a8_row_kernel, dim3(M), dim3(256), 0, st,
             ao, us, tau_o, sg_o_out, h, post_attn_ln, pre_ffn_ln, post_eps, eps, sg_gu_in, qx, alpha, M);
  }
}

// SiLU(gate) * up -> H512 A8 (FFN = 19968 = 39 * 512).
__global__ void __launch_bounds__(512) glm_silu_mul_a8_kernel(
    long long* __restrict__ ag, long long* __restrict__ au, const float* __restrict__ us,
    const float* __restrict__ tau_g, const float* __restrict__ tau_u,
    const int8_t* __restrict__ sg_g_out, const int8_t* __restrict__ sg_u_out,
    const int8_t* __restrict__ sg_dn_in, int8_t* __restrict__ qx, float* __restrict__ alpha, int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float bg[512], bu[512], tg[512], tu[512];
  __shared__ unsigned s_amax;
  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int n = (blk << 9) + tid;
  const float u = us[tok];

  const long long rg = xsum_combine(reinterpret_cast<const float*>(ag), 0, M, GLM_FFN, tok, n);
  const long long ru = xsum_combine(reinterpret_cast<const float*>(au), 0, M, GLM_FFN, tok, n);
  float vg = __fmul_rn(xsum_y(rg, u), tau_g[n]);
  float vu = __fmul_rn(xsum_y(ru, u), tau_u[n]);
  if (tid == 0) s_amax = 0u;

  fwht512_v2(vg, vu, bg, tg, bu, tu);
  const float g = glm_rbf(__fmul_rn(__fmul_rn(vg, 0.044194173824159216f), (float)sg_g_out[n]));
  const float upv = glm_rbf(__fmul_rn(__fmul_rn(vu, 0.044194173824159216f), (float)sg_u_out[n]));
  const float act = glm_rbf(__fmul_rn(g, 1.0f / (1.0f + __expf(-g))));
  const float prod = glm_rbf(__fmul_rn(act, upv));

  bu[tid] = __fmul_rn(prod, (float)sg_dn_in[n]);
  __syncthreads();
  a8_group512_tail(bu, &s_amax, qx + (size_t)tok * GLM_FFN + (blk << 9),
                   alpha + (size_t)tok * (GLM_FFN / 512) + blk);
}

void launch_glm_silu_mul_a8(long long* ag, long long* au, const float* us,
                            const float* tau_g, const float* tau_u,
                            const int8_t* sg_g_out, const int8_t* sg_u_out,
                            const int8_t* sg_dn_in, int8_t* qx, float* alpha, int M,
                            cudaStream_t st) {
  launch_k(glm_silu_mul_a8_kernel, dim3(GLM_FFN / 512, M), dim3(512), 0, st,
           ag, au, us, tau_g, tau_u, sg_g_out, sg_u_out, sg_dn_in, qx, alpha, M);
}

// down_proj post: dequantize, post_feedforward_layernorm ("1 + weight",
// post_eps) + residual, then the next layer's input_layernorm ("1 +
// weight", eps) + H512 A8.  When next_ln is nullptr (last layer) only the
// post_ffn norm + residual is applied.
__global__ void __launch_bounds__(256, 5) glm_post_mlp_next_ln_a8_13_kernel(
    long long* __restrict__ ad, const float* __restrict__ us, const float* __restrict__ tau_d,
    const int8_t* __restrict__ sg_d_out,
    float* __restrict__ h, const uint16_t* __restrict__ post_ffn_ln, float post_eps,
    const uint16_t* __restrict__ next_ln, float eps, const int8_t* __restrict__ sg_next_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha,
    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_r;
  __shared__ unsigned s_amax;

  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int n0 = (blk << 9) + tid, n1 = n0 + 256;
  const float u = us[tok];
  float* const h_row = h + (size_t)tok * GLM_H;

  const long long acc0 = xsum_combine(reinterpret_cast<const float*>(ad), 0, M, GLM_H, tok, n0);
  const long long acc1 = xsum_combine(reinterpret_cast<const float*>(ad), 0, M, GLM_H, tok, n1);
  float v0 = __fmul_rn(xsum_y(acc0, u), tau_d[n0]);
  float v1 = __fmul_rn(xsum_y(acc1, u), tau_d[n1]);
  glm_fwht512_256(v0, v1, s_fw);

  const float y0 = glm_rbf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)sg_d_out[n0]));
  const float y1 = glm_rbf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)sg_d_out[n1]));

  float* const ss_tok = norm_ss + (size_t)tok * 32;
  const float sb1 = glm_blk_ss_256(y0, y1, s_red8);
  const float r1 = glm_sync_rms13(sb1, blk, post_eps, ss_tok, norm_cnt + tok, norm_ep + tok, &s_r);
  const float ho0 = glm_rbf(__fadd_rn(h_row[n0], glm_centered(y0, r1, post_ffn_ln[n0])));
  const float ho1 = glm_rbf(__fadd_rn(h_row[n1], glm_centered(y1, r1, post_ffn_ln[n1])));
  h_row[n0] = ho0;
  h_row[n1] = ho1;
  if (!next_ln) return;

  const float sb2 = glm_blk_ss_256(ho0, ho1, s_red8);
  const float r2 = glm_sync_rms13(sb2, blk, eps, ss_tok, norm_cnt + tok, norm_ep + tok, &s_r);
  const float x0 = __fmul_rn(glm_centered(ho0, r2, next_ln[n0]), (float)sg_next_in[n0]);
  const float x1 = __fmul_rn(glm_centered(ho1, r2, next_ln[n1]), (float)sg_next_in[n1]);
  glm_a8_tail_256(x0, x1, s_fw, &s_amax, qx + (size_t)tok * GLM_H + (blk << 9),
                  alpha + (size_t)tok * GLM_NBLK + blk);
}

__global__ void __launch_bounds__(256) glm_post_mlp_next_ln_a8_row_kernel(
    long long* __restrict__ ad, const float* __restrict__ us, const float* __restrict__ tau_d,
    const int8_t* __restrict__ sg_d_out,
    float* __restrict__ h, const uint16_t* __restrict__ post_ffn_ln, float post_eps,
    const uint16_t* __restrict__ next_ln, float eps, const int8_t* __restrict__ sg_next_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha, int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_y[GLM_H];
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_ss13[13];
  __shared__ unsigned s_amax;

  const int tok = blockIdx.x, tid = threadIdx.x;
  const float u = us[tok];
  float* const h_row = h + (size_t)tok * GLM_H;

  for (int blk = 0; blk < GLM_NBLK; ++blk) {
    const int n0 = (blk << 9) + tid, n1 = n0 + 256;
    const long long acc0 = xsum_combine(reinterpret_cast<const float*>(ad), 0, M, GLM_H, tok, n0);
    const long long acc1 = xsum_combine(reinterpret_cast<const float*>(ad), 0, M, GLM_H, tok, n1);
    float v0 = __fmul_rn(xsum_y(acc0, u), tau_d[n0]);
    float v1 = __fmul_rn(xsum_y(acc1, u), tau_d[n1]);
    glm_fwht512_256(v0, v1, s_fw);
    const float y0 = glm_rbf(__fmul_rn(__fmul_rn(v0, 0.044194173824159216f), (float)sg_d_out[n0]));
    const float y1 = glm_rbf(__fmul_rn(__fmul_rn(v1, 0.044194173824159216f), (float)sg_d_out[n1]));
    s_y[n0] = y0; s_y[n1] = y1;
    const float sb = glm_blk_ss_256(y0, y1, s_red8);
    if (tid == 0) s_ss13[blk] = sb;
    __syncthreads();
  }
  const float r1 = glm_rms_ss13(s_ss13, post_eps);
  for (int blk = 0; blk < GLM_NBLK; ++blk) {
    const int n0 = (blk << 9) + tid, n1 = n0 + 256;
    const float ho0 = glm_rbf(__fadd_rn(h_row[n0], glm_centered(s_y[n0], r1, post_ffn_ln[n0])));
    const float ho1 = glm_rbf(__fadd_rn(h_row[n1], glm_centered(s_y[n1], r1, post_ffn_ln[n1])));
    h_row[n0] = ho0; h_row[n1] = ho1;
    s_y[n0] = ho0; s_y[n1] = ho1;
    const float sb = glm_blk_ss_256(ho0, ho1, s_red8);
    if (tid == 0) s_ss13[blk] = sb;
    __syncthreads();
  }
  if (!next_ln) return;
  const float r2 = glm_rms_ss13(s_ss13, eps);
  for (int blk = 0; blk < GLM_NBLK; ++blk) {
    const int n0 = (blk << 9) + tid, n1 = n0 + 256;
    const float x0 = __fmul_rn(glm_centered(s_y[n0], r2, next_ln[n0]), (float)sg_next_in[n0]);
    const float x1 = __fmul_rn(glm_centered(s_y[n1], r2, next_ln[n1]), (float)sg_next_in[n1]);
    glm_a8_tail_256(x0, x1, s_fw, &s_amax, qx + (size_t)tok * GLM_H + (blk << 9),
                    alpha + (size_t)tok * GLM_NBLK + blk);
    __syncthreads();
  }
}

void launch_glm_post_mlp_next_ln_a8(long long* ad, const float* us, const float* tau_d, const int8_t* sg_d_out,
                                    float* h, const uint16_t* post_ffn_ln, float post_eps,
                                    const uint16_t* next_ln, float eps, const int8_t* sg_next_in,
                                    int8_t* qx, float* alpha,
                                    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m,
                                    int M, cudaStream_t st) {
  if (M <= max_co_m) {
    launch_k(glm_post_mlp_next_ln_a8_13_kernel, dim3(GLM_NBLK, M), dim3(256), 0, st,
             ad, us, tau_d, sg_d_out, h, post_ffn_ln, post_eps, next_ln, eps, sg_next_in, qx, alpha,
             norm_ss, norm_cnt, norm_ep, M);
  } else {
    launch_k(glm_post_mlp_next_ln_a8_row_kernel, dim3(M), dim3(256), 0, st,
             ad, us, tau_d, sg_d_out, h, post_ffn_ln, post_eps, next_ln, eps, sg_next_in, qx, alpha, M);
  }
}

// Final norm (scaled RMSNorm, eps) + H512 A8 for the head.
__global__ void __launch_bounds__(256, 5) glm_final_norm_a8_13_kernel(
    float* __restrict__ h, const uint16_t* __restrict__ fnorm, float eps,
    const int8_t* __restrict__ sg_head_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha,
    float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_r;
  __shared__ unsigned s_amax;

  const int blk = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
  const int n0 = (blk << 9) + tid, n1 = n0 + 256;
  float* const h_row = h + (size_t)tok * GLM_H;
  const float x0 = h_row[n0], x1 = h_row[n1];

  float* const ss_tok = norm_ss + (size_t)tok * 32;
  const float sb = glm_blk_ss_256(x0, x1, s_red8);
  const float r = glm_sync_rms13(sb, blk, eps, ss_tok, norm_cnt + tok, norm_ep + tok, &s_r);
  const float y0 = glm_rbf(__fmul_rn(__fmul_rn(x0, r), glm_bf2f(fnorm[n0])));
  const float y1 = glm_rbf(__fmul_rn(__fmul_rn(x1, r), glm_bf2f(fnorm[n1])));
  const float z0 = __fmul_rn(y0, (float)sg_head_in[n0]);
  const float z1 = __fmul_rn(y1, (float)sg_head_in[n1]);
  glm_a8_tail_256(z0, z1, s_fw, &s_amax, qx + (size_t)tok * GLM_H + (blk << 9),
                  alpha + (size_t)tok * GLM_NBLK + blk);
}

__global__ void __launch_bounds__(256) glm_final_norm_a8_row_kernel(
    float* __restrict__ h, const uint16_t* __restrict__ fnorm, float eps,
    const int8_t* __restrict__ sg_head_in,
    int8_t* __restrict__ qx, float* __restrict__ alpha, int M) {
  pdl_wait(); pdl_trigger();
  __shared__ float s_fw[512];
  __shared__ float s_red8[8];
  __shared__ float s_ss13[13];
  __shared__ unsigned s_amax;

  const int tok = blockIdx.x, tid = threadIdx.x;
  float* const h_row = h + (size_t)tok * GLM_H;

  for (int blk = 0; blk < GLM_NBLK; ++blk) {
    const int n0 = (blk << 9) + tid, n1 = n0 + 256;
    const float sb = glm_blk_ss_256(h_row[n0], h_row[n1], s_red8);
    if (tid == 0) s_ss13[blk] = sb;
    __syncthreads();
  }
  const float r = glm_rms_ss13(s_ss13, eps);
  for (int blk = 0; blk < GLM_NBLK; ++blk) {
    const int n0 = (blk << 9) + tid, n1 = n0 + 256;
    const float y0 = glm_rbf(__fmul_rn(__fmul_rn(h_row[n0], r), glm_bf2f(fnorm[n0])));
    const float y1 = glm_rbf(__fmul_rn(__fmul_rn(h_row[n1], r), glm_bf2f(fnorm[n1])));
    const float z0 = __fmul_rn(y0, (float)sg_head_in[n0]);
    const float z1 = __fmul_rn(y1, (float)sg_head_in[n1]);
    glm_a8_tail_256(z0, z1, s_fw, &s_amax, qx + (size_t)tok * GLM_H + (blk << 9),
                    alpha + (size_t)tok * GLM_NBLK + blk);
    __syncthreads();
  }
}

void launch_glm_final_norm_a8(float* h, const uint16_t* fnorm, float eps, const int8_t* sg_head_in,
                              int8_t* qx, float* alpha,
                              float* norm_ss, unsigned* norm_cnt, unsigned* norm_ep, int max_co_m,
                              int M, cudaStream_t st) {
  if (M <= max_co_m) {
    launch_k(glm_final_norm_a8_13_kernel, dim3(GLM_NBLK, M), dim3(256), 0, st,
             h, fnorm, eps, sg_head_in, qx, alpha, norm_ss, norm_cnt, norm_ep, M);
  } else {
    launch_k(glm_final_norm_a8_row_kernel, dim3(M), dim3(256), 0, st,
             h, fnorm, eps, sg_head_in, qx, alpha, M);
  }
}

// Head: dequantize, logits * output_multiplier / softcap -> tanh -> * softcap,
// suppression mask, argmax.
template <bool Suppress>
__global__ void __launch_bounds__(256) glm_head_argmax_kernel(
    long long* __restrict__ ahead, const float* __restrict__ us, const float* __restrict__ tau_h, int V,
    float softcap, float output_multiplier,
    const uint8_t* __restrict__ suppressed, int row0,
    float* __restrict__ logits, int* __restrict__ d_tok_out, float* __restrict__ blk_val,
    int* __restrict__ blk_idx, unsigned* __restrict__ cnt, int* __restrict__ adv_pos,
    int* __restrict__ adv_tok, int adv_greedy) {
  pdl_wait(); pdl_trigger();
  __shared__ float sv[256];
  __shared__ int si[256];
  __shared__ int s_last;
  const int r = blockIdx.y, row = row0 + r;
  const float u = us[row];
  const float inv_cap = __fdiv_rn(output_multiplier, softcap);
  float* lg = logits + (size_t)r * V;
  float best = -FLT_MAX;
  int bi = 0x7fffffff;

  for (int v = blockIdx.x * 256 + threadIdx.x; v < V; v += gridDim.x * 256) {
    const long long acc = xsum_combine(reinterpret_cast<const float*>(ahead), 0, 0, V, r, v);
    float x = __fmul_rn(xsum_y(acc, u), tau_h[v]);
    x = __fmul_rn(softcap, tanhf(__fmul_rn(x, inv_cap)));
    if constexpr (Suppress) {
      if (suppressed[v]) x = -CUDART_INF_F;
    }
    lg[v] = x;
    if (x > best || (x == best && v < bi)) { best = x; bi = v; }
  }
  sv[threadIdx.x] = best;
  si[threadIdx.x] = bi;
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) {
      const float o = sv[threadIdx.x + s];
      const int oi = si[threadIdx.x + s];
      if (o > sv[threadIdx.x] || (o == sv[threadIdx.x] && oi < si[threadIdx.x])) {
        sv[threadIdx.x] = o;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    blk_val[r * 256 + blockIdx.x] = sv[0];
    blk_idx[r * 256 + blockIdx.x] = si[0];
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) s_last = (atomicAdd(cnt + r, 1u) & 255u) == 255u;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  sv[threadIdx.x] = __ldcg(blk_val + r * 256 + threadIdx.x);
  si[threadIdx.x] = __ldcg(blk_idx + r * 256 + threadIdx.x);
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (threadIdx.x < s) {
      const float o = sv[threadIdx.x + s];
      const int oi = si[threadIdx.x + s];
      if (o > sv[threadIdx.x] || (o == sv[threadIdx.x] && oi < si[threadIdx.x])) {
        sv[threadIdx.x] = o;
        si[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    d_tok_out[r] = si[0];
    if (adv_pos) {
      *adv_pos += 1;
      if (adv_greedy) *adv_tok = si[0];
    }
  }
}

void launch_glm_head_argmax(long long* ahead, const float* us, const float* tau_h, int V,
                            float softcap, float output_multiplier,
                            const uint8_t* suppressed, int row0, int rows,
                            float* logits, int* d_tok_out, float* blk_val, int* blk_idx,
                            unsigned* cnt, int* adv_pos, int* adv_tok, int adv_greedy,
                            cudaStream_t st) {
  const dim3 grid(256, rows), block(256);
  if (suppressed) {
    launch_k(glm_head_argmax_kernel<true>, grid, block, 0, st,
             ahead, us, tau_h, V, softcap, output_multiplier, suppressed, row0, logits, d_tok_out,
             blk_val, blk_idx, cnt, adv_pos, adv_tok, adv_greedy);
  } else {
    launch_k(glm_head_argmax_kernel<false>, grid, block, 0, st,
             ahead, us, tau_h, V, softcap, output_multiplier, suppressed, row0, logits, d_tok_out,
             blk_val, blk_idx, cnt, adv_pos, adv_tok, adv_greedy);
  }
}

}  // namespace yskn
