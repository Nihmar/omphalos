// Elementwise / reduction kernels for the naive path (PLAN.md §10.6).
#pragma once

#include <cstdint>

#include "kernels/argmax_key.hh"

#include <hip/hip_runtime.h>

namespace omph::kernels {

// dst[i] = (half)src[i]
bool cast_f32_to_f16(const float * src, void * dst, int64_t n, hipStream_t stream);

// y[row, :] = x[row, :] / sqrt(mean(x^2) + eps) * w[:] * scale
bool rms_norm(const float * x, const float * w, float * y, int64_t rows, int64_t n, float eps,
              float scale, hipStream_t stream);

// x[i] += y[i], in place; out[i] = x[i] + y[i].
bool add_inplace(float * x, const float * y, int64_t n, hipStream_t stream);
bool add_out(const float * x, const float * y, float * out, int64_t n, hipStream_t stream);

// y (f16) = rms_norm(a + b) * w per row of n; b and sum_out may be null, else
// sum_out (f32) receives a + b, the residual stream. n % 4 == 0, n <= 8192.
// y_lo (f16, optional) receives what y's rounding lost, f16(v - f32(y)): the
// MoE router reads y + y_lo, an f32 input to within 2^-22 (#547).
bool add_rms_norm_f16(const float * a, const float * b, float * sum_out, const float * w,
                      void * y_f16, int64_t rows, int64_t n, float eps, hipStream_t stream,
                      void * y_lo_f16 = nullptr);

// Greedy argmax of x[0..n) on the device (#102): *key = max over i of
// argmax_key_pack(x[i], i) (kernels/argmax_key.hh), so the token is
// argmax_key_index(*key) — the lowest index among equal maxima, as the host
// argmax_finite picks it (-0.0 counts as +0.0; a non-finite value never wins,
// and a row with none gives index 0, #318/#335). `key` (8 bytes, device) is
// cleared and written on `stream`; n < 2^32.
bool argmax_f32(const float * x, int64_t n, unsigned long long * key, hipStream_t stream);

// The wave size the kernels were compiled for, or 0 if the probe fails. Every
// kernel assumes 32 (gfx1200's default): five-step shuffle reductions, `lane =
// tid & 31`, one wave per 32-element quantization block. A -mwavefrontsize64
// build would reduce over half a wave and be silently wrong, so the tools
// refuse to run unless this is 32 (#99). One translation unit stands for all:
// they share the target's flags.
int kernel_wave_size();

// out[i] = silu(x[i]) * y[i], written as f16 — the SwiGLU epilogue feeding the
// down projection.
bool swiglu_f16(const float * x, const float * y, void * out_f16, int64_t n, hipStream_t stream);

// rows x k f16 values quantized to int8 in blocks of `block` (32..1024, a
// multiple of 32) along k with one scale each (amax / 127, as llama.cpp's
// q8_1), and back to f16: the activations an int8 GEMM would see (#213).
bool q8_roundtrip_f16(const void * x, void * out, int64_t rows, int64_t k, int block, hipStream_t stream);

// --- qwen4exp (#573) ---

// Hyper-connections keep `hc` residual streams of `ne` values per token.
// The mix's normalized input: out[t, s*ne + d] = x[t, s*ne + d] * rsqrt(mean
// over d of x^2 + eps) * w[s*ne + d] (w is the [ne, hc] gamma the converter
// wrote as one vector, stream-major per token like x).
bool hc_norm(const float * x, const float * w, float * out, int64_t tokens, int64_t ne,
             int64_t hc, float eps, hipStream_t stream);

// The mixed stream: y[t*ne + d] = (1/hc) * sum over s of
// x[t, s*ne + d] * sigmoid(gate[t, s*ne + d]), in f16; y_lo gets what the
// rounding dropped, for the expert router (#547).
bool hc_gated_mean(const float * x, const float * gate, void * y_f16, void * y_lo_f16, int64_t tokens,
                   int64_t ne, int64_t hc, hipStream_t stream);

// The block output back into every stream: res[t, s*ne + d] +=
// blk[t*ne + d] * 2 * sigmoid(inject[t*hc + s]) (2*sigmoid centres the weights
// on 1, so a zero injection is a plain residual add).
bool hc_combine(float * res, const float * blk, const float * inject, int64_t tokens, int64_t ne,
                int64_t hc, hipStream_t stream);

// The per-layer embedding's gate: gate[i] = sigmoid(sign(s[i]) *
// sqrt(clamp(|s[i]|, 1e-6, inf))) - the reference's signed square root.
bool ple_gate(const float * s, float * gate, int64_t n, hipStream_t stream);

// The per-layer embedding's dilated depthwise causal conv, its silu, and the
// three-way add: out[t, c] = hidden[t, c] + gated[t, c] + silu(sum over k of
// w[k, c] * padded[t + hist - (kern-1-k)*dil, c]). `padded` holds the conv
// history's `hist` rows followed by this forward's `tokens` rows, each
// `channels` f32; `w` is the [kern, channels] kernel.
bool ple_conv_add(const float * padded, const float * w, const float * hidden,
                  const float * gated, float * out, int64_t tokens, int64_t hist,
                  int64_t channels, int64_t kern, int64_t dil, hipStream_t stream);

// --- qwen4exp helpers ---

// out[t, s*ne + d] = x[t*ne + d] for every stream: the embedding replicated
// into the hyper-connection residual.
bool hc_broadcast(const float * x, float * out, int64_t tokens, int64_t ne, int64_t hc,
                  hipStream_t stream);

// v = x[i] * scale, out[i] = v / (1 + exp(-v)) in f16.
bool silu_f16(const float * x, void * out, int64_t n, float scale, hipStream_t stream);

// out[t*hc + s] = scale * sum over d of a[t, s*ne + d] * b[t, s*ne + d]: the
// per-stream dot of the per-layer embedding's key and query.
bool hc_dot(const float * a, const float * b, float * out, int64_t tokens, int64_t ne,
            int64_t hc, float scale, hipStream_t stream);

// out[t, s*ne + d] = v[t*ne + d] * gate[t*hc + s]: the value broadcast over
// the streams and gated.
bool ple_broadcast_gate(const float * v, const float * gate, float * out, int64_t tokens,
                        int64_t ne, int64_t hc, hipStream_t stream);

// The front of a hyper-connection mix in one launch (#578), for hc = 4 streams
// of ne = 2048: the pending sub-layer output into the streams (hc_combine with
// the previous mix's `inj`; blk null: nothing pending), hc_norm of the result
// into xn and, as f16, xn_f16, and - inject [hc][hc*ne] not null - this mix's
// scatter weights inj[t*hc + s] = (1/hc) * sum over i of inject[s][i] * xn[t][i].
bool hc_pre(float * x, const float * blk, const float * gamma, const float * inject, float * inj, float * xn,
            void * xn_f16, int64_t tokens, int64_t ne, int64_t hc, float eps, hipStream_t stream);

// The qwen4exp MTP block's eh_proj input (#573): per token, the token
// embedding normed with `enorm` [ne] repeated over the hc streams, and the
// trunk residual [hc*ne] normed once with `hnorm` [hc*ne] and split per
// stream; both as f16 in cat, stream after stream, [e_norm; h_norm] each.
bool qwen4_eh_input(const float * embed, const float * h, const float * enorm,
                    const float * hnorm, void * cat_f16, int64_t tokens, int64_t ne, int64_t hc,
                    float eps, hipStream_t stream);

} // namespace omph::kernels
