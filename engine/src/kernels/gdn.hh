// Gated delta net kernels (PLAN.md §10.2, autoregressive path).
#pragma once

#include <cstdint>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace omph::kernels {

// One token of a Gated DeltaNet layer after its projections, in one launch
// (PLAN.md §10.2; #78, #83): per value head, the conv1d + silu of its q / k
// (key head h % n_kh) and v from the qkv projection and the conv state, the L2
// norm of q and k, the gates (beta = sigmoid(beta_raw), decay =
// exp(softplus(alpha_raw + dt_bias) * ssm_a), the raw gates being this head's
// rows of the BF16 beta / alpha projections dotted with x16), the delta rule on the head's
// state (decay, sk = S^T k, d = (v - sk) * beta, S += k (x) d, o = l2_scale *
// S^T q) and the gated RMSNorm (o / sqrt(mean(o^2) + eps_norm) * norm_w *
// silu(z)) written as f16. State size s = 128; one 256-thread workgroup per
// value head. Launch t = 0 .. tokens - 1 in order; t = 0 also shifts the conv
// state from conv_cur into conv_new.
struct GdnStep {
    __half * state = nullptr;          // (heads, 128, 128), f16 (#273)
    const float * qkv = nullptr;       // (tokens, channels): q | k | v
    const float * conv_w = nullptr;    // (channels, conv_k)
    const float * conv_cur = nullptr;  // (conv_k - 1, channels)
    float * conv_new = nullptr;        // (conv_k - 1, channels)
    const __half * x16 = nullptr;      // (k_in) the normed layer input, token t
    const uint16_t * w_beta = nullptr;   // (heads, k_in) BF16 beta projection
    const uint16_t * w_alpha = nullptr;  // (heads, k_in) BF16 alpha projection
    // The same two rows as f32, for the models that store them that way
    // (qwen35moe, #493); ab_f32 picks the kernel instantiation.
    const float * w_beta_f32 = nullptr;
    const float * w_alpha_f32 = nullptr;
    bool ab_f32 = false;
    long long k_in = 0;
    const float * dt_bias = nullptr;   // (heads)
    const float * ssm_a = nullptr;     // (heads)
    const float * z = nullptr;         // (heads, 128), token t
    const float * norm_w = nullptr;    // (128)
    __half * out16 = nullptr;          // (heads, 128), token t
    long long tokens = 0;
    long long t = 0;
    long long channels = 0;
    long long q_dims = 0;
    long long kv_dims = 0;
    long long conv_k = 0;
    long long n_kh = 0;
    float eps_l2 = 0.0f;               // the L2 norm's eps / s
    float l2_scale = 0.0f;             // 1 / sqrt(s), also the output scale
    float eps_norm = 0.0f;
    // qwen4exp's gated norm uses sigmoid(z) instead of silu(z) (#573): the one
    // numerical difference from Qwen3.5's delta net in the reference.
    bool z_sigmoid = false;
    // Speculative verification (#122), all optional:
    __half * state_out = nullptr;       // the updated state goes here instead of `state`
    float * replay = nullptr;          // per token t: gdn_replay_floats(heads, n_kh) floats at
                                       // t * that, the token's rank-1 factors (decay, k, d)
    float * conv_hist = nullptr;       // at t = 0: [conv_cur; qkv] rows, (conv_k - 1 + tokens)
                                       // x channels, to rebuild the tail of a shorter prefix
    // gdn_chunk only: gdn_work_floats(tokens, heads, n_kh) floats of scratch, which
    // selects the token-parallel form (#96).
    float * work = nullptr;
    // gdn_chunk with work, prefill only (no replay / state_out): gdn_wy_floats(tokens,
    // heads) floats of scratch, which selects the chunked WY form of the recurrence
    // (#240): 64-token chunks, the intra-chunk work as f16 WMMAs with f32
    // accumulation, the state in f32 accumulators. Not bit-identical to gdn_step.
    float * wy = nullptr;
};
bool gdn_step(const GdnStep & a, int64_t heads, hipStream_t stream);

// All `tokens` tokens of a chunk in one launch (#96): x16, z and out16 point
// at the chunk's first token (strides k_in, heads * 128, heads * 128); t is
// ignored. The state is read from `state` once and written to `state_out` (or
// `state`) once; replay / conv_hist record every token as gdn_step would. The
// result equals `tokens` gdn_step launches bit for bit.
// With a.work set, the chunk runs as four launches, still bit for bit: the
// token-parallel parts first (conv + L2 norms, the gates, for every token and
// head), then the recurrence alone, whose 128 value columns are independent
// and so spread over many waves with no barrier per token, then the gated norms.
bool gdn_chunk(const GdnStep & a, int64_t heads, hipStream_t stream);

// Scratch floats of the token-parallel gdn_chunk: per token, the conv output
// of every channel (q | k | v: n_kh * 256 + heads * 128), the delta rule's
// output (heads * 128) and (beta, decay) per head.
inline int64_t gdn_work_floats(const int64_t tokens, const int64_t heads, const int64_t n_kh) {
    return tokens * (n_kh * 256 + heads * 256 + heads * 2);
}

// Scratch floats of the WY form (#240): each token's log decay, then per
// 64-token chunk K^T, K, Q (f16) per key head and T, P (f16), g, beta per value head;
// then the delta rule's output with the last chunk's rows padded to 64.
constexpr int64_t kWyChunk = 64;
constexpr int64_t kWyKeyFloats = 12288;
constexpr int64_t kWyHeadFloats = 6272;
inline int64_t gdn_wy_floats(const int64_t tokens, const int64_t heads, const int64_t n_kh) {
    const int64_t lg = (tokens * heads + 15) / 16 * 16;
    const int64_t chunks = (tokens + kWyChunk - 1) / kWyChunk;
    return lg + chunks * (n_kh * kWyKeyFloats + heads * kWyHeadFloats) + chunks * kWyChunk * heads * 128;
}

// Floats of one token's replay record: decay (heads), k (n_kh x 128), d (heads x 128).
inline int64_t gdn_replay_floats(const int64_t heads, const int64_t n_kh) {
    return heads + n_kh * 128 + heads * 128;
}

// Applies the first `tokens` records of `replay` to `state` in place:
// S <- decay S; S <- S + k d^T per token, the float operations of gdn_step in
// its order, so the result equals the state gdn_step reached after them,
// bit for bit (#104).
bool gdn_replay(__half * state, const float * replay, int64_t tokens, int64_t heads,
                int64_t n_kh, hipStream_t stream);

// conv_dst rows r < conv_k - 1 = conv_hist rows accepted + r: the conv tail after
// the first `accepted` tokens of a recorded step.
bool gdn_conv_select(const float * conv_hist, float * conv_dst, int64_t accepted,
                     int64_t conv_k, int64_t channels, hipStream_t stream);

// Every recurrent layer's rollback after a partly rejected verification in
// one launch (#255): per layer, gdn_replay of `accepted` records on its state
// and gdn_conv_select of its conv tail, the same operations (bit-identical).
constexpr int kGdnRollbackMax = 64;
struct GdnRollback {
    __half * state[kGdnRollbackMax];
    const float * replay[kGdnRollbackMax];
    const float * conv_hist[kGdnRollbackMax];
    float * conv_dst[kGdnRollbackMax];
    int layers = 0;
};
bool gdn_rollback(const GdnRollback & r, int64_t accepted, int64_t heads, int64_t n_kh, int64_t conv_k,
                  int64_t channels, hipStream_t stream);

} // namespace omph::kernels
