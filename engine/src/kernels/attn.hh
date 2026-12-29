// Attention block kernels (PLAN.md §10.4, §13).
#pragma once

#include <cstdint>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace omph::kernels {

// --- quantized KV (PLAN.md §13) -------------------------------------------
//
// By default K is stored as Q8 and V as Q4, in 32-element blocks along head_dim
// (Hadamard-rotated) with f16 scales in a separate stream. head_dim is 256, so
// there are 8 blocks per head per token: K is 272 B per head (256 + 16 of
// scales) and V is 144 B, against 1024 B each in f32. With k_q4 (OMPH_KV_K4,
// #81) K uses V's Q4 format too. The last `window` tokens are also kept exactly
// in an FP16 ring.

// The FP16 ring holds kKvRingExtra positions more than the window (#161):
// every query of a chunk of up to kKvRingExtra + 1 tokens reads its own last
// `window` keys from it, so a token's attention does not depend on how many
// tokens its step runs (a verification row is bit-identical to a decode step).
// 63 since #450: a short prefill chunk (an agent turn's tool result) takes the
// decode path's fixed splits instead of the flash kernel, and every query of it
// must still read its own exact window - 64 rows need this many extra slots
// (1.5 MiB of ring at 16 layers). Speculation's own backup is a separate buffer.
constexpr long long kKvRingExtra = 63;

// --- fused attention prep (#79) -------------------------------------------
//
// One launch for the Q/gate split, the QK RMSNorm, the partial NeoX RoPE on q
// and k, the Hadamard rotation of q, k and v (when `rotate`) and, when k_q8 is
// set, the quantized cache write at pos0 (+ the FP16 ring). head_dim must be
// 256.
struct AttnPrep {
    const float * qg = nullptr;      // (tokens, nh, 2 * hd): q | gate per head
    float * q = nullptr;             // (tokens, nh, hd)
    float * gate = nullptr;          // (tokens, nh, hd)
    float * k = nullptr;             // (tokens, nkv, hd), in place
    float * v = nullptr;             // (tokens, nkv, hd), in place
    const float * q_norm = nullptr;  // (hd)
    const float * k_norm = nullptr;  // (hd)
    long long tokens = 0;
    long long pos0 = 0;              // cache position of the first token
    // RoPE positions (#160). Text: cache position + rope_delta (an image fills
    // more cache rows than it advances positions). With images, mpos gives
    // (t, h, w) per token for the interleaved M-RoPE: frequency pair i takes
    // t / h / w for i mod 3 = 0 / 1 / 2 within 3 * sections[c].
    const int * mpos = nullptr;      // (tokens, 3) on the device, or null
    long long rope_delta = 0;
    int sections[3] = {0, 0, 0};
    long long nh = 0;
    long long nkv = 0;
    long long hd = 0;
    int n_rot = 0;
    float freq_base = 10000.0f;
    float eps = 1e-6f;
    bool rotate = false;             // Hadamard on q, k, v (quantized cache)
    uint8_t * k_q8 = nullptr;        // quantized cache, or null for f32
    __half * k_scales = nullptr;
    uint8_t * v_q4 = nullptr;
    __half * v_scales = nullptr;
    __half * k16 = nullptr;          // FP16 ring, or null
    __half * v16 = nullptr;
    long long ring = 0;              // its slots (window + kKvRingExtra)
    bool k_q4 = false;               // quantize K as Q4 into k_q8 (V's format, #81)
    // #409 step 3: with the streaming working set, rows at or beyond `kv_split`
    // (a cache position) are written to the staged pointers instead, at index
    // `t` of this call -- the device cache keeps only the resident prefix.
    // 0: no split, every row to the cache (the MTP block and the other modes).
    long long kv_split = 0;
    uint8_t * kst_q8 = nullptr;
    __half * kst_scales = nullptr;
    uint8_t * vst_q4 = nullptr;
    __half * vst_scales = nullptr;
    // The MTP block's KV fill (#124) writes K and V and nothing reads its q
    // heads: skip their blocks (a third of the grid) instead of normalizing and
    // rotating whatever fused_ holds (#315).
    bool skip_q = false;
};
bool attn_prep(const AttnPrep & a, hipStream_t stream);

// --- GQA-grouped flash attention (issue #59) -------------------------------
//
// One layer's KV cache, in either storage: f32 (k_f32/v_f32, (seq, nkv, hd)) or
// K Q8 / V Q4 with the optional FP16 window (the cache attn_prep writes).
struct KvCache {
    const float * k_f32 = nullptr;
    const float * v_f32 = nullptr;
    const uint8_t * k_q8 = nullptr;
    const void * k_scales = nullptr;
    const uint8_t * v_q4 = nullptr;
    const void * v_scales = nullptr;
    const void * k16 = nullptr;
    const void * v16 = nullptr;
    int64_t window = 0;  // the keys a query reads from the FP16 ring: its last `window`
    int64_t ring = 0;    // the ring's slots (window + kKvRingExtra)
    bool k_q4 = false;  // k_q8 holds K in V's Q4 format (#81)
    // #409 step 2: the cache position of the quantized buffers' first row, when
    // they hold a staged range of the history instead of the whole of it (0:
    // the buffers start at position 0, as everywhere else). The FP16 ring is
    // indexed by the true position either way.
    int64_t kbase = 0;
    // QSA (#573): per-query bitmap of selected `compress_ratio`-position blocks
    // (bit p/4 of word (p/4)/64). Null: dense causal attention.
    const uint64_t * qsa = nullptr;
    int64_t qsa_stride = 0;  // 64-bit words per query
    // scratch for a prefill chunk's per-workgroup unions of those rows (#578):
    // ceil(tokens / 16) rows of qsa_stride words
    uint64_t * qsa_union = nullptr;
};

// Causal attention with GQA and the sigmoid output gate. q, gate, out:
// (tokens, nh, hd), q post-RoPE (and rotated for a Q8/Q4 cache); query t sits
// at cache row seq - tokens + t. A
// workgroup serves a tile of query tokens times the nh/nkv query heads of one KV
// head, so each K/V block is read and dequantized once for all of them; the key
// range is split so a decode step still fills the GPU, and a second kernel
// merges the splits in a fixed order (deterministic), un-rotates V when
// `v_rotated` (Q8/Q4 cache) and applies the gate. Written for this model:
// head_dim 256 and 6 query heads per KV head. `work` must hold
// attention_gqa_work_bytes(tokens, ...).
bool attention_gqa(const float * q, const KvCache & kv, const float * gate, float * out,
                   int64_t tokens, int64_t seq, int64_t nh, int64_t nkv, int64_t hd, float scale,
                   bool v_rotated, void * work, size_t work_bytes, hipStream_t stream,
                   void * out_f16 = nullptr,  // set: out is ignored, f16 written here
                   bool allow_wmma = true,    // 16+ tokens: the WMMA prefill kernel (#97)
                   int64_t key_chunk = 0,     // > 0: keys per split, fixed for the run (#136)
                   bool dec_wmma = true);     // with key_chunk, < 16 tokens: WMMA tiles (#169)

// #409 step 2: the fixed-split geometry of a decode / verification call with a
// key chunk -- how many splits it uses at this sequence length and the keys
// each covers (a multiple of 16). splits == 0 when fixed chunks do not apply.
// The most query tokens such a call serves at once (the WMMA decode tile).
constexpr int64_t kAttentionDecTokens = 8;
struct AttentionSplits {
    int64_t splits = 0;
    int64_t keys = 0;
};
AttentionSplits attention_dec_splits(int64_t seq, int64_t key_chunk);

// The same call over the splits [split0, split0 + nsplits): the partials land
// at their global split indices in `work`, and with `merge` false the caller
// runs attention_gqa_merge at the end (the streaming design stages one group at
// a time, so the merge must be its own step). The quantized buffers may start
// at cache position `kv.kbase` (a staged range); the FP16 ring does not move.
// nsplits == 0 means "to the end". The prefill kernel has no fixed splits, so
// it only accepts the whole range (split0 0, nsplits 0 or 1): a prefill chunk
// that would read streamed rows is refused (see attn_layer's guard, #409).
bool attention_gqa_range(const float * q, const KvCache & kv, const float * gate, float * out,
                         int64_t tokens, int64_t seq, int64_t nh, int64_t nkv, int64_t hd,
                         float scale, bool v_rotated, void * work, size_t work_bytes,
                         hipStream_t stream, void * out_f16, bool allow_wmma, int64_t key_chunk,
                         bool dec_wmma, int64_t split0, int64_t nsplits, bool merge);

// OMPH_TEST_FA_ABL: the prefill attention's phases ablated for the profile (#191,
// #422): diagnostic only, wrong results, valid timings. Bits: 1 K staging, 2 V
// staging, 4 K q^T, 8 softmax, 16 V^T P, 32 O rescale.
void attention_set_ablation(int abl);
// OMPH_FA_RT1=N: the one-row-tile prefill shape below N tokens (#450 follow-up);
// 0 turns it off.
void attention_set_fa_rt1(int64_t tokens);

// The merge alone: the `splits` partials in `work` into out/out_f16, in order.
bool attention_gqa_merge(const float * work, const float * gate, float * out, void * out_f16,
                         int64_t tokens, int64_t nh, int64_t splits, bool v_rotated,
                         hipStream_t stream);

// Keys per split for a run whose sequences reach max_seq (a multiple of 16).// With a fixed chunk every query sums its keys in the same order in any call
// (a decode step or a speculative batch), so the two agree bit for bit.
int64_t attention_key_chunk(int64_t max_seq);

// Copies the FP16-ring rows of positions src_first .. src_first + count - 1
// from (src_k, src_v), laid out as `layers` rings of src_ring rows (slot =
// position % src_ring), to (dst_k, dst_v) laid out as `layers` rings of
// dst_ring rows at positions dst_first .. — the same ring for an in-place
// save/restore, or a compact buffer for the speculation backup (#98, #122,
// #342). row_bytes % 16 == 0.
bool kv_ring_copy(const void * src_k, const void * src_v, void * dst_k, void * dst_v,
                  int64_t layers, int64_t src_ring, int64_t src_first, int64_t dst_ring,
                  int64_t dst_first, int64_t row_bytes, int64_t count, hipStream_t stream);

// Workspace for any call with up to `max_tokens` query tokens (and, with a
// key chunk, sequences up to max_seq).
size_t attention_gqa_work_bytes(int64_t max_tokens, int64_t nh, int64_t nkv, int64_t hd,
                                int64_t max_seq = 0, int64_t key_chunk = 0);

} // namespace omph::kernels
