// Every OMPH_* environment switch of the runner, parsed once (#100).
//
// They are A/B switches, validation references and ablations, not features:
// the defaults are what the engine runs. Ablations give wrong results with
// valid timings.
#pragma once

#include <cstdint>

namespace omph::runtime {

struct EnvOptions {
    // --- KV cache
    bool kv_host = false;       // OMPH_KV_HOST: exact f32 cache in pinned host RAM (reference)
    // OMPH_HOST_STAGE_MIB=N: how much VRAM OMPH_KV_HOST may use for a per-layer
    // f32 copy of the cache (instead of one buffer the layers overwrite, refilled
    // per call: 8 KiB per token per layer, #316). 0: as much as fits after
    // everything else is allocated, leaving 512 MiB free; negative: off.
    int64_t host_stage_mib = 0;
    bool kv_f32 = false;        // OMPH_KV_F32: exact f32 cache in VRAM instead of K Q8 / V Q4
    bool kv_k4 = false;         // OMPH_KV_K4: K in V's Q4 format too (#81, experiment)
    // K4 on these attention layers (0-based over the 16 attention layers, bit i),
    // the rest Q8 (#175): by default the eight least sensitive ones, measured one
    // layer at a time (bench/results/k4-per-layer-175.txt). OMPH_KV_K4_LAYERS=i,j,...
    // replaces the set, OMPH_KV_K4_LAYERS=none keeps every layer Q8.
    static constexpr uint64_t kDefaultK4Layers = (1u << 2) | (1u << 4) | (1u << 5) | (1u << 6) |
                                                 (1u << 7) | (1u << 9) | (1u << 11) | (1u << 15);
    uint64_t kv_k4_layers = kDefaultK4Layers;
    // OMPH_KV_WINDOW=N: the FP16 ring holds the last N tokens (0 = off). 512 since
    // #318: at 16k it halves the mixed K4/K8 cache's KL against the exact f32 one
    // (0.00356 -> 0.00147 mean, top-1 97.9 -> 98.8 %) for ~25 MiB of VRAM (the
    // ring alone: the speculation backup holds spec_max rows since #342) and no
    // measurable step time (bench/results/fp16-window-318.txt); 256 and 128 are the
    // points below it, OMPH_KV_WINDOW=128 the pre-#318 behaviour.
    int64_t kv_window = 512;
    // OMPH_KV_STREAM=1: keep the authoritative copy of the quantized cache in
    // pinned host RAM (#409 step 1): every row attn_prep writes is mirrored
    // there, byte for byte, in the device layout. The mirror is not read yet
    // (the streaming ring comes in step 3), so a run with it must be
    // bit-identical to one without, and the device cache stays complete. It
    // needs the quantized cache: OMPH_KV_F32 / OMPH_KV_HOST refuse it.
    bool kv_stream = false;
    // OMPH_KV_STREAM_CHECK=1: after every mirror write, read the same rows back
    // from the device and compare them with the mirror, stopping at the first
    // difference. What it catches: a copy that failed and an offset that ran
    // past the store (doubles that write's traffic). What it cannot catch: a
    // wrong-but-in-bounds offset, read back by the same arithmetic that wrote
    // it -- step 3, where attention reads the store, is the content witness.
    bool kv_stream_check = false;
    // OMPH_DFLASH_FULL_INJECT=1: the drafter's prefill injection runs over every
    // prompt row again, as before #449 (the A/B; the default injects only the
    // rows that can still be in the drafter's ring when the prompt ends).
    bool dflash_full_inject = false;
    // OMPH_ATTN_SHORT_TOKENS=N: a prefill chunk of N rows or fewer takes the
    // decode path's fixed key splits instead of the flash kernel, whose grid is
    // one workgroup per 32 rows (#450). 32 is the measured default (a 32-token
    // turn: -13 % of the prefill at 60k, -16 % at 100k, -3 % at 25k); a 64-row
    // chunk measured *slower* (the fixed splits then re-read the cache once per
    // 8-row group), so the threshold stays at 32. 0: the flash path.
    int64_t attn_short_tokens = 32;
    // OMPH_SPEC_ROWS=N: the verification's row budget (drafts + 1). 16 is the
    // measured default; 24/32 let an n-gram chain run to its match instead of
    // being cut by the budget (#415, #454). Costs ~25 MB of buffers and a
    // longer verification per step.
    int64_t spec_rows = 16;
    // OMPH_FA_RT1=N: the prefill attention takes the one-row-tile shape below N
    // query rows (#450 follow-up: the grid doubles where it does not fill the
    // CUs). Default 64; 0: always the two-row-tile shape.
    int64_t fa_rt1 = 64;
    // OMPH_ATTN_SPLIT_GROUPS=N: run the quantized decode / verification
    // attention in N groups of its fixed key splits, each group staged into a
    // buffer of its own (#409 step 2: the shape host streaming needs, with the
    // rows still copied from VRAM). 0 or 1: the single call.
    int64_t attn_split_groups = 0;
    // OMPH_KV_STREAM_MIB=N: how much VRAM the resident quantized KV may use
    // (#409 step 3). The device cache keeps its first R rows, R derived from N
    // and rounded down to whole key chunks (every split is then wholly resident
    // or wholly streamed); rows at or beyond R live in the pinned host store
    // and are staged a group of splits at a time. Requires OMPH_KV_STREAM.
    // 0: off, the whole context resident (the pre-#409 behaviour).
    int64_t kv_stream_mib = 0;

    // --- decode paths (A/B switches)
    bool overlap = false;       // OMPH_OVERLAP: a side stream for sibling GEMVs (#71; off by default, #189)
    int stage_mib = 20;         // OMPH_STAGE_MIB=N: f16 weight slices of ~N MiB (0: whole)
    int gemm_min = 16;          // OMPH_GEMM_MIN=T: --gemv runs of T+ tokens take the GEMM path
    bool no_fused_gemm = false; // OMPH_NO_FUSED_GEMM: dequant to f16, then the GEMM (#141)
    bool attn_scalar = false;   // OMPH_ATTN_SCALAR: prefill attention without WMMA (#97)
    bool attn_dec_scalar = false;  // OMPH_ATTN_DEC_SCALAR: decode / verification attention on the scalar kernel (#169)
    bool gdn_serial = false;    // OMPH_GDN_SERIAL: a chunk's delta rule in one launch (#96)
    bool gdn_exact = false;     // OMPH_GDN_EXACT: prefill delta rule per token, not the chunked WY form (#240)
    bool no_b4 = false;         // OMPH_NO_B4: no NT-token GEMVs (verification, --gemv prefill)
    bool spec_pointmass = false;  // OMPH_SPEC_POINTMASS: sampled MTP drafts keep the point-mass rule (#394, A/B)
    bool no_group = false;      // OMPH_NO_GROUP: sibling GEMVs as separate launches (#214)
    bool moe_no_rows = false;   // OMPH_MOE_NO_ROWS: MoE verifications per (token, expert) slot (#551)
    bool moe_layer_lru = false; // OMPH_MOE_LAYER_LRU: the expert cache's LRU slots per layer (#550)
    bool mtp_qsa = false;       // OMPH_MTP_QSA=1: the MTP layer runs its indexer (a loss at 12k; #573)
    bool no_swiglu_gemm = false;  // OMPH_NO_SWIGLU_GEMM: the FFN's up GEMM writes f32, then swiglu_f16 (#221)
    int64_t mtp_window = 16384;  // OMPH_MTP_WINDOW=N: the MTP block attends 16 sinks + the last N..2N positions (0: all; #171)
    int64_t draft_vocab = 98304;  // OMPH_DRAFT_VOCAB=N: MTP drafts over the first N token ids (0: all; the head's tile height rounds N down, #340)
    bool no_bf16_gemv = false;  // OMPH_NO_BF16_GEMV: BF16 weights through the f16 path
    bool no_f16_cache = false;  // OMPH_NO_F16_CACHE: re-convert f16-path weights every call
    bool host_argmax = false;   // OMPH_HOST_ARGMAX: greedy argmax on the host (#102)
    // OMPH_MOE_HOST_MIB=N: how many MiB of a mixture-of-experts model's routed
    // expert weights live in pinned host memory instead of VRAM (#495). -1:
    // as much as it takes to fit the card (what is free minus a margin).
    int64_t moe_host_mib = -1;
    bool gdn_per_token = false; // OMPH_GDN_PER_TOKEN: one delta-net launch per token (#96)

    // --- ablations (wrong results, valid timings)
    bool skip_attn = false;     // OMPH_SKIP_ATTN: no attention blocks
    bool skip_ffn = false;      // OMPH_SKIP_FFN: no FFN blocks
    bool skip_blocks = false;   // OMPH_SKIP_BLOCKS: no attention / delta-net / FFN at all
    bool skip_gemv = false;     // OMPH_SKIP_GEMV: no fused GEMVs
    int skip_gemv_type = -1;    // OMPH_SKIP_GEMV_TYPE=T: no GEMVs of GGUF type T (#63)
    bool skip_stage = false;    // OMPH_SKIP_STAGE: no f16 staging + GEMMs

    // --- diagnostics
    bool timing = false;        // OMPH_TIMING: VRAM after load, per-step GPU and wall times
    bool phases = false;        // OMPH_PHASES: per-phase GPU totals (stage / gemm / gemv /
                                // blocks); their events perturb the step, keep apart
    bool trace_alloc = false;   // OMPH_TRACE_ALLOC: every f16 scratch allocation
    bool trace_f16 = false;     // OMPH_TRACE_F16: matmuls that fall back to the f16 path
    bool trace_stage = false;   // OMPH_TRACE_STAGE: every f16 staging / cache hit
    bool spec_check = false;    // OMPH_SPEC_CHECK: verify every speculative rollback (slow)
    bool check_finite = false;  // OMPH_CHECK_FINITE: refuse logits rows with NaN / Inf (#315)
    int test_bad_side = 0;      // OMPH_TEST_BAD_SIDE=N: the rejected side stream back after N steps (#144)
    int test_mrope = 0;         // OMPH_TEST_MROPE=swap|flat: image positions with h / w swapped, or
                                // sequential (validation of the M-RoPE layout, #160)
    int ngram = 1;              // OMPH_NGRAM=0: no n-gram (prompt lookup) drafts (#199)
    int ngram_min = 4;          // OMPH_NGRAM_MIN=N: an n-gram draft needs N proposed tokens (#199)
    float dflash_keep = 0.12f;  // OMPH_DFLASH_KEEP=P: draft position n only while the measured chance
                                // that drafts 1..n are all kept is >= P (0: always all, #245)
    float dflash_pmin = 0.0f;   // OMPH_DFLASH_PMIN=P: DFlash2 drafts stop where the selector's best
                                // candidate has softmax probability < P (#245)
    int64_t dflash_window = 1792;  // OMPH_DFLASH_WINDOW=N: the drafter's attention window (0: the model's
                                   // dflash.attention.sliding_window). The default deviates from the
                                   // trained 2048 because 1792 measured >= 2048 on every text tried
                                   // (#417 follow-up, bench/results/dflash-window-417.txt); 1024 wins
                                   // more on local text (code +6 %, repetitive +3 %) and loses badly on
                                   // tasks whose context is far back (file edits -40 %)
    int64_t dflash_masks = 15;  // OMPH_DFLASH_MASKS=N: the DFlash2 block drafts N masks (1..15, #414).
                                // 15 with the 1792 window measured >= 11 everywhere tried (prose +3.7 %,
                                // edit +1.0 %, code and repetitive tie); 7 is the trained block_size - 1
    int64_t dflash_blocks = 1;  // OMPH_DFLASH_BLOCKS=2: chain two *trained* blocks (7 masks each) instead
                                // of one long out-of-training block: the second is conditioned on the first
                                // through the ring (#433)
    int test_q8act = 0;         // OMPH_TEST_Q8ACT=B: every prefill GEMM's input quantized to int8 in blocks
                                // of B along k and back: an int8 GEMM's numerics (#213)
    int test_fa_abl = 0;        // OMPH_TEST_FA_ABL=N: the prefill attention's phases ablated (#191, #422):
                                // 1 K staging, 2 V staging, 4 K q^T, 8 softmax, 16 V^T P, 32 O rescale

    static EnvOptions from_env();
};

} // namespace omph::runtime
