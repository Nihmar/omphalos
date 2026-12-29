// Fused dequant + dot GEMVs, one per GGUF type, on the repacked layouts of
// format/repack.hh (PLAN.md §10.1).
#pragma once

#include <cstdint>

#include <hip/hip_runtime.h>

namespace omph::kernels {

// y[r] = dot(w_row_r, x) for a Q4_K tensor in the layout of format/repack.hh.
//   packed: base of the repacked tensor
//   x_f16:  k activation values (k % 256 == 0), y: rows results
bool gemv_q4k(const void * packed, const void * x_f16, float * y, int64_t rows, int64_t k,
              hipStream_t stream);

// The first `rows` rows of a repacked Q4_K tensor of `total_rows` rows (#217:
// the MTP drafts' vocabulary prefix of the output head); the repacked layout's
// sections are the whole tensor's, so a row prefix needs no copy.
bool gemv_q4k_prefix(const void * packed, const void * x_f16, float * y, int64_t total_rows, int64_t rows,
                     int64_t k, hipStream_t stream);

// Same contract for a tensor in the repacked IQ4_XS layout.
bool gemv_iq4_xs(const void * packed, const void * x_f16, float * y, int64_t rows, int64_t k,
                 hipStream_t stream);

// Same contract for a tensor in the repacked IQ3_XXS layout (4-byte grid
// lookups, a 4-bit scale and four 7-bit sign indices per 32-weight sub-block).
bool gemv_iq3_xxs(const void * packed, const void * x_f16, float * y, int64_t rows, int64_t k,
                  hipStream_t stream);

// Same contract for a tensor in the repacked IQ3_S layout (9-bit grid indices,
/// four sign-mask bytes per 32-weight sub-block, packed 4-bit scales).
bool gemv_iq3_s(const void * packed, const void * x_f16, float * y, int64_t rows, int64_t k,
                hipStream_t stream);

// Max resident workgroups per CU for each kernel (occupancy probe).
struct GemvOccupancy {
    int q4k = 0;
    int iq4 = 0;
    int iq3 = 0;
    int iq3s = 0;
    int block = 0;
    size_t smem_q4k = 0;
    size_t smem_iq4 = 0;
    size_t smem_iq3 = 0;
    size_t smem_iq3s = 0;
};
GemvOccupancy gemv_occupancy();

// Same contract for a tensor in the repacked Q2_K layout (2-bit quants, a 4-bit
// scale and a 4-bit min per 16-weight sub-block).
bool gemv_q2k(const void * packed, const void * x_f16, float * y, int64_t rows, int64_t k,
              hipStream_t stream);

// Same contract for a tensor in the repacked Q6_K layout (6-bit quants split
// over ql/qh, signed 8-bit scales per 16 weights).
bool gemv_q6k(const void * packed, const void * x_f16, float * y, int64_t rows, int64_t k,
              hipStream_t stream);

// Same contract for IQ2_XS and IQ2_XXS in their repacked layouts (8-byte grid
// entries, a 4-bit scale per 32-weight sub-block, sign indices resolved with the
// 128-byte table).
bool gemv_iq2_xs(const void * packed, const void * x_f16, float * y, int64_t rows, int64_t k,
                 hipStream_t stream);
bool gemv_iq2_xxs(const void * packed, const void * x_f16, float * y, int64_t rows, int64_t k,
                  hipStream_t stream);

// Same contract for a tensor in the repacked IQ2_S layout (10-bit grid indices
// into a 1024-entry grid, sign masks, 4-bit scales).
// IQ1_M on the GGUF blocks as they are (identity "repack").
// The legacy 32-wide types from their GGUF blocks (#492): Q8_0's d f16 plus 32
// int8, Q4_0's d f16 plus 16 nibble bytes (the low ones first); Q8_0 with
// rows % 16 == 0 is in tiles (#563) and takes the tile GEMV.
bool gemv_q8_0(const void * blocks, const void * x_f16, float * y, int64_t rows, int64_t k,
               hipStream_t stream);
bool gemv_q4_0(const void * blocks, const void * x_f16, float * y, int64_t rows, int64_t k,
               hipStream_t stream);

// Q3_K from its GGUF blocks (#541: the Q2_K_L's down experts), single token.
bool gemv_q3k(const void * blocks, const void * x_f16, float * y, int64_t rows, int64_t k, hipStream_t stream);

// Q5_K: the tile GEMV when rows % 16 == 0 (#563), else from its GGUF blocks
// (#492): d, dmin, the 6-bit scales and the fifth bit of each weight (qh).
bool gemv_q5k(const void * blocks, const void * x_f16, float * y, int64_t rows, int64_t k,
              hipStream_t stream);
// 1..4 tokens per weight read of the GGUF-block types (Q8_0 8, Q4_0 2, Q5_K
// 13; #496): token t's x at x + t * k, its y at y + t * rows, each token's
// result its one-token kernel's bit for bit. gemv_multi takes them at 2..4.
bool gemv_q5k_n(const void * blocks, const void * x_f16, float * y, int64_t rows, int64_t k, int nt,
                hipStream_t stream);
// Q8_0 / Q4_0 gate and up of one shape on one token and their SwiGLU into f16
// (#522: the MoE shared expert), each sum bit for bit gemv_q8_0's / gemv_q4_0's.
bool gemv_legacy_gu(uint32_t type, const void * gate, const void * up, const void * x_f16, void * out_f16,
                    int64_t rows, int64_t k, hipStream_t stream);
bool gemv_legacy_n(uint32_t type, const void * blocks, const void * x_f16, float * y, int64_t rows,
                   int64_t k, int nt, hipStream_t stream);

bool gemv_iq1_m(const void * blocks, const void * x_f16, float * y, int64_t rows, int64_t k,
                hipStream_t stream);

bool gemv_iq2_s(const void * packed, const void * x_f16, float * y, int64_t rows, int64_t k,
                hipStream_t stream);

// BF16 weights (type 30), single token: a plain dot product, no codebook.
// One launch for every selected expert of a 3-D tensor's slice (#497): the
// device ids pick the expert per slot (no host round trip), `exps[expert]` its
// slice (a device array of pointers into VRAM or pinned host memory, #512),
// and the slot's rows of output go to y + slot * rows. Slot s reads the x row
// s / slots_per_x: topk for the gate / up of T tokens (slot t * topk + j reads
// token t), 1 for the down projections (a row per slot). A slot's work does not
// depend on the slot count, so T tokens give each token's decode result bit for
// bit (#496). False for a type without a tile body, a legacy 32-wide one
// (Q8_0 / Q4_0, #540) or Q3_K (#541).
constexpr int64_t kMoeMaxSlots = 256;  // 32 verified tokens x topk 8 (#555)
// The gate and up projections of the same slots and their SwiGLU in one
// launch (#522): out_f16[slot * rows + r] = f16(silu(gate . x) * (up . x)), the
// sums bit for bit those of two gemv_moe calls and the SwiGLU swiglu_f16's.
// Both tensors of one tile type, or of Q8_0 / Q4_0 (#540); false otherwise
// (the caller falls back).
bool gemv_moe_gu(uint32_t type, const void * const * gate, const void * const * up, const void * ids,
                 const void * x_f16, void * out_f16, int64_t rows, int64_t k, int64_t slots,
                 int64_t slots_per_x, hipStream_t stream);
bool gemv_moe(uint32_t type, const void * const * exps, const void * ids,
              const void * x_f16, float * y, int64_t rows, int64_t k, int64_t slots,
              int64_t slots_per_x, hipStream_t stream);
// A verification's experts grouped (#551): moe_order's table (act: the chosen
// experts; offs / counts: each one's gathered rows, at most max_n <= 32, the
// block's tokens, #555) and one workgroup column per chosen expert (max_act
// bounds act[0]), so an expert's weights are read once for all of its tokens.
// Gathered row r reads x row xrows[r] (gate / up: the token) or r (xrows null:
// the down projection) and writes row r; each row is gemv_moe's /
// gemv_moe_gu's result for its slot bit for bit. Tile types only (false
// otherwise).
bool gemv_moe_rows(uint32_t type, const void * const * exps, const void * act, const void * offs,
                   const void * counts, const void * xrows, const void * x_f16, float * y, int64_t rows,
                   int64_t k, int64_t max_act, int64_t max_n, hipStream_t stream);
bool gemv_moe_rows_type(uint32_t type);  // the types gemv_moe_rows / _gu take
bool gemv_moe_rows_gu(uint32_t type, const void * const * gate, const void * const * up, const void * act,
                      const void * offs, const void * counts, const void * xrows, const void * x_f16,
                      void * out_f16, int64_t rows, int64_t k, int64_t max_act, int64_t max_n, hipStream_t stream);

bool gemv_bf16(const void * w, const void * x_f16, float * y, int64_t rows, int64_t k,
               hipStream_t stream);

// NT = 2..4 tokens per weight read for a repacked tensor of `type` (#126):
// x_f16 holds the NT activation vectors back to back (stride k), y the NT
// result vectors (stride rows). False for a type without the form.
// 1..16 tokens of a type with WMMA tile kernels (IQ3_S, IQ3_XXS, IQ4_XS, Q4_K,
// IQ2_S, Q2_K, IQ2_XS, IQ2_XXS, Q6_K, IQ1_M; #178, #244, #253, #258, #275) in
// one launch, and 5..16 tokens of the other repacked types (#244: their
// 1..4-token bodies back to back on each block's rows); every row bit-identical
// to the single-token call. False otherwise (nothing issued).
bool gemv_tokens(uint32_t type, const void * packed, const void * x_f16, float * y, int64_t rows, int64_t k,
                 int nt, hipStream_t stream);

bool gemv_multi(uint32_t type, const void * packed, const void * x_f16, float * y, int64_t rows,
                int64_t k, int nt, hipStream_t stream);

// The gate of Qwen4's hyper-connection mix for 1..16 tokens (#578), in two
// launches instead of four: lo = f16(silu(down x / hc)), then y + y_lo = f16
// halves of the mean over the hc streams of xn * sigmoid(up lo). x_f16 is xn in
// f16. Q8_0 tiles (the types of both published files), hc = 4, a 256-wide lo;
// false (nothing issued) otherwise.
bool gemv_hc(uint32_t down_type, const void * down, uint32_t up_type, const void * up, const void * x_f16,
             const float * xn, void * lo_f16, void * y_f16, void * y_lo_f16, int64_t ne, int64_t hc, int64_t lr,
             int nt, hipStream_t stream);

// The sibling GEMVs of one input (2..kGemvGroupMax tensors, the same k) for
// NT = 1..16 tokens (a speculative verification) in one launch (#214, #255):
// each member's results as gemv_multi / gemv_tokens give them, bit for bit.
// False (nothing issued) for another token count or a member type without a
// body.
constexpr int kGemvGroupMax = 3;
struct GemvGroupItem {
    uint32_t type;
    const void * packed;
    float * y;
    int64_t rows;
    int64_t k;
};
bool gemv_group(const GemvGroupItem * items, int n, const void * x_f16, int nt, hipStream_t stream);

// f16 rows (rows x k, row-major) of a tensor in its repacked layout, for the
// GEMM path of a --gemv runner (M8). False for a type without a repacked
// layout: use dequantize() on the GGUF bytes (IQ1_M's GGUF layout, when its
// rows are not a multiple of 16, is the only one left in this model).
// Rows row0 .. row0 + nrows - 1 only (nrows < 0: to the end), written from dst_f16.
bool dequant_repacked(uint32_t type, const void * packed, void * dst_f16, int64_t rows, int64_t k,
                      hipStream_t stream, int64_t row0 = 0, int64_t nrows = -1);

} // namespace omph::kernels
