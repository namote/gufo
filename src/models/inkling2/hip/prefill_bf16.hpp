// BF16 WMMA prefill for Inkling 2 Mini's BF16 matrices (dense projections of
// the official checkpoint) and its BF16 or MXFP8 experts (layers 20-23).
// MIT.
//
// The F32 activations are split into `nt` BF16 terms (x = t0 + t1 + t2;
// every term but the last truncated, the last rounded to nearest even, so
// three terms are exact for |x| above about 2^-110, where the last term is
// still a normal BF16, and one is the nearest BF16), and each 16x16x16 tile
// runs one BF16 WMMA per term into a partial sum per 64-k step, which is added
// to the F32 total on the VALU (a WMMA chain over all of K was biased toward
// zero by about 3e-5 relative on 2304-long sums). The weights are BF16
// (MXFP8 converted exactly, mxfp8.hpp), so the products are exact.
//
// Width independence: an output's arithmetic is the same sequence of WMMAs
// and adds (ascending k in steps of 16, terms in order) whatever the tile, the
// ubatch width or the token's place in it, so a token's bits do not depend on
// how a prompt is chunked. Decode, verification and batched decode keep the
// exact VALU kernels (fast_bf16.hpp); prefill bits differ from them.
#pragma once
#include "src/kernels/rocm/moe/dispatch.hpp"

typedef struct ihipStream_t* hipStream_t;

namespace gufo::models::inkling2::fast {

struct MoeWs;

/// Terms of the split the kernels take.
[[nodiscard]] constexpr bool PrefillTermsOk(int nt) {
  return nt >= 1 && nt <= 3;
}

/// x [n][ldx] F32 (the first k columns) -> nt planes [nt][n][k] BF16.
void SplitBf16(hipStream_t s, const float* x, int ldx, int n, int k, int nt,
               void* planes);

/// out[t * ldo + r] = W[r] . x_t (t < n, r < rows), W BF16 [rows][k], x_t the
/// planes of SplitBf16(n, k, nt).
void GemmBf16Wmma(hipStream_t s, const void* w, int rows, int k,
                  const void* planes, int nt, int n, float* out, int ldo);
/// Several such matrices of one k and n in one launch (each its own planes
/// and output): small matrices fill the GPU beside large ones. The same
/// bits as one launch each.
inline constexpr int kMaxWmmaMats = 5;
struct Bf16WmmaMat {
  const void* w;
  int rows;
  const void* planes;
  float* out;
  int ldo;
};
void GemmBf16WmmaMulti(hipStream_t s, const Bf16WmmaMat* m, int nm, int k,
                       int nt, int n);

/// The routed experts of a prefill ubatch (fast::MoeRoute's work items of
/// `tile` = 32 or 128 pairs). `w`: BF16 experts, or MXFP8 E4M3 codes with
/// `mx_exp` their UE8M0 exponents; `escale`: optional per-expert scale of
/// the products (as kernels.hpp MoeGemm).
/// Gate/up + SITU: hplanes = SplitBf16 of the ubatch's MoE inputs (n tokens
/// of 2304), act = nt planes [nt][pairs][1152] (pairs = the plane stride, at
/// least the ubatch's pairs) indexed by sorted position.
void MoeGuBf16Wmma(hipStream_t s, const void* w, const void* mx_exp,
                   const float* escale, const void* hplanes, int n, int nt,
                   const MoeWs& ws, int max_items, int tile, void* act,
                   int pairs, float beta, float lb, int ff, int hidden,
                   ::gufo::hip::moe::Rows map);
/// Down: weighted rows of every (token, slot) pair into out [n * 8][2304]
/// (fast::MoeTail sums them), from the act planes of MoeGuBf16Wmma.
void MoeDownBf16Wmma(hipStream_t s, const void* w, const void* mx_exp,
                     const float* escale, const void* act, int pairs, int nt,
                     const MoeWs& ws, int max_items, int tile, float* out,
                     int ff, int hidden, ::gufo::hip::moe::Rows map);

}  // namespace gufo::models::inkling2::fast
