// Exact BF16 kernels for Inkling 2 Mini decode, verification, batched decode,
// the DSpark drafter and the dense prefill GEMMs (I7A-DESIGN.md). MIT.
//
// The dense path widens BF16 weights exactly and preserves its F32
// activations. Each wave streams a weight row across a group of tokens.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

// The HIP stream type, declared as hip_runtime.h does (the plan test reads
// this header without HIP).
typedef struct ihipStream_t* hipStream_t;

namespace gufo::models::inkling2::fast {

/// One BF16 matrix of a GemvBf16 launch: y[b * ys + r] = W[row(r)] . x_b,
/// r < rows, with x_b = x + b * ldx + in * k and row(r) = rowmap ? rowmap[r]
/// : r (rows of W are k BF16 values each).
struct Bf16Mat {
  const void* w = nullptr;
  int rows = 0;
  int in = 0;
  float* y = nullptr;
  int ys = 0;
  const int* rowmap = nullptr;  // device, `rows` entries (or null)
};
struct Bf16Gemv {
  static constexpr int kMaxMats = 8;
  Bf16Mat m[kMaxMats];
  int n = 0;
  int k = 2304;
  const float* x = nullptr;
  int ldx = 0;          // token stride of x (floats)
  int nb = 1;           // tokens
  float softcap = 0.f;  // > 0: y = softcap * tanh(. / softcap)
};

/// Waves per block; rows a wave takes (one tile); tokens per grid row.
inline constexpr int kBf16Waves = 8;
inline constexpr int kBf16TokenGroup = 4;
[[nodiscard]] constexpr bool Bf16SupportedK(int k) {
  return k > 0;
}
/// In the shared dense launch, each wave owns one row of one matrix.
/// Matrix i owns rows [tile[i], tile[i+1]) in the grid.
struct Bf16Plan {
  bool ok = false;
  int tile[Bf16Gemv::kMaxMats + 1] = {};
  int tiles = 0;
  int blocks = 0;
  int groups = 0;
};
[[nodiscard]] constexpr Bf16Plan PlanBf16(const Bf16Gemv& g) {
  Bf16Plan p{};
  if (!Bf16SupportedK(g.k) || g.n < 1 || g.n > Bf16Gemv::kMaxMats || g.nb < 1 ||
      g.ldx < 0 || (g.nb > 1 && g.ldx == 0))
    return p;
  for (int i = 0; i < g.n; ++i) {
    if (g.m[i].rows < 1 ||
        g.m[i].rows > std::numeric_limits<int>::max() - p.tiles ||
        g.m[i].in < 0 || (g.nb > 1 && g.m[i].ys <= 0))
      return p;
    p.tile[i] = p.tiles;
    p.tiles += g.m[i].rows;
  }
  p.tile[g.n] = p.tiles;
  p.blocks = 1 + (p.tiles - 1) / kBf16Waves;
  p.groups = 1 + (g.nb - 1) / kBf16TokenGroup;
  p.ok = true;
  return p;
}

/// The matrix that owns tile `t` (< tile[n]) of a plan: the kernel's lookup.
[[nodiscard]] constexpr int Bf16TileMatrix(
    const int (&tile)[Bf16Gemv::kMaxMats + 1], int n, int t) {
  int m = 0;
  for (int i = 1; i < Bf16Gemv::kMaxMats; ++i)
    if (i < n && t >= tile[i])
      m = i;
  return m;
}

/// The matrices of `g`, every token: see Bf16Mat. Throws on a shape the
/// kernels do not take (PlanBf16 not ok).
void GemvBf16(hipStream_t s, const Bf16Gemv& g);

/// Pairs grouped by expert (fast::MoeRouteGroup's output).
struct Bf16MoeGroups {
  const int* sorted;  // [pairs]
  const int* ue;      // [128] used experts
  const int* ub;      // [128] first index into `sorted` of each
  const int* un;      // [128] pair count of each
  const int* nd;      // [1] used experts
};
/// out[p * ldo + r] = (scale ? scale[e] : 1) * W_e[r] . x[(gdiv ? p / gdiv
/// : p) * ldx] for every pair p, e its expert (`w`: experts of `rows` x k BF16
/// rows, back to back), r < rows; `slots` >= the used experts. The
/// arithmetic of kernels.hpp MoeGemm. With `mx_exp`, `w` holds MXFP8 experts
/// instead (rows of k E4M3 codes; `mx_exp` rows of k / 32 UE8M0 exponents,
/// mxfp8.hpp): the same outputs as their BF16 expansion, bit for bit.
void MoeGemvBf16(hipStream_t s, const void* w, int rows, int k,
                 const float* scale, const float* x, int ldx, int gdiv,
                 const Bf16MoeGroups& g, int slots, float* out, int ldo,
                 const void* mx_exp = nullptr);

/// ORs into `*bad` (device): 1 when one of the `n` E4M3 codes is NaN, 2 when
/// one of the `ne` UE8M0 exponents is outside the exact range of mxfp8.hpp.
/// The engine refuses such MXFP8 experts at load.
void CheckMx8(hipStream_t s, const void* codes, std::size_t n, const void* exps,
              std::size_t ne, unsigned* bad);

}  // namespace gufo::models::inkling2::fast
