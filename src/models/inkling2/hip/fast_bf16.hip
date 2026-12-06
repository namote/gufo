#include "src/kernels/rocm/moe/mx_weight.hpp"
#include "src/kernels/rocm/moe/plain.hpp"
// Exact BF16 kernels for Inkling 2 Mini. See fast_bf16.hpp. MIT.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/models/inkling2/hip/fast_bf16.hpp"
#include "src/models/inkling2/mxfp8.hpp"

namespace gufo::models::inkling2::fast {
namespace {

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 ") + what + ": " +
                             hipGetErrorString(e));
}

struct Bf16Banks {
  Bf16Gemv banks;
  Bf16Plan plan;
  template<unsigned Tokens>
  __device__ void Project(unsigned tile, unsigned token, unsigned count,
                          unsigned k) const {
    int index = 0;
    while (index + 1 < banks.n && tile >= unsigned(plan.tile[index + 1]))
      ++index;
    const auto& bank = banks.m[index];
    const auto row = tile - plan.tile[index];
    const auto* w = static_cast<const hip_bfloat16*>(bank.w) +
                    size_t(bank.rowmap ? bank.rowmap[row] : int(row)) * k;
    float sums[Tokens];
    ::gufo::hip::gemm::RowDots(
        w, banks.x + size_t(token) * banks.ldx + size_t(bank.in) * k, k,
        banks.ldx, count, sums);
    if (threadIdx.x % 32 == 0)
      for (unsigned i = 0; i < count; ++i) {
        const float v = sums[i], cap = banks.softcap;
        bank.y[(size_t(token) + i) * bank.ys + row] =
            cap > 0 ? cap * tanhf(v / cap) : v;
      }
  }
};

__global__ void __launch_bounds__(256)
    k_check_mx8(const uint32_t* __restrict__ q, size_t nq4,
                const uint8_t* __restrict__ e, size_t ne,
                unsigned* __restrict__ bad) {
  unsigned f = 0;
  const size_t stride = (size_t)gridDim.x * 256;
  for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < nq4;
       i += stride) {
    const uint32_t w = q[i] & 0x7F7F7F7Fu;
    // a byte equal to 0x7F: (w ^ 0x7F7F7F7F) has a zero byte
    const uint32_t z = w ^ 0x7F7F7F7Fu;
    if ((z - 0x01010101u) & ~z & 0x80808080u)
      f |= 1u;
  }
  for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < ne; i += stride)
    if (e[i] < kMx8MinExponent || e[i] > kMx8MaxExponent)
      f |= 2u;
  if (f)
    atomicOr(bad, f);
}

}  // namespace

void CheckMx8(hipStream_t s, const void* codes, std::size_t n, const void* exps,
              std::size_t ne, unsigned* bad) {
  if (n % 4 || reinterpret_cast<std::uintptr_t>(codes) % 4)
    throw std::runtime_error("inkling2: mxfp8 check shape");
  k_check_mx8<<<1024, 256, 0, s>>>(static_cast<const uint32_t*>(codes), n / 4,
                                   static_cast<const uint8_t*>(exps), ne, bad);
  Chk("mxfp8 check");
}

void GemvBf16(hipStream_t s, const Bf16Gemv& g) {
  const Bf16Plan p = PlanBf16(g);
  if (!p.ok || g.x == nullptr)
    throw std::runtime_error("inkling2: bf16 gemv shape");
  for (int i = 0; i < g.n; ++i)
    if (!g.m[i].w || !g.m[i].y)
      throw std::runtime_error("inkling2: bf16 gemv operand");
  ::gufo::hip::gemm::LaunchRowMap(Bf16Banks{g, p}, g.nb, p.tiles, g.k, s);
  Chk("bf16 gemv");
}

void MoeGemvBf16(hipStream_t s, const void* w, int rows, int k,
                 const float* scale, const float* x, int ldx, int gdiv,
                 const Bf16MoeGroups& g, int experts, int pairs, float* out,
                 int ldo, const void* mx_exp) {
  namespace moe = ::gufo::hip::moe;
  if (k < 1 || rows < 1 || experts < 1 || pairs < 1 || ldx < k || ldo < rows ||
      (mx_exp && k % 32))
    throw std::runtime_error("inkling2: bf16 expert gemv shape");
  const moe::Rows map{.pairs = unsigned(pairs),
                      .experts = unsigned(experts),
                      .input_divisor = unsigned(gdiv ? gdiv : 1),
                      .ldx = size_t(ldx),
                      .ldy = size_t(ldo),
                      .scale = scale};
  auto launch = [&](auto weight) {
    moe::ProjectPlain<decltype(weight), true>(weight, w, x, out, rows, k, map,
                                              std::min(experts, pairs), s, g);
  };
  if (mx_exp)
    launch(moe::MxWeight{static_cast<const uint8_t*>(mx_exp)});
  else
    launch(moe::ScalarWeight<hip_bfloat16>{});
  Chk("bf16 expert gemv");
}

}  // namespace gufo::models::inkling2::fast
