#include "src/kernels/rocm/moe/bf16_tile.hpp"
// BF16 WMMA prefill for Inkling 2 Mini. See prefill_bf16.hpp. MIT.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/kernels/rocm/gemm/tiled.hpp"
#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/hip/prefill_bf16.hpp"
#include "src/models/inkling2/mxfp8.hpp"

namespace gufo::models::inkling2::fast {
namespace {

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string("inkling2 ") + what + ": " +
                             hipGetErrorString(e));
}

void CheckTerms(int nt) {
  if (!PrefillTermsOk(nt))
    throw std::runtime_error("inkling2: bf16 prefill terms");
}
}  // namespace

void SplitBf16(hipStream_t s, const float* x, int ldx, int n, int k, int nt,
               void* planes) {
  CheckTerms(nt);
  if (n < 1)
    return;
  if (k % 4 || ldx % 4 || reinterpret_cast<std::uintptr_t>(x) % 16)
    throw std::runtime_error("inkling2: bf16 split shape");
  const size_t total = (size_t)n * (k / 4);
  const auto launch = [&]<int Terms>() {
    ::gufo::hip::moe::SplitPlanes<Terms><<<(total + 255) / 256, 256, 0, s>>>(
        x, ldx, n, k, static_cast<uint16_t*>(planes));
  };
  if (nt == 1)
    launch.template operator()<1>();
  else if (nt == 2)
    launch.template operator()<2>();
  else
    launch.template operator()<3>();
  Chk("bf16 split");
}

void GemmBf16Wmma(hipStream_t s, const void* w, int rows, int k,
                  const void* planes, int nt, int n, float* out, int ldo) {
  const Bf16WmmaMat m{w, rows, planes, out, ldo};
  GemmBf16WmmaMulti(s, &m, 1, k, nt, n);
}

namespace {
struct DenseBf16Banks {
  Bf16WmmaMat matrix[kMaxWmmaMats];
  unsigned start[kMaxWmmaMats];
  unsigned n, k, nm;
  __device__ auto Get(unsigned index, unsigned row_tile) const {
    unsigned m = 0;
    while (m + 1 < nm && index >= start[m + 1])
      ++m;
    const auto& bank = matrix[m];
    return ::gufo::hip::gemm::LinearTile<true, hip_bfloat16, hip_bfloat16>{
        static_cast<const hip_bfloat16*>(bank.w),
        static_cast<const hip_bfloat16*>(bank.planes),
        k,
        k,
        size_t(n) * k,
        n,
        unsigned(bank.rows),
        (index - start[m]) * row_tile,
        {bank.out, size_t(bank.ldo)}};
  }
};
}  // namespace
void GemmBf16WmmaMulti(hipStream_t s, const Bf16WmmaMat* m, int nm, int k,
                       int nt, int n) {
  CheckTerms(nt);
  if (n < 1)
    return;
  if (nm < 1 || nm > kMaxWmmaMats || k <= 0)
    throw std::runtime_error("inkling2: bf16 wmma gemm shape");
  DenseBf16Banks banks{};
  banks.n = n;
  banks.k = k;
  banks.nm = nm;
  unsigned blocks = 0;
  for (int i = 0; i < nm; ++i) {
    if (m[i].rows <= 0 || m[i].ldo < m[i].rows || !m[i].w || !m[i].planes ||
        !m[i].out)
      throw std::runtime_error("inkling2: bf16 wmma gemm shape");
    banks.matrix[i] = m[i];
    banks.start[i] = blocks;
    blocks += (unsigned(m[i].rows) + 127) / 128;
  }
  const dim3 grid(blocks, (n + 127) / 128);
  if (nt == 1)
    ::gufo::hip::gemm::TiledGemm<true, 128, 128, 4, 2, 1>
        <<<grid, 256, 0, s>>>(banks, k);
  else if (nt == 2)
    ::gufo::hip::gemm::TiledGemm<true, 128, 128, 4, 2, 2>
        <<<grid, 256, 0, s>>>(banks, k);
  else
    ::gufo::hip::gemm::TiledGemm<true, 128, 128, 4, 2, 3>
        <<<grid, 256, 0, s>>>(banks, k);
  Chk("bf16 wmma gemm");
}

void MoeGuBf16Wmma(hipStream_t s, const void* w, const void* mx_exp,
                   const float* escale, const void* hplanes, int n, int nt,
                   const MoeWs& ws, int max_items, int tile, void* act,
                   int pairs, float beta, float lb, int ff, int hidden,
                   ::gufo::hip::moe::Rows map) {
  CheckTerms(nt);
  ::gufo::hip::moe::Bf16ExpertTile a{w,
                                     static_cast<const uint8_t*>(mx_exp),
                                     escale,
                                     static_cast<const uint16_t*>(hplanes),
                                     size_t(n) * hidden,
                                     ws.postok,
                                     ws.nitems,
                                     ws.item_e,
                                     ws.item_start,
                                     ws.item_n,
                                     nullptr,
                                     static_cast<uint16_t*>(act),
                                     size_t(pairs) * ff,
                                     nullptr,
                                     nullptr,
                                     unsigned(2 * ff),
                                     unsigned(hidden),
                                     beta,
                                     lb};
  ::gufo::hip::moe::ProjectBf16Tiles<true>(s, a, map, max_items, tile, nt);
  Chk("bf16 wmma expert gate/up");
}

void MoeDownBf16Wmma(hipStream_t s, const void* w, const void* mx_exp,
                     const float* escale, const void* act, int pairs, int nt,
                     const MoeWs& ws, int max_items, int tile, float* out,
                     int ff, int hidden, ::gufo::hip::moe::Rows map) {
  CheckTerms(nt);
  ::gufo::hip::moe::Bf16ExpertTile a{w,
                                     static_cast<const uint8_t*>(mx_exp),
                                     escale,
                                     static_cast<const uint16_t*>(act),
                                     size_t(pairs) * ff,
                                     nullptr,
                                     ws.nitems,
                                     ws.item_e,
                                     ws.item_start,
                                     ws.item_n,
                                     out,
                                     nullptr,
                                     0,
                                     ws.pair,
                                     ws.posw,
                                     unsigned(hidden),
                                     unsigned(ff)};
  ::gufo::hip::moe::ProjectBf16Tiles<false>(s, a, map, max_items, tile, nt);
  Chk("bf16 wmma expert down");
}

}  // namespace gufo::models::inkling2::fast
