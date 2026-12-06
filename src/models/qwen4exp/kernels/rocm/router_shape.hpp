#pragma once
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {
using RouterFusedLaunch = void (*)(const void*, const float*, float*,
                                   std::uint32_t, std::uint32_t, std::uint32_t,
                                   std::int32_t*, float*, std::uint32_t,
                                   std::uint32_t, void*, hipStream_t);
RouterFusedLaunch ResolveFusedRouter(WeightType type);
inline bool RouterFusedShape(const void* w, const void* x, unsigned rows,
                             unsigned m, unsigned k, unsigned experts,
                             unsigned used, const void* state) {
  return state && rows && rows <= 8 && k % (32 * 4 * 4) == 0 &&
         experts <= 512 && experts <= m && used <= 32 &&
         ((reinterpret_cast<std::uintptr_t>(w) |
           reinterpret_cast<std::uintptr_t>(x)) %
              16 ==
          0);
}
}  // namespace gufo::models::qwen4exp::rocm
