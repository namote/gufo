#include "src/kernels/rocm/ggml/grouped.hpp"
#include "src/kernels/rocm/ggml/grouped_kernel.hpp"

namespace gufo::hip::ggml {
namespace {
template<int Width, core::GgmlType Type, bool Gate = false, bool Ragged = true>
void Project(const void* w, const float* x, float* y, std::size_t tokens,
             std::size_t outputs, std::size_t k, hipStream_t stream) {
  // IQ4's sixteen-lane group holds two sets of partials. Use a full
  // logical wave for wider token tiles to keep them in registers.
  constexpr bool iq4 = Type == core::GgmlType::kIQ4_XS;
  constexpr unsigned lanes = iq4 && Width <= 4 ? 16 : 32;
  // Width-16 Q4_K/Q5_K holds each row's carried strip sub-block (one load
  // decodes two steps); four rows keep that and the 16-token partials in
  // registers.
  constexpr bool q45 =
      Type == core::GgmlType::kQ4_K || Type == core::GgmlType::kQ5_K;
  constexpr unsigned rows = Width == 16 ? (iq4 ? 2 : (q45 ? 4 : 6)) : 4;
  constexpr unsigned waves = 8;
  // A strip lane's two sub-blocks share one stage (LaneSub16).
  constexpr unsigned tiles =
      Sub16OrderOf(Type) != Sub16Order::kLinear && Width <= 4 ? 2 : 1;
  constexpr unsigned rows_per_block = waves * rows * (32 / lanes);
  const dim3 grid((outputs + rows_per_block - 1) / rows_per_block,
                  (tokens + Width - 1) / Width);
  SmallBatchKQuantExactFp32GEMMKernel<waves, Width, rows, Type, tiles, 4, 0,
                                      !Gate, 1, 64, lanes, Width >= 8, Gate,
                                      Ragged>
      <<<grid, waves * 32, 0, stream>>>(w, x, y, outputs, k, tokens);
}

template<bool Gate>
bool Run(core::GgmlType type, const void* w, const float* x, float* y,
         std::size_t n, std::size_t m, std::size_t k, hipStream_t stream) {
  if (n < 2 || !m || !k || k % 256 != 0)
    return false;
  if constexpr (!Gate) {
    if (!FitsSmallBatch32BitIndices(n, m, k, QuantRowBytes(type, k)))
      return false;
  }
  using T = core::GgmlType;
  const auto launch = [&]<T Type>() {
    if constexpr (Gate) {
      Project<16, Type, true, true>(w, x, y, n, m, k, stream);
    } else {
      switch (n) {
        case 2:
          Project<2, Type, false, false>(w, x, y, n, m, k, stream);
          break;
        case 3:
          Project<3, Type, false, false>(w, x, y, n, m, k, stream);
          break;
        case 4:
          Project<4, Type, false, false>(w, x, y, n, m, k, stream);
          break;
        case 5:
          Project<5, Type, false, false>(w, x, y, n, m, k, stream);
          break;
        case 6:
          Project<6, Type, false, false>(w, x, y, n, m, k, stream);
          break;
        case 7:
          Project<7, Type, false, false>(w, x, y, n, m, k, stream);
          break;
        case 8:
          Project<8, Type, false, false>(w, x, y, n, m, k, stream);
          break;
        default:
          Project<16, Type, false, true>(w, x, y, n, m, k, stream);
          break;
      }
    }
    return true;
  };
  switch (type) {
    case T::kQ4_K:
      return launch.template operator()<T::kQ4_K>();
    case T::kQ5_K:
      return launch.template operator()<T::kQ5_K>();
    case T::kIQ4_XS:
      return launch.template operator()<T::kIQ4_XS>();
    case T::kQ6_K:
      if constexpr (!Gate)
        return launch.template operator()<T::kQ6_K>();
      return false;
    // Linear-order K16 formats (QuantWarpBlockDot's ScaledSub16Step).
    case T::kIQ4_NL:
      if constexpr (!Gate)
        return launch.template operator()<T::kIQ4_NL>();
      return false;
    case T::kQ3_K:
      if constexpr (!Gate)
        return launch.template operator()<T::kQ3_K>();
      return false;
    default:
      return false;
  }
}
}  // namespace

hipError_t PrepareGroupedProjection() {
  // Project<4,kQ4_K> is in the separately compiled wave64 code object.
  const auto kernel =
      SmallBatchKQuantExactFp32GEMMKernel<8, 4, 4, core::GgmlType::kQ4_K, 2, 4,
                                          0, true, 1, 64, 32, false, false,
                                          false>;
  hipFuncAttributes attributes{};
  return hipFuncGetAttributes(&attributes,
                              reinterpret_cast<const void*>(kernel));
}

bool TryProjectGrouped(core::GgmlType type, const void* w, const float* x,
                       float* y, std::size_t n, std::size_t m, std::size_t k,
                       hipStream_t stream) {
  return Run<false>(type, w, x, y, n, m, k, stream);
}
bool TryPackedSwiGlu(core::GgmlType type, const void* w, const float* x,
                     float* y, std::size_t n, std::size_t ff, std::size_t k,
                     hipStream_t stream) {
  return PackedSwiGluShape(ff, k) && PackedSwiGluRows(n) &&
         Run<true>(type, w, x, y, n, 2 * ff, k, stream);
}
}  // namespace gufo::hip::ggml
