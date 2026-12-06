#include <limits>

#include "src/kernels/rocm/w8a8/direct_gemm_kernel.hpp"

namespace gufo::hip::detail {
bool TryLaunchQ8SmallBatchWave64(const void* w, const float* x, float* y,
                                 std::size_t batch, std::size_t m,
                                 std::size_t k, hipStream_t stream,
                                 std::size_t groups) {
  // The vector stage indexes weights, activations and results with 32 bits.
  // Distribute wide output projections by token; deep reductions share weights.
  constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
  if (!batch || !groups || groups > 4 || !m || !k || k % 32 || k > limit ||
      batch > limit / groups || m > limit / ((k / 32) * sizeof(Q8_0Block)) ||
      k > limit / (batch * groups) || m > limit / (batch * groups))
    return false;
  const bool up = m / k >= 2;
  const bool down = k / m >= 2;
  const bool grouped_projection = m >= 128 && k >= 1024;
  if (groups == 1 && batch > 16 && batch <= 36 && grouped_projection) {
    // Mask only the final group's loads/stores. Keeping adjacent groups in
    // one launch reuses weights instead of rereading them for a short tail.
    const auto launch = [&]<std::size_t Width, std::size_t Groups,
                            std::size_t Rows, std::size_t Step = Width,
                            bool Distributed = false>() {
      SmallBatchQ8_0ExactFp32VecGEMMKernel<16, Width, Rows, true, true, 64,
                                           Groups, Step, Distributed, true>
          <<<((m + 16 * Rows - 1) / (16 * Rows)) * Groups, 512, 0, stream>>>(
              w, x, y, m, k, batch);
    };
    if (batch <= 24) {
      launch.template operator()<12, 2, 4>();
    } else if (batch <= 32) {
      if (m >= k)
        launch.template operator()<16, 2, 3, 1, true>();
      else if (down)
        launch.template operator()<16, 2, 3, 1, false>();
      else
        launch.template operator()<16, 2, 3, 16, true>();
    } else {
      launch.template operator()<12, 3, 4>();
    }
    return true;
  }
  if (batch == 16 && groups >= 1 && groups <= 4 && grouped_projection) {
    const auto launch = [&]<std::size_t Groups>() {
      const auto launch_shape = [&]<std::size_t Step, bool Distributed>() {
        SmallBatchQ8_0ExactFp32VecGEMMKernel<16, 16, 3, true, true, 64, Groups,
                                             Step, Distributed>
            <<<((m + 47) / 48) * Groups, 512, 0, stream>>>(w, x, y, m, k);
      };
      if constexpr (Groups == 1) {
        if (up)
          launch_shape.template operator()<1, true>();
        else
          launch_shape.template operator()<1, false>();
      } else {
        if (up)
          launch_shape.template operator()<1, true>();
        else if (down)
          launch_shape.template operator()<1, false>();
        else
          launch_shape.template operator()<16, true>();
      }
    };
    switch (groups) {
      case 1:
        launch.template operator()<1>();
        break;
      case 2:
        launch.template operator()<2>();
        break;
      case 3:
        launch.template operator()<3>();
        break;
      case 4:
        launch.template operator()<4>();
        break;
    }
    return true;
  }
  if (groups != 1)
    return false;
  if (batch == 12 && grouped_projection) {
    SmallBatchQ8_0ExactFp32VecGEMMKernel<16, 12, 4, true, true, 64>
        <<<(m + 63) / 64, 512, 0, stream>>>(w, x, y, m, k);
    return true;
  }
  if (batch == 6 && grouped_projection && down) {
    SmallBatchQ8_0ExactFp32VecGEMMKernel<8, 6, 4, true, false, 64>
        <<<(m + 31) / 32, 256, 0, stream>>>(w, x, y, m, k);
    return true;
  }
  return false;
}

}  // namespace gufo::hip::detail
