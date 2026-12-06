#include <cmath>
#include <stdexcept>
#include <vector>

#include "src/kernels/rocm/attention/dense_rows.hpp"
#include "src/kernels/rocm/attention/strided_blas.hpp"
#include "tests/models/qwen/hip/support/device_buffer.hpp"

namespace {
using gufo::test::DeviceBuffer;
namespace att = gufo::hip::attention;

// Independent F32 row softmax, including every patch on both sides of the
// query. Distinct heads, ragged query tiles and padded output strides make
// head/token transpositions observable.
template<class T, unsigned Width, bool Blas>
void Check(hipblasHandle_t handle) {
  constexpr unsigned n = 23, heads = 3, row = heads * Width,
                     ld = row + (!Blas ? 8 : 0);
  constexpr bool matrix = !Blas && !std::is_same_v<T, float>;
  std::vector<T> q(n * row), k(n * row), v(n * row);
  auto qk = [](unsigned t, unsigned h, unsigned d) {
    return Blas ? (h * n + t) * Width + d : t * row + h * Width + d;
  };
  auto val = [&](unsigned t, unsigned h, unsigned d) {
    return matrix ? (h * Width + d) * n + t : qk(t, h, d);
  };
  for (unsigned t = 0; t < n; ++t)
    for (unsigned h = 0; h < heads; ++h)
      for (unsigned d = 0; d < Width; ++d) {
        q[qk(t, h, d)] = T((int((7 * t + 19 * h + 3 * d) % 29) - 14) / 13.F);
        k[qk(t, h, d)] = T((int((3 * t + 13 * h + 5 * d) % 31) - 15) / 16.F);
        v[val(t, h, d)] = T((int((11 * t + 5 * h + 7 * d) % 37) - 18) / 19.F);
      }
  DeviceBuffer<T> qa(q), ka(k), va(v), out(std::vector<T>(n * ld, T(91.F)));
  const float scale = 1.F / std::sqrt(float(Width));
  if constexpr (Blas) {
    constexpr unsigned tile = 13;
    DeviceBuffer<float> scores(heads * tile * n), output(heads * tile * Width);
    DeviceBuffer<T> probabilities(heads * tile * n);
    for (unsigned begin = 0; begin < n; begin += tile) {
      auto status = att::StridedBlas(
          handle, nullptr, qa.data(), ka.data(), va.data(), out.data(),
          scores.data(), probabilities.data(), output.data(), n, heads, Width,
          begin, std::min(tile, n - begin), scale);
      if (status != HIPBLAS_STATUS_SUCCESS)
        throw std::runtime_error("vision BLAS attention launch");
    }
  } else {
    att::DenseRows<T> map{qa.data(),
                          ka.data(),
                          va.data(),
                          out.data(),
                          n,
                          Width,
                          1,
                          row,
                          row,
                          matrix ? 1 : row,
                          matrix ? n : 1,
                          matrix ? Width * n : Width,
                          ld,
                          scale};
    if constexpr (matrix)
      att::LaunchWmmaRows<Width>(map, n, heads, nullptr);
    else
      att::LaunchPerQuery<Width>(map, n, heads, 1, nullptr);
  }
  const auto actual = out.CopyToHost();
  for (unsigned t = 0; t < n; ++t)
    for (unsigned d = row; d < ld; ++d)
      if (float(actual[t * ld + d]) != 91.F)
        throw std::runtime_error("vision attention overwrote output padding");
  for (unsigned t = 0; t < n; ++t)
    for (unsigned h = 0; h < heads; ++h) {
      float scores[n], m = -INFINITY;
      for (unsigned j = 0; j < n; ++j) {
        float dot = 0.F;
        for (unsigned d = 0; d < Width; ++d)
          dot = std::fma(float(q[qk(t, h, d)]), float(k[qk(j, h, d)]), dot);
        scores[j] = dot * scale;
        if constexpr (std::is_same_v<T, hip_bfloat16>)
          scores[j] = float(T(float(T(dot)) * scale));
        m = std::max(m, scores[j]);
      }
      float sum = 0.F;
      for (float& s : scores) {
        s = std::exp(s - m);
        sum += s;
      }
      float error = 0, energy = 0;
      for (unsigned d = 0; d < Width; ++d) {
        float expected = 0;
        for (unsigned j = 0; j < n; ++j) {
          const float p = scores[j] / sum;
          expected = std::fma(Blas ? float(T(p)) : p, float(v[val(j, h, d)]),
                              expected);
        }
        const float value = float(actual[t * ld + h * Width + d]);
        if (!std::isfinite(value))
          throw std::runtime_error("nonfinite vision attention");
        error += std::pow(value - expected, 2.F);
        energy += expected * expected;
      }
      const float eps = std::is_same_v<T, float>          ? 0x1p-23F
                        : std::is_same_v<T, hip_bfloat16> ? 0x1p-7F
                                                          : 0x1p-10F;
      if (std::sqrt(error / energy) > (std::is_same_v<T, float> ? 64 : 4) * eps)
        throw std::runtime_error(
            "vision attention differs from F32 projection");
    }
}
}  // namespace
int main() {
  hipblasHandle_t handle{};
  if (hipblasCreate(&handle) != HIPBLAS_STATUS_SUCCESS)
    return 1;
  Check<float, 64, false>(handle);
  Check<_Float16, 64, false>(handle);
  Check<__half, 72, true>(handle);
  Check<hip_bfloat16, 72, true>(handle);
  return hipblasDestroy(handle) != HIPBLAS_STATUS_SUCCESS;
}
