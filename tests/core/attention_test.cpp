// The host part of the ROCm attention operator against materialized F32
// QK, masked softmax and PV. The oracle only reads uncompressed floats.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "src/kernels/rocm/attention/kv_value.hpp"
#include "src/kernels/rocm/attention/online.hpp"
#include "src/kernels/rocm/attention/row_geometry.hpp"

namespace {
using namespace gufo::hip::attention;

constexpr unsigned tokens = 9, heads = 6, kv_heads = 2, width = 4;
using Head = std::array<float, width>;
struct Element {
  std::int8_t code;
  float scale, zero, column;
};

template<KvFormat format>
void CheckFormat() {
  std::array<Element, 2 * tokens * kv_heads * width> cache;
  std::array<float, cache.size()> reference;
  for (unsigned i = 0; i < cache.size(); ++i) {
    const auto code = static_cast<std::int8_t>(int((13 * i) % 29) - 14);
    auto& e = cache[i];
    e = {code, (1 + i % 3) / 8.F, (int(i % 7) - 3) / 4.F,
         (1 + (i / width) % 5) / 4.F};
    if constexpr (format == KvFormat::kKvarn) {
      e.code = static_cast<std::int8_t>(code + 14);
      reference[i] = e.column * e.zero + e.column * e.scale * e.code;
    } else if constexpr (format == KvFormat::kQ8) {
      reference[i] = e.scale * e.code;
    } else {
      reference[i] = e.code * 0.25F;
    }
  }
  auto read = [&](unsigned offset) {
    const auto e = cache[offset];
    if constexpr (format == KvFormat::kFp16)
      return ReadKv<format>(e.code * .25F);  // exactly representable binary16
    return ReadKv<format>(e.code, e.scale, e.zero, e.column);
  };
  float maximum_error = 0.F;
  constexpr unsigned v_base = tokens * kv_heads * width;
  for (const unsigned window : {0U, 1U, 4U, 17U}) {
    for (const unsigned mask : {0U, 0b101001011U, 0x1ffU}) {
      for (unsigned t = 0; t < tokens; ++t) {
        for (unsigned h = 0; h < heads; ++h) {
          Head query{}, expected{}, sum_value{};
          for (unsigned d = 0; d < width; ++d)
            query[d] = (int((t + h + 3 * d) % 7) - 3) * .25F;
          std::array<float, tokens> scores;
          scores.fill(-INFINITY);
          for (unsigned k = 0; k < tokens; ++k) {
            if (k > t || (window && t - k >= window) || !(mask & (1U << k)))
              continue;
            const auto row = (k * kv_heads + (h * kv_heads) / heads) * width;
            scores[k] = 0.F;
            for (unsigned d = 0; d < width; ++d)
              scores[k] += query[d] * reference[row + d];
            scores[k] /= std::sqrt(float(width));
          }
          const float peak = *std::max_element(scores.begin(), scores.end());
          float normalizer = 0.F;
          for (unsigned j = 0; j < tokens; ++j) {
            if (!std::isfinite(scores[j]))
              continue;
            const float p = std::exp(scores[j] - peak);
            const auto row =
                v_base + (j * kv_heads + h * kv_heads / heads) * width;
            normalizer += p;
            for (unsigned d = 0; d < width; ++d)
              expected[d] += reference[row + d] * p;
          }
          float maximum = -INFINITY, den = 0.F;
          for (unsigned k = WindowBegin(t + 1, window); k <= t; ++k) {
            const auto row =
                (k * kv_heads + KvHead(h, heads / kv_heads)) * width;
            float dot = 0.F;
            for (unsigned d = 0; d < width; ++d)
              dot = std::fma(query[d], read(row + d), dot);
            float correction;
            const float p =
                SoftmaxUpdate(mask & (1U << k) ? .5F * dot : -INFINITY, maximum,
                              den, correction);
            for (unsigned d = 0; d < width; ++d)
              sum_value[d] = std::fma(p, read(v_base + row + d),
                                      correction * sum_value[d]);
          }
          for (unsigned d = 0; d < width; ++d) {
            const float error =
                std::abs((den ? sum_value[d] / den : 0.F) -
                         (normalizer ? expected[d] / normalizer : 0.F));
            if (!(error <= 32.F * std::numeric_limits<float>::epsilon()))
              throw std::runtime_error("masked GQA differs from F32");
            maximum_error = std::max(maximum_error, error);
          }
        }
      }
    }
  }
  std::cout << "KV format " << int(format) << " max abs " << maximum_error
            << '\n';
}
}  // namespace

int main() {
  CheckFormat<KvFormat::kFp16>();
  CheckFormat<KvFormat::kQ8>();
  CheckFormat<KvFormat::kKvarn>();
}
