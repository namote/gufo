#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "src/kernels/rocm/attention/dense_rows.hpp"
#include "tests/models/qwen/hip/support/device_buffer.hpp"

int main() {
  using namespace gufo::hip::attention;
  using gufo::test::DeviceBuffer;
  constexpr unsigned n = 19, width = 32, heads = 6, kv = 3;
  std::vector<float> query(n * heads * width), ks(n * kv), vs(ks.size());
  std::vector<std::int8_t> key(n * kv * width), val(key.size());
  for (unsigned i = 0; i < query.size(); ++i)
    query[i] = (int((i * 13) % 17) - 8) / 9.F;
  for (unsigned i = 0; i < key.size(); ++i) {
    key[i] = int((i * 11) % 211) - 105;
    val[i] = int((i * 19) % 239) - 119;
  }
  for (unsigned i = 0; i < ks.size(); ++i) {
    ks[i] = (1 + i % 7) / 256.F;
    vs[i] = (1 + i % 3) / 128.F;
  }
  std::vector<float> expected(query.size());
  for (unsigned t = 0; t < n; ++t)
    for (unsigned h = 0; h < heads; ++h) {
      float logits[n]{};
      const unsigned offset = (t * heads + h) * width;
      for (unsigned j = 0; j < n; ++j) {
        const unsigned row = j * kv + h * kv / heads;
        for (unsigned d = 0; d < width; ++d)
          logits[j] += query[offset + d] * (key[row * width + d] * ks[row]);
        logits[j] /= std::sqrt(float(width));
      }
      const auto peak = *std::max_element(logits, logits + n);
      float sum = 0;
      for (auto& x : logits) {
        x = std::exp(x - peak);
        sum += x;
      }
      for (unsigned j = 0; j < n; ++j) {
        const unsigned row = j * kv + h * kv / heads;
        for (unsigned d = 0; d < width; ++d)
          expected[offset + d] +=
              (logits[j] / sum) * (val[row * width + d] * vs[row]);
      }
    }
  DeviceBuffer<float> q(query), k_scale(ks), v_scale(vs), out(query.size());
  DeviceBuffer<std::int8_t> k(key), v(val);
  DenseRows<float, KvFormat::kQ8> map{q.data(),
                                      k.data(),
                                      v.data(),
                                      out.data(),
                                      n,
                                      width,
                                      heads / kv,
                                      heads * width,
                                      kv * width,
                                      kv * width,
                                      1,
                                      width,
                                      heads * width,
                                      1.F / std::sqrt(float(width)),
                                      {k_scale.data(), v_scale.data(), kv}};
  for (bool matrix : {false, true}) {
    HIP_CHECK(hipMemset(out.data(), 0xff, expected.size() * sizeof(float)));
    if (matrix)
      LaunchWmmaRows<width>(map, n, heads, nullptr);
    else
      LaunchPerQuery<width>(map, n, heads, 1, nullptr);
    const auto got = out.CopyToHost();
    const float bound =
        matrix ? .003F : 32.F * std::numeric_limits<float>::epsilon();
    for (unsigned i = 0; i < expected.size(); ++i)
      if (!(std::abs(expected[i] - got[i]) <= bound))
        throw std::runtime_error("Q8 attention differs from F32");
  }
}
