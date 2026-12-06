#pragma once

#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

namespace gufo::tests::attention {

// Materialize the visible scores, normalize once, then multiply by V. The
// caller supplies logical rows, independent of the device's cache addressing.
template<class Real, class Key, class Value, class Visible>
void ReferenceRow(std::span<const float> query, unsigned count, Real scale,
                  Key key, Value value, Visible visible,
                  std::span<Real> output) {
  std::fill(output.begin(), output.end(), Real{0});
  std::vector<Real> scores(count, -INFINITY);
  Real maximum = -INFINITY;
  for (unsigned k = 0; k < count; ++k) {
    if (!visible(k))
      continue;
    const auto* vector = key(k);
    Real dot = 0;
    for (unsigned d = 0; d < query.size(); ++d)
      dot += Real(query[d]) * Real(vector[d]);
    scores[k] = dot * scale;
    maximum = std::max(maximum, scores[k]);
  }
  if (maximum == -INFINITY)
    return;
  Real denominator = 0;
  for (unsigned k = 0; k < count; ++k) {
    if (scores[k] == -INFINITY)
      continue;
    const Real p = std::exp(scores[k] - maximum);
    denominator += p;
    const auto* vector = value(k);
    for (unsigned d = 0; d < output.size(); ++d)
      output[d] += p * Real(vector[d]);
  }
  for (auto& element : output)
    element /= denominator;
}
}  // namespace gufo::tests::attention
