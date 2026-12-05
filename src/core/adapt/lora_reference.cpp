#include "src/core/adapt/lora_reference.hpp"

#include <stdexcept>

namespace gufo::adapt {
namespace {

void CheckExpert(const LoraTarget& t, std::uint32_t expert) {
  if (expert >= std::max(t.experts, 1u))
    throw std::invalid_argument("LoRA reference: expert out of range");
}

}  // namespace

std::vector<float> MergedWeight(const LoraTarget& t, float scale,
                                std::span<const float> w,
                                std::uint32_t expert) {
  CheckExpert(t, expert);
  if (w.size() != std::size_t{t.out} * t.in)
    throw std::invalid_argument("LoRA reference: weight size");
  const float* a = t.a.data() + std::size_t{expert} * t.rank * t.in;
  const float* b = t.b.data() + std::size_t{expert} * t.out * t.rank;
  const double s = double(scale) * double(t.scale);
  std::vector<float> merged(w.size());
  for (std::uint32_t o = 0; o < t.out; ++o)
    for (std::uint32_t i = 0; i < t.in; ++i) {
      double sum = 0;
      for (std::uint32_t r = 0; r < t.rank; ++r)
        sum += double(b[std::size_t{o} * t.rank + r]) *
               double(a[std::size_t{r} * t.in + i]);
      merged[std::size_t{o} * t.in + i] =
          static_cast<float>(double(w[std::size_t{o} * t.in + i]) + s * sum);
    }
  return merged;
}

void LoraDeltaRows(const LoraTarget& t, float scale, std::span<const float> x,
                   std::span<float> y, std::uint32_t rows,
                   std::uint32_t expert) {
  CheckExpert(t, expert);
  if (x.size() < std::size_t{rows} * t.in ||
      y.size() < std::size_t{rows} * t.out)
    throw std::invalid_argument("LoRA reference: row sizes");
  const float* a = t.a.data() + std::size_t{expert} * t.rank * t.in;
  const float* b = t.b.data() + std::size_t{expert} * t.out * t.rank;
  const double s = double(scale) * double(t.scale);
  std::vector<double> mid(t.rank);
  for (std::uint32_t row = 0; row < rows; ++row) {
    const float* xr = x.data() + std::size_t{row} * t.in;
    for (std::uint32_t r = 0; r < t.rank; ++r) {
      double sum = 0;
      for (std::uint32_t i = 0; i < t.in; ++i)
        sum += double(a[std::size_t{r} * t.in + i]) * double(xr[i]);
      mid[r] = sum;
    }
    float* yr = y.data() + std::size_t{row} * t.out;
    for (std::uint32_t o = 0; o < t.out; ++o) {
      double sum = 0;
      for (std::uint32_t r = 0; r < t.rank; ++r)
        sum += double(b[std::size_t{o} * t.rank + r]) * mid[r];
      yr[o] = static_cast<float>(double(yr[o]) + s * sum);
    }
  }
}

std::vector<float> MatVec(std::span<const float> w, std::span<const float> x,
                          std::uint32_t out, std::uint32_t in) {
  if (w.size() < std::size_t{out} * in || x.size() < in)
    throw std::invalid_argument("LoRA reference: matvec sizes");
  std::vector<float> y(out);
  for (std::uint32_t o = 0; o < out; ++o) {
    double sum = 0;
    for (std::uint32_t i = 0; i < in; ++i)
      sum += double(w[std::size_t{o} * in + i]) * double(x[i]);
    y[o] = static_cast<float>(sum);
  }
  return y;
}

std::vector<float> RoutedExpertsReference(
    std::span<const float> w_experts, std::uint32_t out, std::uint32_t in,
    std::span<const std::uint32_t> ids, std::span<const float> weights,
    ExpertGate gate, std::span<const float> x, const LoraTarget* target,
    float scale) {
  if (ids.size() != weights.size() || x.size() < in)
    throw std::invalid_argument("LoRA reference: routing sizes");
  std::vector<double> acc(out, 0.0);
  std::vector<float> xin(in);
  for (std::size_t k = 0; k < ids.size(); ++k) {
    const auto e = ids[k];
    const std::size_t slice = std::size_t{out} * in;
    if (w_experts.size() < (e + 1) * slice)
      throw std::invalid_argument("LoRA reference: expert out of range");
    const auto w = w_experts.subspan(e * slice, slice);
    const float pre = gate == ExpertGate::kWeightBeforeDown ? weights[k] : 1;
    const float post = gate == ExpertGate::kWeightAfterDown ? weights[k] : 1;
    for (std::uint32_t i = 0; i < in; ++i)
      xin[i] = pre * x[i];
    auto y = MatVec(w, xin, out, in);
    if (target)
      LoraDeltaRows(*target, scale, xin, y, 1, e);
    for (std::uint32_t o = 0; o < out; ++o)
      acc[o] += double(post) * double(y[o]);
  }
  return {acc.begin(), acc.end()};
}

}  // namespace gufo::adapt
