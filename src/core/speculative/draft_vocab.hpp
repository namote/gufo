#ifndef GUFO_CORE_SPECULATIVE_DRAFT_VOCAB_HPP_
#define GUFO_CORE_SPECULATIVE_DRAFT_VOCAB_HPP_

// The draft vocabulary of a speculative draft head: the output-head rows a
// draft scores when it scores fewer than all of them. Drafts only propose;
// the target verifies every proposal over its full vocabulary, so greedy
// output does not depend on the choice, and a sampled proposal is drawn
// from (and corrected against) the distribution over the rows it scored.
// Only acceptance and the draft's head read depend on the choice.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <thread>
#include <vector>

namespace gufo::core::speculative {

/// The `keep` rows of an output head (`rows` x `cols`) with the highest
/// head prior, in ascending id order. The prior of
/// row i is -<w_i, m>, m the mean of all rows: rows a training run rarely
/// updated keep the common component they share, so the mean points along
/// them, and the rows least aligned with it are the tokens a model emits.
/// Derived from the head alone, at load; the coverage measured against a
/// prefix of the ids and the largest row norms is in GFX1151-KNOWHOW
/// ("MTP draft vocabulary").
///
/// `decode(first, count, dst)` writes rows [first, first + count) as F32
/// into dst ([count][cols]); it is called from `workers` threads at once on
/// disjoint rows. Throws std::invalid_argument unless 0 < keep < rows.
template<class Decode>
[[nodiscard]] std::vector<std::int32_t> HeadPriorRows(std::uint32_t rows,
                                                      std::uint32_t cols,
                                                      std::uint32_t keep,
                                                      Decode decode,
                                                      unsigned workers) {
  if (cols == 0 || keep == 0 || keep >= rows)
    throw std::invalid_argument("draft vocabulary: 0 < keep < head rows");
  workers = std::max(1U, workers);
  constexpr std::uint32_t kStep = 256;
  // Each worker takes every workers-th step of kStep rows.
  const auto run = [&](auto&& body) {
    std::vector<std::exception_ptr> failures(workers);
    std::vector<std::jthread> threads;
    for (unsigned w = 0; w < workers; ++w)
      threads.emplace_back([&, w] {
        try {
          std::vector<float> buffer(std::size_t{kStep} * cols);
          for (std::uint32_t first = w * kStep; first < rows;
               first += workers * kStep) {
            const auto count = std::min(kStep, rows - first);
            decode(first, count, buffer.data());
            body(w, first, count, buffer.data());
          }
        } catch (...) {
          failures[w] = std::current_exception();
        }
      });
    threads.clear();  // joins
    for (const auto& f : failures)
      if (f)
        std::rethrow_exception(f);
  };
  std::vector<std::vector<double>> sums(workers, std::vector<double>(cols));
  run([&](unsigned w, std::uint32_t, std::uint32_t count, const float* x) {
    auto& sum = sums[w];
    for (std::uint32_t r = 0; r < count; ++r)
      for (std::uint32_t k = 0; k < cols; ++k)
        sum[k] += x[std::size_t{r} * cols + k];
  });
  std::vector<float> mean(cols);
  for (std::uint32_t k = 0; k < cols; ++k) {
    double s = 0;
    for (const auto& sum : sums)
      s += sum[k];
    mean[k] = static_cast<float>(s / rows);
  }
  std::vector<float> prior(rows);
  run([&](unsigned, std::uint32_t first, std::uint32_t count, const float* x) {
    for (std::uint32_t r = 0; r < count; ++r) {
      double dot = 0;
      for (std::uint32_t k = 0; k < cols; ++k)
        dot += double{x[std::size_t{r} * cols + k]} * mean[k];
      prior[first + r] = static_cast<float>(-dot);
    }
  });
  std::vector<std::int32_t> order(rows);
  for (std::uint32_t i = 0; i < rows; ++i)
    order[i] = static_cast<std::int32_t>(i);
  // Highest prior first (ties: lower id).
  std::nth_element(order.begin(), order.begin() + keep - 1, order.end(),
                   [&](std::int32_t a, std::int32_t b) {
                     return prior[a] > prior[b] ||
                            (prior[a] == prior[b] && a < b);
                   });
  order.resize(keep);
  std::sort(order.begin(), order.end());
  return order;
}

}  // namespace gufo::core::speculative

#endif  // GUFO_CORE_SPECULATIVE_DRAFT_VOCAB_HPP_
