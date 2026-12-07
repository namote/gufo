#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace gufo::core::speculative {

// Rank by descending energy, breaking ties by token ID. The retained rows
// are stored in token order for coupled categorical selection.
inline std::vector<int> SelectDraftVocabulary(int vocabulary, int rows,
                                              std::span<const float> energy) {
  if (vocabulary <= 0 || rows <= 0 || rows > vocabulary ||
      (rows < vocabulary &&
       energy.size() != static_cast<std::size_t>(vocabulary)))
    throw std::invalid_argument("invalid draft vocabulary shortlist");
  std::vector<int> ids(vocabulary);
  std::iota(ids.begin(), ids.end(), 0);
  if (rows == vocabulary)
    return ids;
  if (!std::ranges::all_of(energy, [](float e) { return std::isfinite(e); }))
    throw std::runtime_error("nonfinite draft vocabulary energy");
  std::ranges::nth_element(ids, ids.begin() + rows, [energy](int a, int b) {
    if (energy[a] == energy[b])
      return a < b;
    return energy[a] > energy[b];
  });
  ids.resize(rows);
  std::ranges::sort(ids);
  return ids;
}

}  // namespace gufo::core::speculative
