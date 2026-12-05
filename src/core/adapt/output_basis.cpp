#include "src/core/adapt/output_basis.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "src/core/quant/exl3/format.hpp"

namespace gufo::adapt {

bool FoldExl3OutputBasis(std::span<float> b, std::uint32_t rank,
                         std::uint32_t out, std::uint32_t experts,
                         std::span<const std::uint16_t> svh,
                         std::string* error) {
  const auto fail = [error](const char* message) {
    if (error != nullptr)
      *error = message;
    return false;
  };
  const std::size_t pairs = std::max<std::uint32_t>(experts, 1);
  if (out == 0 || out % quant::exl3::kHadamardSize != 0)
    return fail("an EXL3 output fold needs a multiple of 128 output rows");
  if (rank == 0 || b.size() != pairs * out * rank || svh.size() != pairs * out)
    return fail("EXL3 output fold: B or svh has the wrong size");
  std::vector<double> column(out);
  for (std::size_t e = 0; e < pairs; ++e) {
    const auto scales = svh.subspan(e * out, out);
    float* const be = b.data() + e * out * rank;
    for (std::uint32_t r = 0; r < rank; ++r) {
      for (std::uint32_t o = 0; o < out; ++o) {
        const double s = quant::exl3::HalfToDouble(scales[o]);
        if (!(std::isfinite(s) && s != 0.0))
          return fail("EXL3 output fold: a zero or non-finite svh");
        column[o] = double{be[std::size_t{o} * rank + r]} / s;
      }
      quant::exl3::HadamardBlocks(std::span<double>(column));
      for (std::uint32_t o = 0; o < out; ++o) {
        if (!(std::fabs(column[o]) <= 65504.0))
          return fail("EXL3 output fold: a folded B value exceeds F16");
        be[std::size_t{o} * rank + r] = static_cast<float>(column[o]);
      }
    }
  }
  return true;
}

}  // namespace gufo::adapt
