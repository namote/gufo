// How Drafter::Open stores a BF16 drafter's layer matrices: as they are (the
// exact BF16 kernels) or quantized to Q8_0 at load (the int8 kernels of a
// Q8_0 drafter, about half the bytes per proposal; dspark_layout.hpp
// QuantizeBf16ToQ8_0). A Q8_0 drafter is always used as it is. Drafter
// precision changes only the proposals: verification stays exact. Q8_0 is
// the default (I9: the same acceptance, propose 4.6 vs 6.7 ms, DSpark +4 %).
#pragma once

namespace gufo::models::inkling2 {

enum class DraftPrecision { kAsStored, kQ8_0 };

}  // namespace gufo::models::inkling2
