#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace inkling2::text {

/// Appends the [begin, end) byte ranges of the pieces of `text`, in order. The
/// ranges tile `text` exactly.
void SplitPieces(std::string_view text,
                 std::vector<std::pair<std::uint32_t, std::uint32_t>>* out);

}  // namespace inkling2::text
