#pragma once

#include "src/core/text/model_option.hpp"
#include "src/models/inkling2/dense_precision.hpp"

namespace gufo::models::inkling2 {

inline constexpr server::TextModelOption kDensePrecisionOption{
    "--inkling-dense-precision",
    "Inkling 2 Mini attention projections and LM head: stored (the file's "
    "types) or q8_0 (BF16 ones quantized to Q8_0 at load, as UD-Q4_K_XL "
    "stores them) (default: stored)",
    "--inkling-dense-precision must be stored or q8_0",
    [](std::string_view value) {
      return ParseDensePrecision(value).has_value();
    }};

}  // namespace gufo::models::inkling2
