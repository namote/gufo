#ifndef GUFO_CLI_INKLING_DENSE_PRECISION_OPTION_HPP_
#define GUFO_CLI_INKLING_DENSE_PRECISION_OPTION_HPP_

#include <optional>
#include <string>
#include <string_view>

#include "src/cli/arg_parser.hpp"
#include "src/models/inkling2/dense_precision.hpp"

namespace gufo::cli {

/// Registers Inkling 2 Mini's `--inkling-dense-precision`; an absent option
/// leaves `*target` empty, which keeps the stored types. Other models reject
/// an explicit value.
inline void RegisterInklingDensePrecisionOption(
    ArgParser& parser, std::optional<models::inkling2::DensePrecision>* target,
    std::string_view group) {
  parser.AddCustomOption(
      "", "--inkling-dense-precision", "MODE",
      "Inkling 2 Mini attention projections and LM head: stored (the "
      "file's types) or q8_0 (BF16 ones quantized to Q8_0 at load, as "
      "UD-Q4_K_XL stores them) (default: stored)",
      group,
      [target](std::string_view, std::string_view value, std::string* error) {
        const auto precision = models::inkling2::ParseDensePrecision(value);
        if (!precision) {
          if (error != nullptr)
            *error = "--inkling-dense-precision must be stored or q8_0";
          return false;
        }
        *target = precision;
        return true;
      });
}

}  // namespace gufo::cli

#endif  // GUFO_CLI_INKLING_DENSE_PRECISION_OPTION_HPP_
