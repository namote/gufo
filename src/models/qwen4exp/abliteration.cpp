#include "src/models/qwen4exp/abliteration.hpp"

#include <string>
#include <utility>

namespace gufo::models::qwen4exp {

AbliterationProfile AbliterationProfile::Load(const std::filesystem::path& path,
                                              std::uint32_t hidden,
                                              std::uint32_t layers,
                                              std::string_view model_identity) {
  AbliterationProfile result;
  static_cast<adapt::AbliterationProfile&>(result) =
      adapt::AbliterationProfile::Load(path, hidden, layers, model_identity,
                                       adapt::kAbliterationWriterBeforeHc);
  return result;
}

AbliterationProfile AbliterationProfile::Parse(
    std::string_view bytes, std::string name, std::uint32_t hidden,
    std::uint32_t layers, std::string_view model_identity) {
  AbliterationProfile result;
  static_cast<adapt::AbliterationProfile&>(result) =
      adapt::AbliterationProfile::Parse(bytes, std::move(name), hidden, layers,
                                        model_identity,
                                        adapt::kAbliterationWriterBeforeHc);
  return result;
}

}  // namespace gufo::models::qwen4exp
