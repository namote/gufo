#include "src/models/mistral5/artifact.hpp"

#include <stdexcept>

#include "src/models/mistral5/config.hpp"
#include "src/models/mistral5/weight_map.hpp"

namespace gufo::models::mistral5 {

bool Recognizes(const json::Value& params) {
  const auto* pattern = params.find("hybrid_layer_pattern");
  const auto* gdp = params.find("gdp");
  return pattern && pattern->is_string() && gdp && gdp->is_object();
}

std::unique_ptr<core::GgufReader> OpenArtifactMetadata(
    const std::filesystem::path& directory, std::string* error) {
  try {
    const auto checkpoint =
        families::mistral::NativeCheckpoint::Open(directory);
    const auto config = Config::Parse(checkpoint.params());
    const auto problems = CheckWeights(config, checkpoint.Tensors());
    if (!problems.empty()) {
      std::string text = std::to_string(problems.size()) +
                         " weight map problems in " + directory.string();
      for (std::size_t i = 0; i < problems.size() && i < 8; ++i)
        text += "; " + problems[i];
      throw std::runtime_error(text);
    }
    return checkpoint.Metadata(kArchitecture);
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::mistral5
