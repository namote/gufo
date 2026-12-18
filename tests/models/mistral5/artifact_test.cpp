#include "src/models/mistral5/artifact.hpp"

#include <fstream>

#include "tests/models/mistral5/fixture.hpp"
#include "tests/support/temporary_directory.hpp"

namespace m5 = gufo::models::mistral5;
namespace cli = gufo::cli;

namespace {

int other_opened = 0;

// A second package reading Hugging Face directories.
constexpr cli::NativeArtifact kOther{
    "config.json",
    [](const gufo::json::Value& c) {
      return cli::HfTextModelType(c) == "other_text";
    },
    [](const std::filesystem::path&,
       std::string*) -> std::unique_ptr<gufo::core::GgufReader> {
      ++other_opened;
      return gufo::core::GgufReader::FromMetadata(
          {{"general.architecture",
            {gufo::core::GgufValueType::kString, std::string_view("other")}}});
    }};

void Write(const std::filesystem::path& path, const std::string& text) {
  std::ofstream(path, std::ios::binary) << text;
}

void Recognition() {
  const cli::NativeArtifact* const candidates[] = {&m5::kNativeArtifact,
                                                   &kOther};
  std::string error;

  TemporaryDirectory mistral("mistral5-artifact");
  Write(mistral.path() / "params.json", Fixture().dump());
  // Recognised by the params.json shape rule, then opened by the package,
  // which requires the rest of the checkpoint.
  Check(!cli::OpenNativeArtifact(mistral.path(), candidates, &error) &&
            error.find("tekken.json") != std::string::npos,
        "Mistral 5 directory reaches its package: " + error);
  Write(mistral.path() / "tekken.json", "{}");
  Write(mistral.path() / "consolidated.safetensors.index.json",
        R"({"weight_map":{"x":"../x.safetensors"}})");
  Check(!cli::OpenNativeArtifact(mistral.path(), candidates, &error) &&
            error.find("invalid shard name") != std::string::npos,
        "path-like shard names rejected: " + error);

  TemporaryDirectory plain("mistral5-artifact-plain");
  auto params = Fixture();
  params["hybrid_layer_pattern"] = nullptr;
  Write(plain.path() / "params.json", params.dump());
  Check(!cli::OpenNativeArtifact(plain.path(), candidates, &error) &&
            error.find("no model package recognises") != std::string::npos,
        "params.json of another architecture: " + error);

  TemporaryDirectory hf("mistral5-artifact-hf");
  Write(hf.path() / "config.json",
        R"({"text_config":{"model_type":"other_text"}})");
  const auto other = cli::OpenNativeArtifact(hf.path(), candidates, &error);
  Check(other && other_opened == 1 &&
            other->GetMetadataString("general.architecture") == "other",
        "config.json directory reaches the other package");

  TemporaryDirectory both("mistral5-artifact-both");
  const cli::NativeArtifact* const twice[] = {&m5::kNativeArtifact,
                                              &m5::kNativeArtifact};
  Write(both.path() / "params.json", Fixture().dump());
  Check(!cli::OpenNativeArtifact(both.path(), twice, &error) &&
            error.find("more than one") != std::string::npos,
        "ambiguous recognition: " + error);
}

}  // namespace

int main() {
  try {
    Recognition();
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
  return failures ? 1 : 0;
}
