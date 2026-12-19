// The released checkpoint named by GUFO_MISTRAL5_MODEL: its params.json
// parses, every indexed tensor is claimed with the shard header's dtype and
// shape, and the directory opens as this package's artifact. Shard headers
// are read alone, so a checkpoint still downloading qualifies.

#include <cstdlib>

#include "src/models/mistral5/artifact.hpp"
#include "src/models/mistral5/native_checkpoint.hpp"
#include "src/models/mistral5/weight_map.hpp"
#include "tests/models/mistral5/fixture.hpp"

namespace m5 = gufo::models::mistral5;

int main() {
  const char* root = std::getenv("GUFO_MISTRAL5_MODEL");
  if (!root || !std::filesystem::is_directory(root)) {
    std::cerr << "SKIP: GUFO_MISTRAL5_MODEL names no checkpoint directory\n";
    return 77;
  }
  try {
    const auto checkpoint = m5::NativeCheckpoint::Open(root);
    const auto config = m5::Config::Parse(checkpoint.params());
    Check(config.blocks.size() == 40, "40 blocks");
    const auto tensors = checkpoint.Tensors();
    Check(tensors.files.size() == 4 && tensors.tensors.size() == 60861,
          "four shards, 60861 tensors");
    const auto problems = m5::CheckWeights(config, tensors);
    for (const auto& problem : problems)
      Check(false, problem);
    std::string error;
    const auto metadata = m5::OpenArtifactMetadata(root, &error);
    Check(metadata && metadata->GetMetadataString("general.architecture") ==
                          m5::kArchitecture,
          "artifact opens: " + error);
    Check(metadata && metadata->GetMetadataUint64(
                          std::string(m5::kArchitecture) + ".context_length") ==
                          config.max_positions,
          "native context reaches the registry");
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
  return failures ? 1 : 0;
}
