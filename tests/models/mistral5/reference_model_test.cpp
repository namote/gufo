// The F32 reference on the released checkpoint named by GUFO_MISTRAL5_MODEL:
// a few tokens give finite logits and hidden states, the first token's
// logits repeat exactly after a reset, and one MTP step is finite. Skips (77)
// without the checkpoint or while its shards are still incomplete.

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <vector>

#include "src/models/mistral5/reference.hpp"
#include "tests/models/mistral5/fixture.hpp"

namespace m5 = gufo::models::mistral5;

namespace {

bool Finite(std::span<const float> values) {
  for (const float v : values)
    if (!std::isfinite(v))
      return false;
  return true;
}

}  // namespace

int main() {
  const char* root = std::getenv("GUFO_MISTRAL5_MODEL");
  if (!root || !std::filesystem::is_directory(root)) {
    std::cerr << "SKIP: GUFO_MISTRAL5_MODEL names no checkpoint directory\n";
    return 77;
  }
  try {
    std::string why;
    if (!m5::CheckpointComplete(root, &why)) {
      std::cerr << "SKIP: checkpoint incomplete: " << why << "\n";
      return 77;
    }
    const auto weights = m5::CheckpointWeights::Open(root);
    const auto& config = weights->config;
    m5::Reference reference(*weights, {});
    // <s> [INST] and two ordinary ids.
    const std::vector<std::int32_t> tokens = {1, 3, 1784, 1395};
    std::vector<float> logits(config.vocab), first;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const auto start = std::chrono::steady_clock::now();
      reference.Step(tokens[i], logits);
      const std::chrono::duration<double> took =
          std::chrono::steady_clock::now() - start;
      std::cerr << "token " << i << ": " << took.count() << " s\n";
      Check(Finite(logits), "logits finite at " + std::to_string(i));
      Check(Finite(reference.Hidden()),
            "hidden finite at " + std::to_string(i));
      if (i == 0)
        first = logits;
    }
    Check(reference.Position() == tokens.size(), "position counts tokens");

    std::vector<float> mtp_logits(config.vocab), h_out(config.hidden);
    const std::vector<float> h(reference.Hidden().begin(),
                               reference.Hidden().end());
    reference.MtpStep(tokens.back(), h, mtp_logits, h_out);
    Check(Finite(mtp_logits) && Finite(h_out), "MTP step finite");
    Check(reference.MtpPosition() == 1, "MTP cache holds one entry");

    reference.Reset();
    reference.Step(tokens[0], logits);
    Check(logits == first, "first-token logits repeat exactly after Reset");
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
  return failures ? 1 : 0;
}
