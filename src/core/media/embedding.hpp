#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::server {
/// Embeddings for one request, in input order. Each vector is the model's
/// full-width, L2-normalized output. The caller applies any Matryoshka
/// truncation.
struct EmbeddingBatch {
  std::vector<std::vector<float>> embeddings;
  /// Tokens per input including the beginning and end markers, after any
  /// truncation.
  std::vector<std::size_t> token_counts;
  /// Index of the offending input, set only with
  /// `EmbeddingStatus::kInputTooLong`.
  std::size_t failed_index{0};
};

struct EmbeddingPart {
  enum class Type { kText, kImage, kAudio };
  Type type{Type::kText};
  std::string value;
};
struct EmbeddingInput {
  std::vector<EmbeddingPart> content;
};

enum class EmbeddingStatus {
  kOk,
  kCancelled,
  kInputTooLong,
  kInvalidInput,
  kInvalidAudioInput,
  kFailed,
  /// The device failed a probe after an error. The service stays lost.
  kDeviceLost,
};

/// Per-request choices that change how inputs are encoded.
struct EmbeddingRequestOptions {
  /// Cut an input longer than `the loaded model context` to its
  /// first tokens, keeping the end marker, instead of refusing it. An input
  /// whose images would not fit whole is still refused.
  bool truncate{false};
};

struct EmbeddingModelFactory {
  std::string_view model_id;
  std::size_t context;
  bool (*accepts)(const std::string&);
  using Runner = std::function<EmbeddingStatus(
      const std::vector<EmbeddingInput>&, const EmbeddingRequestOptions&,
      const std::function<bool()>&, EmbeddingBatch*, std::string*)>;
  Runner (*open)(const std::filesystem::path&, std::string*);
};
std::span<const EmbeddingModelFactory> EmbeddingEntries();

inline constexpr std::size_t kEmbeddingImageLimit = 32;
inline constexpr std::size_t kEmbeddingAudioLimit = 32;
/// Cuts `tokens` (an encoding that ends in one `<eos>`) to `max_tokens` by
/// dropping content tokens before the `<eos>`. Returns false, leaving `tokens`
/// unchanged, when the cut would drop an `image_token` or the end-of-image
/// marker right after the last one.
[[nodiscard]] bool TruncateKeepingImages(std::vector<std::uint32_t>* tokens,
                                         std::size_t max_tokens,
                                         std::uint32_t image_token);

}  // namespace gufo::server
