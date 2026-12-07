#include "src/models/embedding_gemma2/embedding_entry.hpp"

#include <algorithm>
#include <optional>

#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/core/media/embedding.hpp"
#include "src/models/embedding_gemma2/audio_decoder.hpp"
#include "src/models/embedding_gemma2/audio_processor.hpp"
#include "src/models/embedding_gemma2/hip/encoder_runtime.hpp"
#include "src/models/embedding_gemma2/image_processor.hpp"
#include "src/models/embedding_gemma2/loader.hpp"
#include "src/models/embedding_gemma2/tokenizer.hpp"

namespace gufo::models::embedding_gemma2 {
namespace {
using namespace server;
#if defined(ENGINE_ENABLE_HIP)
struct EmbeddingModel {
  std::optional<Tokenizer> tokenizer;
  std::unique_ptr<hip::EncoderRuntime> encoder;
  std::string image_processor_error;
  std::string audio_processor_error;
  // Tokenizes before joining the encoder's queue, so a large request does not
  // block other requests that are ready to run.
  EmbeddingStatus RunNative(const std::vector<EmbeddingInput>& inputs,
                            const EmbeddingRequestOptions& request,
                            const std::function<bool()>& is_cancelled,
                            EmbeddingBatch* batch, std::string* error) {
    std::vector<EncoderSequence> sequences;
    sequences.reserve(inputs.size());
    core::ImageReadBudget budget;
    const std::size_t byte_limit =
        hip::kMaxSequenceTokens * tokenizer->max_token_bytes();
    std::size_t image_count = 0;
    std::size_t audio_count = 0;
    for (std::size_t index = 0; index < inputs.size(); ++index) {
      if (is_cancelled && is_cancelled())
        return EmbeddingStatus::kCancelled;
      EncoderSequence sequence;
      sequence.is_cancelled = is_cancelled;
      std::string text;
      // Use the tokenizer once for the complete input, preserving BPE merges
      // across adjacent text parts and the reference BOS/EOS framing.
      for (const auto& part : inputs[index].content) {
        if (is_cancelled && is_cancelled())
          return EmbeddingStatus::kCancelled;
        if (part.type == EmbeddingPart::Type::kText) {
          text += part.value;
        } else if (part.type == EmbeddingPart::Type::kAudio) {
          if (!encoder->config().supported_audio ||
              !audio_processor_error.empty()) {
            if (error)
              *error = audio_processor_error.empty()
                           ? "unsupported embedding audio configuration"
                           : audio_processor_error;
            return EmbeddingStatus::kInvalidAudioInput;
          }
          if (++audio_count > kEmbeddingAudioLimit) {
            if (error)
              *error = "embedding requests accept at most 32 audio clips";
            return EmbeddingStatus::kInvalidAudioInput;
          }
          try {
            const auto bytes = core::ReadAudioUrl(part.value, budget);
            const auto waveform = DecodeAudio(bytes, is_cancelled);
            auto features = ProcessAudio(waveform, 0, is_cancelled);
            if (!features.soft_tokens()) {
              if (error)
                *error = "embedding audio needs at least 161 samples at 16 kHz";
              return EmbeddingStatus::kInvalidAudioInput;
            }
            text += kBeginAudioToken;
            for (std::size_t j = 0; j < features.soft_tokens(); ++j)
              text += kAudioToken;
            text += kEndAudioToken;
            sequence.audio.push_back({0, std::move(features)});
          } catch (const std::exception& failure) {
            if (is_cancelled && is_cancelled())
              return EmbeddingStatus::kCancelled;
            if (error)
              *error = failure.what();
            return EmbeddingStatus::kInvalidAudioInput;
          }
        } else {
          if (!encoder->config().supported_vision) {
            if (error)
              *error = "unsupported embedding vision configuration";
            return EmbeddingStatus::kInvalidInput;
          }
          if (!image_processor_error.empty()) {
            if (error)
              *error = image_processor_error;
            return EmbeddingStatus::kInvalidInput;
          }
          if (++image_count > kEmbeddingImageLimit) {
            if (error)
              *error = "embedding requests accept at most 32 images";
            return EmbeddingStatus::kInvalidInput;
          }
          try {
            const auto bytes = core::ReadImageUrl(part.value, budget);
            auto patches = ProcessImage(core::DecodeImage(bytes));
            text += kBeginImageToken;
            for (std::size_t j = 0; j < patches.soft_tokens(); ++j)
              text += kImageToken;
            text += kEndImageToken;
            sequence.images.push_back({0, std::move(patches)});
          } catch (const std::exception& failure) {
            if (error)
              *error = failure.what();
            return EmbeddingStatus::kInvalidInput;
          }
        }
        if (!request.truncate && text.size() > byte_limit) {
          batch->failed_index = index;
          return EmbeddingStatus::kInputTooLong;
        }
      }
      // A text-only input reads just the bytes its kept tokens can span. An
      // input with images keeps every placeholder: one ending past the bytes
      // the kept tokens can span cannot fit, and text after the last image
      // is bounded like a text-only input.
      if (request.truncate &&
          (!sequence.images.empty() || !sequence.audio.empty()) &&
          text.size() / 2 > byte_limit) {
        const auto image_end = text.rfind(kEndImageToken);
        const auto audio_end = text.rfind(kEndAudioToken);
        const std::size_t end = image_end == std::string::npos ? audio_end
                                : audio_end == std::string::npos
                                    ? image_end
                                    : std::max(image_end, audio_end);
        if (end == std::string::npos ||
            end + std::string_view(kEndImageToken).size() > byte_limit) {
          batch->failed_index = index;
          return EmbeddingStatus::kInputTooLong;
        }
        text.resize(2 * byte_limit);
      }
      sequence.tokens =
          request.truncate && sequence.images.empty() && sequence.audio.empty()
              ? tokenizer->EncodeTruncated(text, hip::kMaxSequenceTokens)
              : tokenizer->Encode(text);
      if (!sequence.images.empty()) {
        std::size_t expected = 0;
        for (const auto& image : sequence.images)
          expected += image.patches.soft_tokens();
        // Validate after joining and tokenizing: a literal placeholder may
        // straddle adjacent text parts. It must never capture another image's
        // features or leave an unfilled image token in the text backbone.
        if (static_cast<std::size_t>(std::ranges::count(
                sequence.tokens, kImageTokenId)) != expected) {
          if (error)
            *error =
                "text must not contain image placeholders when images are "
                "supplied";
          return EmbeddingStatus::kInvalidInput;
        }
      }
      if (!sequence.audio.empty()) {
        std::size_t expected = 0;
        for (const auto& clip : sequence.audio)
          expected += clip.features.soft_tokens();
        if (static_cast<std::size_t>(std::ranges::count(
                sequence.tokens, kAudioTokenId)) != expected) {
          if (error)
            *error =
                "text must not contain audio placeholders when audio is "
                "supplied";
          return EmbeddingStatus::kInvalidAudioInput;
        }
      }
      if (request.truncate &&
          sequence.tokens.size() > hip::kMaxSequenceTokens) {
        const auto last = std::ranges::find(
            sequence.tokens.rbegin(), sequence.tokens.rend(), kAudioTokenId);
        if (!sequence.audio.empty() && last != sequence.tokens.rend() &&
            static_cast<std::size_t>(sequence.tokens.rend() - last) + 1 >
                hip::kMaxSequenceTokens - 1) {
          batch->failed_index = index;
          return EmbeddingStatus::kInputTooLong;
        }
        (void)TruncateKeepingImages(
            &sequence.tokens, hip::kMaxSequenceTokens,
            sequence.images.empty() ? kAudioTokenId : kImageTokenId);
      }
      if (sequence.tokens.size() > hip::kMaxSequenceTokens) {
        batch->failed_index = index;
        return EmbeddingStatus::kInputTooLong;
      }
      std::size_t cursor = 0;
      for (auto& image : sequence.images) {
        while (cursor < sequence.tokens.size() &&
               sequence.tokens[cursor] != kImageTokenId)
          ++cursor;
        image.offset = cursor;
        cursor += image.patches.soft_tokens();
      }
      cursor = 0;
      for (auto& clip : sequence.audio) {
        while (cursor < sequence.tokens.size() &&
               sequence.tokens[cursor] != kAudioTokenId)
          ++cursor;
        clip.offset = cursor;
        cursor += clip.features.soft_tokens();
      }
      batch->token_counts.push_back(sequence.tokens.size());
      sequences.push_back(std::move(sequence));
    }
    if (!encoder->EmbedMultimodal(sequences, &batch->embeddings, error,
                                  is_cancelled)) {
      if (encoder->device_lost()) {
        return EmbeddingStatus::kDeviceLost;
      }
      if (is_cancelled && is_cancelled()) {
        return EmbeddingStatus::kCancelled;
      }
      return EmbeddingStatus::kFailed;
    }
    return EmbeddingStatus::kOk;
  }
};
#endif
EmbeddingModelFactory::Runner Open(const std::filesystem::path& path,
                                   std::string* error) {
#if defined(ENGINE_ENABLE_HIP)
  if (!LooksLikeEmbeddingGemma2(path.string())) {
    *error = "embedding service requires an EmbeddingGemma 2 model directory";
    return {};
  }
  std::string why;
  auto model = std::make_shared<EmbeddingModel>();
  std::optional<Tokenizer> loaded = Tokenizer::Load(path.string(), &why);
  if (!loaded.has_value()) {
    *error = "embedding tokenizer failed to load: " + why;
    return {};
  }
  model->tokenizer.emplace(std::move(*loaded));
  (void)ValidateImageProcessor(path.string(), &model->image_processor_error);
  (void)ValidateAudioProcessor(path.string(), &model->audio_processor_error);
  model->encoder = hip::EncoderRuntime::Create(path.string(), &why);
  if (!model->encoder) {
    *error = "embedding encoder failed to load: " + why;
    return {};
  }
  return [model = std::move(model)](const auto& inputs, const auto& request,
                                    const auto& cancelled,
                                    EmbeddingBatch* batch, std::string* why) {
    return model->RunNative(inputs, request, cancelled, batch, why);
  };
#else
  (void)path;
  *error = "embedding service requires the HIP backend";
  return {};
#endif
}
}  // namespace
const server::EmbeddingModelFactory embedding_entry{
    "embeddinggemma-2", hip::kMaxSequenceTokens, LooksLikeEmbeddingGemma2,
    Open};
}  // namespace gufo::models::embedding_gemma2
