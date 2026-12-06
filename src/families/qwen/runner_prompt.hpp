#ifndef GUFO_FAMILIES_QWEN_RUNNER_PROMPT_HPP_
#define GUFO_FAMILIES_QWEN_RUNNER_PROMPT_HPP_

#include "src/core/adapt/abliteration_table.hpp"
#include "src/core/text/hip_text_runner.hpp"
#include "src/core/text/model_registry.hpp"
#include "src/families/qwen/control_tokens.hpp"
#include "src/families/qwen/vision/encoder.hpp"
#include "src/families/qwen/vision/image_cache.hpp"
#include "src/families/qwen/vision/memory.hpp"
#include "src/families/qwen/vision/prompt.hpp"

namespace gufo::server {

class QwenChatRunner : public HipTextModelRunner {
public:
  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kTaggedParameters;
  }
  ReasoningTags ReasoningBudgetTags() const override;
  bool SupportsContinueFinalMessage() const override { return true; }
  OutputPhase InitialOutputState(const ChatRequest&) const override;
  std::vector<TextRunnerToken> Tokenize(std::string_view text) const override {
    return tokenizer_.Encode(text);
  }
  std::string Decode(std::span<const TextRunnerToken> tokens) const override {
    return tokenizer_.Decode(tokens);
  }
  bool IsControlToken(TextRunnerToken token) const override {
    return tokenizer_.IsSpecialToken(token);
  }
  std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override;
  std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest&) const override;
  std::optional<std::size_t> CountPromptTokens(
      const ChatRequest&) const override;
  std::optional<std::string> RenderPrompt(const ChatRequest&) const override;

protected:
  QwenChatRunner(const tokenization::QwenTokenizer& tokenizer,
                 std::shared_ptr<models::qwen::vision::Encoder> encoder,
                 std::uint32_t max_context,
                 tokenization::ChatTemplateFamily family)
      : tokenizer_(tokenizer),
        encoder_(std::move(encoder)),
        max_context_(max_context),
        chat_family_(family) {}
  // The model retained by the concrete runner owns this tokenizer.
  const tokenization::QwenTokenizer& tokenizer_;
  const std::shared_ptr<models::qwen::vision::Encoder> encoder_;
  const std::uint32_t max_context_;
  const tokenization::ChatTemplateFamily chat_family_;
  mutable models::qwen::vision::ImageCache image_cache_;
};

struct QwenImageContext : TextPromptContext {
  std::shared_ptr<const models::qwen::vision::Prompt> prompt;
  /// Flash-Next: the request's stacked LoRA adapters (SelectLora); null
  /// without a `lora` member.
  std::shared_ptr<const adapt::SessionLoras> lora;
};

/// A request with runtime abliteration ON (Flash-Next, Qwen3.8-27B): its
/// effective settings.
struct AbliterationPromptContext final : QwenImageContext {
  std::shared_ptr<const adapt::AbliterationSettings> settings;
  /// Flash-Next: the profiles the settings resolved against, snapshotted
  /// when the request was prepared (a later profile update never changes
  /// it); null for Qwen3.8-27B.
  std::shared_ptr<const adapt::AbliterationTable> table;
};

/// A Flash-Next request without an `abliteration` member while a profile
/// with a `trigger` is loaded: it starts OFF (the OFF cache identity) and
/// its detectors may turn one profile ON mid-request (R2 A1).
struct DynamicAbliterationContext final : QwenImageContext {
  /// The profiles (and detectors) snapshotted when the request was
  /// prepared.
  std::shared_ptr<const adapt::AbliterationTable> table;
};

/// The profile table a request's context snapshotted; null without one.
std::shared_ptr<const adapt::AbliterationTable> ContextAbliterationTable(
    const TextPromptContext* context);

/// The profiles a model holds, in load order; Qwen3.8-27B holds at most one.
using AbliterationProfileList = std::vector<const adapt::AbliterationProfile*>;

AbliterationProfileList ListProfiles(const adapt::AbliterationProfile* profile);
AbliterationProfileList ListProfiles(
    std::span<const std::shared_ptr<const adapt::AbliterationProfile>>
        profiles);

std::vector<AbliterationInfo> DescribeAbliteration(
    const AbliterationProfileList& profiles);

tokenization::ChatTemplateOptions QwenChatOptions(
    const ChatRequest& request, std::uint32_t max_context,
    tokenization::ChatTemplateFamily family =
        tokenization::ChatTemplateFamily::kQwen38);

TextPreparedPrompt PrepareQwenPrompt(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, models::qwen::vision::ImageCache& image_cache,
    tokenization::ChatTemplateFamily family =
        tokenization::ChatTemplateFamily::kQwen38);

std::shared_ptr<const models::qwen::vision::Prompt> QwenPrompt(
    const std::shared_ptr<const TextPromptContext>& context);

/// Selects the runtime projection for one request. OFF returns `result`
/// unchanged: no new context, identity or bytes. ON resolves the request's
/// effective settings on the profile defaults and salts the text and every
/// image-prefix cache identity with their identity (profile, direction layer
/// and exact strengths), so ON/OFF or different settings never share cached
/// state.
/// The ON context of `settings` over an OFF prompt context `base` (null for
/// a text-only prompt): the same image prompt, the text and every
/// image-prefix cache identity salted with the settings identity.
std::shared_ptr<const AbliterationPromptContext> AbliterationContext(
    const std::shared_ptr<const TextPromptContext>& base,
    std::shared_ptr<const adapt::AbliterationSettings> settings,
    std::shared_ptr<const adapt::AbliterationTable> table = nullptr);

TextPreparedPrompt SelectAbliteration(
    TextPreparedPrompt result, const ChatRequest& request,
    const AbliterationProfileList& profiles, bool dynamic = false,
    const std::shared_ptr<const adapt::AbliterationTable>& table = nullptr);

/// A Qwen `score_assistant` request: the prompt before the final assistant
/// content, as generation prepares it (abliteration included), and that
/// content tokenized as message text, never as framing (#383). A
/// thinking-turn split appends its reasoning (message text) and reasoning
/// close (framing) to the prompt tokens; the conversation's cache prefix is
/// unchanged, since they follow the generation prompt.
TextScoringPrompt PrepareQwenScoring(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, models::qwen::vision::ImageCache& image_cache,
    const AbliterationProfileList& profiles,
    const std::shared_ptr<const adapt::AbliterationTable>& table = nullptr,
    tokenization::ChatTemplateFamily family =
        tokenization::ChatTemplateFamily::kQwen38);

/// A copy of a Qwen prompt context of its own type; an empty
/// QwenImageContext for none.
std::shared_ptr<QwenImageContext> CopyQwenContext(
    const std::shared_ptr<const TextPromptContext>& context);

/// Flash-Next and Qwen3.8-27B: the request's `lora` adapters
/// (adapt::LoraRegistry::Select).
/// Without `lora` the result is unchanged: no context, identity or bytes.
/// With it the context carries the selection, and the text and every
/// image-prefix cache identity are salted with the selection's identity
/// (domain gufo-session-adapt-v1: adapters, order and scales), after any
/// abliteration salt, so no cached state is shared across adapter choices.
TextPreparedPrompt SelectLora(
    TextPreparedPrompt result, const ChatRequest& request,
    const std::shared_ptr<const adapt::LoraRegistry>& registry);

/// The LoRA selection a request's prompt context carries; null for none.
std::shared_ptr<const adapt::SessionLoras> LoraSelected(
    const std::shared_ptr<const TextPromptContext>& context);

/// The settings a request's prompt context selects; null for OFF.
std::shared_ptr<const adapt::AbliterationSettings> AbliterationSelected(
    const std::shared_ptr<const TextPromptContext>& context);

void PrepareVision(
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder);

}  // namespace gufo::server

#endif  // GUFO_FAMILIES_QWEN_RUNNER_PROMPT_HPP_
