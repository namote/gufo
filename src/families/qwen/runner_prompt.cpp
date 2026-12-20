#include "src/families/qwen/runner_prompt.hpp"

#include "src/cache/persistence_identity.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/logging.hpp"
#include "src/families/qwen/score_assistant.hpp"

namespace gufo::server {

namespace {

// llama.cpp's Qwen3-Coder format forces "\n</think>" and also ends
// reasoning at a tool call.
inline constexpr std::string_view kLineBreak = "\n";
inline constexpr auto kQwenForcedThinkEnd =
    tokenization::ConcatControlText<kLineBreak, tokenization::kThinkEnd>();
std::span<const tokenization::ChatTool> PromptTools(
    const ChatRequest& request) {
  return request.tool_choice == ChatRequest::ToolChoice::kNone
             ? std::span<const tokenization::ChatTool>{}
             : std::span<const tokenization::ChatTool>{request.tools};
}

}  // namespace

QwenChatRunner::QwenChatRunner(
    const tokenization::QwenTokenizer& tokenizer,
    std::shared_ptr<models::qwen::vision::Encoder> encoder,
    std::uint32_t max_context, tokenization::ChatTemplateFamily family)
    : tokenizer_(tokenizer),
      encoder_(std::move(encoder)),
      max_context_(max_context),
      chat_family_(family) {
  tool_format_ = tokenization::ToolFormat::kTaggedParameters;
  continue_final_message_ = true;
  reasoning_tags_ = {
      tokenization::kThinkStart,
      std::string_view(kQwenForcedThinkEnd.data(), kQwenForcedThinkEnd.size()),
      {tokenization::kThinkEnd, tokenization::kToolCallStart}};
}

std::shared_ptr<const adapt::AbliterationTable> ContextAbliterationTable(
    const TextPromptContext* context) {
  if (const auto* on = dynamic_cast<const AbliterationPromptContext*>(context))
    return on->table;
  if (const auto* dynamic =
          dynamic_cast<const DynamicAbliterationContext*>(context))
    return dynamic->table;
  return nullptr;
}

AbliterationProfileList ListProfiles(
    const adapt::AbliterationProfile* profile) {
  return profile ? AbliterationProfileList{profile} : AbliterationProfileList{};
}

AbliterationProfileList ListProfiles(
    std::span<const std::shared_ptr<const adapt::AbliterationProfile>>
        profiles) {
  AbliterationProfileList list;
  for (const auto& profile : profiles)
    list.push_back(profile.get());
  return list;
}

std::vector<AbliterationInfo> DescribeAbliteration(
    const AbliterationProfileList& profiles) {
  using adapt::AbliterationDirectionKind;
  std::vector<AbliterationInfo> result;
  for (const auto* profile : profiles) {
    std::vector<std::string> kinds;
    for (const auto kind : {AbliterationDirectionKind::kMeanDiff,
                            AbliterationDirectionKind::kProjected})
      if (profile->has_kind(kind))
        kinds.emplace_back(adapt::AbliterationDirectionKindName(kind));
    result.push_back(AbliterationInfo{
        .name = profile->name,
        .schema =
            std::string(profile->schema == 2 ? adapt::kAbliterationSchemaV2
                                             : adapt::kAbliterationSchemaV1),
        .identity = profile->identity,
        .layers = profile->layers,
        .direction_layer = profile->direction_layer,
        .attention = profile->attention,
        .mlp = profile->mlp,
        .residual = profile->residual,
        .direction_kinds = std::move(kinds),
        .rank = profile->rank,
        .direction_kind = std::string(
            adapt::AbliterationDirectionKindName(profile->direction_kind)),
        .direction_count = profile->direction_count,
        .preserve_norm = profile->preserve_norm,
        .additive = profile->additive,
        .subspace_method = profile->subspace_method,
        .trigger_with = profile->trigger ? profile->trigger->with
                                         : std::vector<std::string>{},
        .trigger_layer = profile->trigger
                             ? std::optional(profile->trigger->layer)
                             : std::nullopt,
        .trigger_threshold = profile->trigger
                                 ? std::optional(profile->trigger->threshold)
                                 : std::nullopt,
        .trigger_decode_threshold = profile->trigger
                                        ? profile->trigger->decode_threshold
                                        : std::nullopt,
    });
  }
  return result;
}

tokenization::ChatTemplateOptions QwenChatOptions(
    const ChatRequest& request, std::uint32_t max_context,
    tokenization::ChatTemplateFamily family) {
  auto options = tokenization::ResolveQwenChatOptions(
      request.reasoning, request.add_vision_id, family);
  options.continue_final_message = request.continue_final_message;
  options.continue_final_reasoning = request.continue_final_reasoning;
  options.add_generation_prompt = !request.continue_final_message;
  // gufo #285: the rendered prompt may be as long as the context can hold.
  options.max_output_bytes =
      tokenization::RenderedPromptBoundBytes(max_context);
  return options;
}

std::shared_ptr<const sampling::ConstraintVocabulary>
QwenChatRunner::BuildConstraintVocabulary() const {
  return std::make_shared<const sampling::ConstraintVocabulary>(
      VocabularySize(), [this](std::uint32_t id) {
        return sampling::ConstraintVocabulary::Piece{
            tokenizer_.DecodeTokenCopy(id), tokenizer_.IsStopToken(id)};
      });
}

std::string_view QwenChatRunner::NativeReasoningEffort(
    const ReasoningOptions& reasoning) const {
  const auto options =
      tokenization::ResolveQwenChatOptions(reasoning, false, chat_family_);
  using Level = tokenization::QwenReasoningEffort;
  switch (options.reasoning_effort) {
    case Level::kLow:
      return "low";
    case Level::kMedium:
      return "medium";
    case Level::kHigh:
      return "high";
    case Level::kXHigh:
      return "xhigh";
  }
  return {};
}

OutputPhase QwenChatRunner::InitialOutputState(
    const ChatRequest& request) const {
  const bool reasoning =
      request.continue_final_message
          ? request.continue_final_reasoning
          : QwenChatOptions(request, max_context_, chat_family_)
                .enable_thinking;
  return reasoning ? OutputPhase::kReasoning : OutputPhase::kContent;
}

std::optional<std::vector<TextRunnerToken>> QwenChatRunner::RenderAndTokenize(
    const ChatRequest& request) const {
  return tokenization::QwenChatTemplate::RenderAndTokenize(
      tokenizer_, request.messages, PromptTools(request),
      QwenChatOptions(request, max_context_, chat_family_));
}

std::optional<std::string> QwenChatRunner::RenderPrompt(
    const ChatRequest& request) const {
  std::string error;
  auto rendered = tokenization::QwenChatTemplate::Render(
      request.messages, PromptTools(request),
      QwenChatOptions(request, max_context_, chat_family_), &error);
  if (!rendered)
    throw std::invalid_argument(error);
  return rendered;
}

std::optional<std::size_t> QwenChatRunner::CountPromptTokens(
    const ChatRequest& request) const {
  if (std::ranges::none_of(request.messages,
                           [](const auto& m) { return !m.images.empty(); })) {
    const auto tokens = RenderAndTokenize(request);
    if (!tokens)
      return std::nullopt;
    return tokens->size();
  }
  // Reuse generation's CPU image preparation, including resize, token
  // expansion and projector validation. Counting does not encode images on
  // the GPU or admit the prompt to an execution context. Keep only the shared
  // layout's signed position limit so oversized prompts can still be sized.
  return models::qwen::vision::Prepare(
             tokenizer_, request.messages, PromptTools(request),
             QwenChatOptions(request, max_context_, chat_family_),
             encoder_ ? encoder_->identity() : std::string_view{},
             std::numeric_limits<std::int32_t>::max(),
             request.cache_prompt ? &image_cache_ : nullptr, false)
      .tokens.size();
}

TextPreparedPrompt PrepareQwenPrompt(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, models::qwen::vision::ImageCache& image_cache,
    tokenization::ChatTemplateFamily family,
    const std::function<bool()>& is_cancelled) {
  if (request.raw_prompt)
    return {.tokens = tokenizer.Encode(*request.raw_prompt)};
  const bool has_images = std::ranges::any_of(
      request.messages, [](const auto& m) { return !m.images.empty(); });
  const auto options = QwenChatOptions(request, max_context, family);
  auto prompt = std::make_shared<models::qwen::vision::Prompt>(
      models::qwen::vision::Prepare(
          tokenizer, request.messages, PromptTools(request), options,
          encoder && has_images ? encoder->identity() : std::string_view{},
          max_context, request.cache_prompt ? &image_cache : nullptr,
          // A persisting request that reuses nothing still writes its
          // system-prompt checkpoint (TextRunnerPool::Acquire).
          request.cache_prompt || request.cache_persist, is_cancelled));
  const auto method = models::qwen::vision::SystemPrefixMethodName(
      prompt->system_prefix_method);
  Logger::LogFormatted(LogLevel::kDebug, "cache",
                       "event=system_prefix method=%.*s tokens=%zu",
                       static_cast<int>(method.size()), method.data(),
                       prompt->system_prefix_tokens);
  if (has_images && Logger::Enabled(LogLevel::kDebug)) {
    const auto stats = image_cache.GetStats();
    Logger::LogFormatted(LogLevel::kDebug, "vision",
                         "event=image_cache enabled=%d entries=%zu "
                         "pixel_bytes=%zu encoded_bytes=%zu "
                         "hits=%zu misses=%zu evictions=%zu",
                         static_cast<int>(request.cache_prompt), stats.entries,
                         stats.pixel_bytes, stats.encoded_bytes, stats.hits,
                         stats.misses, stats.evictions);
  }
  const auto cache_prefix = prompt->stable_prefix_tokens;
  const auto system_prefix = prompt->system_prefix_tokens;
  std::shared_ptr<const std::vector<sampling::TokenId>> generated_prefix;
  if (request.continue_final_message)
    generated_prefix = std::make_shared<const std::vector<sampling::TokenId>>(
        tokenization::EncodeAssistantContinuation(
            tokenizer, request.messages.back(), options));
  if (prompt->images.empty())
    return {std::move(prompt->tokens),
            {},
            cache_prefix,
            system_prefix,
            std::move(generated_prefix)};
  if (!encoder)
    throw std::invalid_argument(
        "image input requires embedded EXL3 vision weights or a matching "
        "--mmproj");
  auto context = std::make_shared<QwenImageContext>();
  context->cache_identity = prompt->cache_identity;
  for (const auto& image : prompt->images) {
    const auto identity = prompt->IdentityForPrefix(image.grid.offset);
    context->cache_prefixes.push_back(
        {image.grid.offset, {identity.begin(), identity.end()}});
  }
  context->prompt = prompt;
  return {prompt->tokens, std::move(context), cache_prefix, system_prefix,
          std::move(generated_prefix)};
}

std::shared_ptr<const models::qwen::vision::Prompt> QwenPrompt(
    const std::shared_ptr<const TextPromptContext>& context) {
  if (!context)
    return {};
  const auto* image = dynamic_cast<const QwenImageContext*>(context.get());
  if (!image)
    throw std::invalid_argument("invalid Qwen prompt context");
  return image->prompt;
}

std::shared_ptr<const AbliterationPromptContext> AbliterationContext(
    const std::shared_ptr<const TextPromptContext>& base,
    std::shared_ptr<const adapt::AbliterationSettings> settings,
    std::shared_ptr<const adapt::AbliterationTable> table) {
  auto context = std::make_shared<AbliterationPromptContext>();
  context->settings = std::move(settings);
  context->table = std::move(table);
  if (base) {
    context->prompt = QwenPrompt(base);
    context->cache_identity = base->cache_identity;
    context->cache_prefixes = base->cache_prefixes;
  }
  context->cache_identity = adapt::AbliterationInputIdentity(
      context->cache_identity, *context->settings);
  for (auto& prefix : context->cache_prefixes)
    prefix.identity =
        adapt::AbliterationInputIdentity(prefix.identity, *context->settings);
  return context;
}

TextPreparedPrompt SelectAbliteration(
    TextPreparedPrompt result, const ChatRequest& request,
    const AbliterationProfileList& profiles, bool dynamic,
    const std::shared_ptr<const adapt::AbliterationTable>& table) {
  if (!request.abliteration) {
    // An explicit OFF, and scoring (dynamic false), never detect.
    if (!dynamic || request.abliteration_specified ||
        std::ranges::none_of(profiles,
                             [](const auto* p) { return bool(p->trigger); }))
      return result;
    auto context = std::make_shared<DynamicAbliterationContext>();
    context->table = table;
    if (result.context) {
      context->prompt = QwenPrompt(result.context);
      context->cache_identity = result.context->cache_identity;
      context->cache_prefixes = result.context->cache_prefixes;
    }
    result.context = std::move(context);
    return result;
  }
  if (profiles.empty())
    throw std::invalid_argument(
        "abliteration profile is not loaded; prepare it first");
  // One profile (`profile` a name or omitted) or several (an array).
  const auto requested = request.abliteration_profiles.empty()
                             ? std::span<const adapt::AbliterationOverrides>(
                                   &request.abliteration_overrides, 1)
                             : std::span<const adapt::AbliterationOverrides>(
                                   request.abliteration_profiles);
  result.context = AbliterationContext(
      result.context, adapt::ResolveAbliterationSet(profiles, requested),
      table);
  return result;
}

TextScoringPrompt PrepareQwenScoring(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, models::qwen::vision::ImageCache& image_cache,
    const AbliterationProfileList& profiles,
    const std::shared_ptr<const adapt::AbliterationTable>& table,
    tokenization::ChatTemplateFamily family) {
  auto split = SplitScoringRequest(request, family);
  tokenization::TokenizerOptions content;
  content.parse_special_tokens = false;
  auto answer = tokenizer.Encode(split.answer, content);
  LimitScoredTokens(&answer, request);
  auto prompt = PrepareQwenPrompt(split.prompt, tokenizer, encoder, max_context,
                                  image_cache, family);
  if (!split.reasoning.empty()) {
    const auto reasoning = tokenizer.Encode(split.reasoning, content);
    prompt.tokens.insert(prompt.tokens.end(), reasoning.begin(),
                         reasoning.end());
  }
  if (!split.reasoning_close.empty()) {
    const auto close = tokenizer.Encode(split.reasoning_close);
    prompt.tokens.insert(prompt.tokens.end(), close.begin(), close.end());
  }
  return {SelectAbliteration(std::move(prompt), split.prompt, profiles, false,
                             table),
          {answer.begin(), answer.end()}};
}

std::shared_ptr<QwenImageContext> CopyQwenContext(
    const std::shared_ptr<const TextPromptContext>& context) {
  if (!context)
    return std::make_shared<QwenImageContext>();
  if (const auto* on =
          dynamic_cast<const AbliterationPromptContext*>(context.get()))
    return std::make_shared<AbliterationPromptContext>(*on);
  if (const auto* dynamic =
          dynamic_cast<const DynamicAbliterationContext*>(context.get()))
    return std::make_shared<DynamicAbliterationContext>(*dynamic);
  if (const auto* image = dynamic_cast<const QwenImageContext*>(context.get()))
    return std::make_shared<QwenImageContext>(*image);
  throw std::invalid_argument("invalid Qwen prompt context");
}

TextPreparedPrompt SelectLora(
    TextPreparedPrompt result, const ChatRequest& request,
    const std::shared_ptr<const adapt::LoraRegistry>& registry) {
  if (request.lora.empty())
    return result;
  if (!registry)
    throw std::invalid_argument("no LoRA adapter is loaded (--lora)");
  auto loras = std::make_shared<const adapt::SessionLoras>(
      registry->Select(request.lora));
  auto context = CopyQwenContext(result.context);
  context->BindAddTermIdentity({.lora = loras->identity});
  context->lora = std::move(loras);
  result.context = std::move(context);
  return result;
}

std::shared_ptr<const adapt::SessionLoras> LoraSelected(
    const std::shared_ptr<const TextPromptContext>& context) {
  const auto* image = dynamic_cast<const QwenImageContext*>(context.get());
  return image ? image->lora : nullptr;
}

std::shared_ptr<const adapt::AbliterationSettings> AbliterationSelected(
    const std::shared_ptr<const TextPromptContext>& context) {
  const auto* selection =
      dynamic_cast<const AbliterationPromptContext*>(context.get());
  return selection ? selection->settings : nullptr;
}

void PrepareVision(
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder) {
  if (!encoder)
    return;
  const auto started = std::chrono::steady_clock::now();
  (void)encoder->identity();
  const auto hashed = std::chrono::steady_clock::now();
  try {
    encoder->Upload();
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("could not upload the Qwen vision encoder: ") + e.what());
  }
  const auto uploaded = std::chrono::steady_clock::now();
  std::size_t heap_free = 0, heap_total = 0;
  (void)hipMemGetInfo(&heap_free, &heap_total);
  using Milliseconds = std::chrono::duration<double, std::milli>;
  Logger::Info("loader",
               "event=vision_prepared resident_bytes=" +
                   std::to_string(encoder->ResidentBytes()) + " identity_ms=" +
                   std::to_string(Milliseconds(hashed - started).count()) +
                   " upload_ms=" +
                   std::to_string(Milliseconds(uploaded - hashed).count()) +
                   " device_heap_free_bytes=" + std::to_string(heap_free) +
                   " " + Logger::MemoryStatus());
}

}  // namespace gufo::server
