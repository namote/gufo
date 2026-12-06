#include "src/core/text/model_load.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/sampling_preset.hpp"

namespace gufo::server::qwen_factory {
namespace {
struct CpuState final : TextRunnerState {
  CpuState(std::shared_ptr<const models::CpuModel> model, std::uint32_t context)
      : generator(std::move(model), context) {}
  void Invalidate() noexcept override {
    generator.Reset();
    position = 0;
  }
  models::QwenGenerator generator;
  std::size_t position{};
};

class CpuRunner final : public TextModelRunner {
public:
  CpuRunner(TextModelReader reader,
            std::shared_ptr<const models::CpuModel> model)
      : reader_(std::move(reader)),
        model_(std::move(model)),
        family_(tokenization::QwenChatTemplate::FamilyFromGguf(*reader_)) {}
  TextRunnerDescriptor Descriptor() const override {
    const auto& config = model_->weights.config;
    return {
        .model_id = config.model_name,
        .state_abi = "cpu-f32",
        .max_context = config.context_length ? config.context_length : 4096};
  }
  TextRunnerResourceClaim ResourceClaim() const override { return {}; }
  std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{}};
  }
  std::shared_ptr<TextRunnerState> OpenLocalState() const override {
    return std::make_shared<CpuState>(model_, Descriptor().max_context);
  }
  std::vector<TextRunnerToken> Tokenize(std::string_view text) const override {
    return model_->tokenizer->Encode(text);
  }
  OutputPhase InitialOutputState(const ChatRequest& request) const override {
    return tokenization::ResolveQwenChatOptions(request.reasoning,
                                                request.add_vision_id, family_)
                   .enable_thinking
               ? OutputPhase::kReasoning
               : OutputPhase::kContent;
  }
  std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    if (request.raw_prompt)
      return Tokenize(*request.raw_prompt);
    return tokenization::QwenChatTemplate::RenderAndTokenize(
        *model_->tokenizer, request.messages, request.tools,
        tokenization::ResolveQwenChatOptions(request.reasoning,
                                             request.add_vision_id, family_));
  }
  std::string Decode(std::span<const TextRunnerToken> tokens) const override {
    return model_->tokenizer->Decode(tokens);
  }
  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset,
                          std::size_t budget) const override {
    auto& cpu = static_cast<CpuState&>(state);
    if (offset != cpu.position || offset > prompt.size() ||
        prompt.size() > Descriptor().max_context)
      throw std::invalid_argument("invalid CPU prefill frontier");
    const auto count = std::min(budget, prompt.size() - offset);
    for (auto token : prompt.subspan(offset, count))
      Advance(cpu, token);
    return {.consumed_tokens = count,
            .decode_ready = cpu.position == prompt.size()};
  }
  TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    const auto token =
        sampler.Sample(static_cast<CpuState&>(state).generator.Logits());
    return {.stop = model_->tokenizer->IsStopToken(token),
            .token = token,
            .piece = Decode(std::span(&token, 1))};
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& cpu = static_cast<CpuState&>(state);
    if (cpu.position >= Descriptor().max_context)
      throw std::length_error("CPU context exhausted");
    cpu.generator.Forward(token, static_cast<std::uint32_t>(cpu.position));
    ++cpu.position;
  }
  std::size_t CheckpointPosition(const TextRunnerState& state) const override {
    return static_cast<const CpuState&>(state).position;
  }

private:
  TextModelReader reader_;  // Owns the storage addressed by model weights.
  std::shared_ptr<const models::CpuModel> model_;
  tokenization::ChatTemplateFamily family_;
};
}  // namespace
bool OpenCpu(TextModelReader reader, const TextModelSpec& spec,
             LoadedTextModel& loaded, std::string* error) {
  if (!spec.lora.empty() || spec.kv_cache_type ||
      !spec.vision_model_path.empty() ||
      spec.speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(error,
             "CPU generation uses FP32 KV and requires a text-only prompt "
             "without LoRA or speculative decoding");
    return false;
  }
  auto model = models::CpuModel::Load(*reader, error);
  if (!model)
    return false;
  loaded.preset = models::qwen::SamplingPresetOf(*reader);
  loaded.runner =
      std::make_shared<CpuRunner>(std::move(reader), std::move(model));
  return true;
}
}  // namespace gufo::server::qwen_factory
