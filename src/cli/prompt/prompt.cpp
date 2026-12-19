#include "src/cli/prompt/prompt.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/arg_parser.hpp"
#include "src/cli/lora_option.hpp"
#include "src/cli/sampling_options.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/image.hpp"
#include "src/core/text/model_load.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#endif

namespace gufo::cli {

// Hash emitted IDs in a portable byte order, after the timed generation.
// Decoded text alone can hide different token sequences.
static void PrintTokenTrace(std::span<const server::TextRunnerToken> tokens) {
  std::vector<std::uint8_t> bytes;
  bytes.reserve(tokens.size() * sizeof(std::uint32_t));
  for (const auto token : tokens) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
      bytes.push_back(static_cast<std::uint8_t>(token >> shift));
    }
  }
  std::cerr << "[TokenTrace]: count=" << tokens.size()
            << " sha256=" << crypto::Sha256Hex(bytes) << '\n';
}

static void RegisterImageOptions(ArgParser& parser, PromptOptions& opt) {
  parser.AddFlag("", "--add-vision-id",
                 "Prefix image inputs with Picture N: in the chat template",
                 "Prompt", &opt.add_vision_id);
  RegisterVisionSidecar(parser, opt.vision_model_path);
  parser.AddCustomOption(
      "", "--image", "PATH",
      "PNG/JPEG attached before text in the first user turn; repeat for "
      "multiple images",
      "Prompt",
      [&opt](std::string_view, std::string_view value, std::string* error) {
        if (value.empty()) {
          if (error)
            *error = "--image requires a file path";
          return false;
        }
        opt.image_paths.emplace_back(value);
        return true;
      });
}

static void AttachImages(const PromptOptions& opt,
                         tokenization::ChatMessage& message) {
  for (const auto& path : opt.image_paths) {
    message.images.push_back(
        {0, std::make_shared<const std::vector<std::uint8_t>>(
                core::ReadImageFile(path))});
  }
}

static void RegisterTextOptions(ArgParser& parser, PromptOptions& opt,
                                std::string_view command) {
  // Model
  RegisterTextModelPath(parser, opt.model_path);
  RegisterImageOptions(parser, opt);

  // Prompt & Formatting
  if (command == "prompt") {
    parser.AddOption("-p", "--prompt", "TEXT", "Direct input prompt text",
                     "Prompt", &opt.prompt_text);
    parser.AddOption("-f", "--file", "PATH",
                     "File path to read input prompt text from", "Prompt",
                     &opt.prompt_file);
  }
  parser.AddOption("", "--system", "PROMPT",
                   "Optional system role instructions prepended to the prompt",
                   "Prompt", &opt.system_prompt);
  if (command == "prompt") {
    parser.AddInverseFlag("", "--raw",
                          "Disable chat template framing and pass raw tokens",
                          "Prompt", &opt.use_chat_template);
    parser.AddInverseFlag(
        "", "--no-display-prompt",
        "Suppress echoing the prompt before generated response", "Prompt",
        &opt.display_prompt);
  }
  // Sampling
  RegisterMaxTokens(parser, opt.max_tokens, "Sampling",
                    "Maximum number of new tokens to generate (default: 128)");
  RegisterSamplingOptions(parser, &opt.sampling, "Sampling", true, true);

  // Reasoning
  RegisterReasoningOptions(parser, opt.reasoning_mode, opt.reasoning_effort,
                           opt.preserve_thinking, "Reasoning");

  // Speculative & Hardware
  RegisterDraftOptions(parser, opt, DraftCommand::kPrompt);

  parser.AddOption("-c", "--context", "N",
                   "GPU context tokens, prompt plus output (default: 4096; 0 = "
                   "model native context)",
                   "Model", &opt.context);
  RegisterKvCacheTypeOption(parser, &opt.kv_cache_type, "Model");
  RegisterModelOptions(parser, opt.model_options);
  RegisterLoraOption(parser, &opt.lora, "Model");
  parser.AddFlag("", "--cpu",
                 "Force CPU OpenMP execution fallback instead of GPU ROCm",
                 "Hardware", &opt.force_cpu);
  RegisterTimingOutput(parser, opt.verbose);

  if (command == "prompt") {
    parser.JoinPositionals(&opt.prompt_text);
  }
}

static void PrintTextHelp(std::string_view program_name,
                          std::string_view command) {
  PromptOptions opt;
  ArgParser parser(std::string(program_name) + " " + std::string(command),
                   command == "chat" ? "Interactive conversation."
                                     : "Execute one prompt request and exit.");
  RegisterTextOptions(parser, opt, command);
  parser.PrintHelp();
}

void PrintPromptHelp(std::string_view program_name) {
  PrintTextHelp(program_name, "prompt");
}

void PrintChatHelp(std::string_view program_name) {
  PrintTextHelp(program_name, "chat");
}

namespace {

void PrintModelLoadTime(std::chrono::steady_clock::time_point start,
                        bool success = true) {
  const double load_seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  auto& output = success ? std::cout : std::cerr;
  output << "[Model Load]: " << load_seconds << " s";
  if (!success) {
    output << " (failed)";
  }
  output << '\n';
}

std::optional<ReasoningEffort> ParseReasoningEffort(std::string_view value) {
  if (value == "minimal") {
    return ReasoningEffort::kMinimal;
  }
  if (value == "low") {
    return ReasoningEffort::kLow;
  }
  if (value == "medium") {
    return ReasoningEffort::kMedium;
  }
  if (value == "high") {
    return ReasoningEffort::kHigh;
  }
  if (value == "xhigh") {
    return ReasoningEffort::kXHigh;
  }
  if (value == "max") {
    return ReasoningEffort::kMax;
  }
  return std::nullopt;
}

ReasoningOptions PromptReasoningOptions(const PromptOptions& options) {
  ReasoningOptions reasoning;
  if (options.reasoning_mode == "on") {
    reasoning.enabled = true;
  } else if (options.reasoning_mode == "off") {
    reasoning.enabled = false;
  }
  if (options.reasoning_effort != "auto") {
    reasoning.effort = ParseReasoningEffort(options.reasoning_effort);
    reasoning.enabled = true;
  }
  if (options.preserve_thinking == "on") {
    reasoning.preserve_thinking = true;
  } else if (options.preserve_thinking == "off") {
    reasoning.preserve_thinking = false;
  }
  return reasoning;
}

struct PromptModel {
  bool cpu{};
  std::vector<server::TextRunnerToken> retained;
  std::shared_ptr<const server::TextPromptContext> context;
  server::LoadedTextModel loaded;
  std::shared_ptr<server::TextRunnerState> state;
};

bool LoadPromptModel(PromptOptions& opt, PromptModel& model) {
  const auto start = std::chrono::steady_clock::now();
  bool cpu = true;
#if defined(ENGINE_ENABLE_HIP)
  int devices = 0;
  cpu = opt.force_cpu || hipGetDeviceCount(&devices) != hipSuccess ||
        devices == 0;
#endif
  model.cpu = cpu;
  server::TextModelSpec spec{.path = opt.model_path,
                             .max_context = cpu ? 0u : opt.context,
                             .speculative_config = StandaloneDraft(opt),
                             .vision_model_path = opt.vision_model_path,
                             .kv_cache_type = opt.kv_cache_type,
                             .model_options = opt.model_options,
                             .lora = opt.lora,
                             .cpu = cpu,
                             .standalone = true,
                             .uses_chat_template = opt.use_chat_template};
  std::string why;
  if (!server::LoadTextModel(spec, model.loaded, &why)) {
    PrintModelLoadTime(start, false);
    std::cerr << "Error loading model: " << why << '\n';
    return false;
  }
  if (!opt.image_paths.empty() && !model.loaded.supports_images)
    throw std::invalid_argument(
        "image input requires a compatible model and vision sidecar");
  opt.sampling = sampling::ResolveTextSampling(
      model.loaded.preset, PromptReasoningOptions(opt).enabled, opt.sampling,
      opt.sampling_supplied);
  model.state = model.loaded.runner->OpenLocalState();
#if defined(ENGINE_ENABLE_HIP)
  if (opt.verbose && !cpu) {
    int device{};
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) == hipSuccess &&
        hipGetDeviceProperties(&properties, device) == hipSuccess) {
      const std::string_view architecture(properties.gcnArchName);
      std::cout << "[Engine]: " << properties.name << ' '
                << architecture.substr(0, architecture.find(':'))
                << " GPU Executor\n";
    }
  }
#endif
  PrintModelLoadTime(start);
  return true;
}

std::string GenerateResponse(PromptModel& model, const PromptOptions& options,
                             const server::ChatRequest& request) {
  auto& runner = *model.loaded.runner;
  auto& state = *model.state;
  const auto prompt = runner.PreparePrompt(request);
  if (!prompt || prompt->tokens.empty())
    throw std::invalid_argument("empty or invalid prompt");
  const auto context = runner.Descriptor().max_context;
  if (prompt->tokens.size() > context ||
      options.max_tokens > context - prompt->tokens.size())
    throw std::length_error("prompt and output exceed the model context");
  const auto reservation = runner.ReserveRequestMemory(prompt->context.get());
  std::size_t offset = 0;
  if (!model.retained.empty()) {
    const auto count = model.retained.size();
    const auto identity = [count](const auto& context) {
      return context ? context->CacheIdentity(count)
                     : std::span<const std::uint8_t>{};
    };
    if (count < prompt->tokens.size() && runner.LiveStateReusable(state) &&
        std::equal(model.retained.begin(), model.retained.end(),
                   prompt->tokens.begin()) &&
        std::ranges::equal(identity(model.context),
                           identity(prompt->context))) {
      runner.PreparePrefixReuse(state, model.retained);
      offset = count;
    } else
      state.Invalidate();
  } else if (state.CheckpointPosition())
    state.Invalidate();
  runner.SetPromptContext(state, prompt->context);
  if (options.verbose)
    std::cout << "Prompt tokens: " << prompt->tokens.size()
              << "\nMax tokens: " << options.max_tokens
              << "\n--- Generation Output ---\n";
  auto start = std::chrono::steady_clock::now();
  while (offset < prompt->tokens.size()) {
    const auto remaining = prompt->tokens.size() - offset;
    const auto step = runner.Prefill(state, prompt->tokens, offset, remaining);
    if (!step.consumed_tokens || step.consumed_tokens > remaining)
      throw std::runtime_error("invalid model prefill progress");
    offset += step.consumed_tokens;
  }
  const auto before = state.VerificationSteps();
  sampling::SamplerState sampler(options.sampling, prompt->tokens);
  std::vector<server::TextRunnerToken> generated;
  std::string reply;
  std::size_t rounds = 0, drafted = 0, accepted = 0, lookup = 0,
              lookup_accepted = 0;
  while (generated.size() < options.max_tokens) {
    const auto remaining = options.max_tokens - generated.size();
    auto step = runner.DecodeStep(state, remaining, sampler);
    if (step.failure)
      std::rethrow_exception(step.failure);
    if (step.selections.size() > remaining ||
        (step.selections.empty() && !step.stop))
      throw std::runtime_error("invalid model decode progress");
    for (const auto& selection : step.selections) {
      sampler.Accept(selection.token);
      generated.push_back(selection.token);
      reply += selection.piece;
      std::cout << selection.piece << std::flush;
    }
    rounds += step.draft_rounds;
    drafted += step.draft_tokens;
    accepted += step.draft_accepted_tokens;
    lookup += step.lookup_tokens;
    lookup_accepted += step.lookup_accepted_tokens;
    if (step.stop)
      break;
  }
  const auto tail = runner.HeldText(state, std::nullopt);
  reply += tail;
  std::cout << tail << '\n';
  if (options.verbose) {
    const auto seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    std::cout << "Generated " << generated.size() << " tokens on "
              << (model.cpu ? "CPU" : "GPU") << " in " << seconds << "s ("
              << (seconds > 0 ? generated.size() / seconds : 0.0)
              << " tok/s)\n";
    if (before) {
      const auto after = state.VerificationSteps().value();
      std::cerr << "[Speculative]: acceptance="
                << (drafted ? static_cast<double>(accepted) / drafted : 0.0)
                << " drafted=" << drafted << " accepted=" << accepted
                << " verification_steps=" << (after - *before) << '\n';
    } else if (rounds)
      std::cerr << "[Speculative]: cycles=" << rounds << " drafted=" << drafted
                << " accepted=" << accepted << " lookup_proposed=" << lookup
                << " lookup_accepted=" << lookup_accepted << '\n';
    PrintTokenTrace(generated);
  }
  model.retained = prompt->tokens;
  model.retained.insert(model.retained.end(), generated.begin(),
                        generated.end());
  const auto position = state.CheckpointPosition();
  if (position <= model.retained.size())
    model.retained.resize(position);
  else
    model.retained.clear();
  model.context = prompt->context;
  return reply;
}

server::ChatRequest PromptRequest(const PromptOptions& options) {
  server::ChatRequest request;
  request.reasoning = PromptReasoningOptions(options);
  request.add_vision_id = options.add_vision_id;
  if (!options.system_prompt.empty())
    request.messages.push_back(
        {tokenization::ChatRole::kSystem, options.system_prompt});
  for (const auto& lora : options.lora)
    request.lora.push_back({lora.name, lora.scale});
  return request;
}

}  // namespace

static std::optional<PromptOptions> ParseTextOptions(
    std::span<const char* const> args, std::string* error_msg,
    std::string_view command) {
  PromptOptions opt;
  gufo::cli::ArgParser parser("gufo prompt",
                              "Execute one prompt request and exit.");
  RegisterTextOptions(parser, opt, command);

  if (!parser.Parse(args, error_msg)) {
    return std::nullopt;
  }
  if (parser.IsHelpRequested()) {
    return std::nullopt;
  }
  opt.sampling_supplied = SamplingOptionsSupplied(parser);
  try {
    opt.sampling.Validate();
  } catch (const std::invalid_argument& exception) {
    if (error_msg != nullptr) {
      *error_msg = exception.what();
    }
    return std::nullopt;
  }
  if ((!opt.image_paths.empty() || !opt.vision_model_path.empty()) &&
      (opt.force_cpu || !opt.use_chat_template)) {
    if (error_msg)
      *error_msg = "image input requires ROCm and chat framing";
    return std::nullopt;
  }
  if (opt.force_cpu && !opt.speculative_backend.empty()) {
    if (error_msg != nullptr) {
      *error_msg =
          "speculative decoding requires the ROCm backend; remove --cpu";
    }
    return std::nullopt;
  }
  const auto& backend = opt.speculative_backend;
  if (backend == "dflash2" && opt.dflash_model_path.empty()) {
    if (error_msg != nullptr)
      *error_msg = "DFlash2 requires --dflash-model";
    return std::nullopt;
  }
  // An MTP head can be embedded. The model loader checks its source.

  if (opt.draft_tokens == 0 || opt.min_draft_tokens == 0 ||
      opt.min_draft_tokens > opt.draft_tokens) {
    if (error_msg != nullptr) {
      *error_msg = "min-draft-tokens cannot exceed draft-tokens";
    }
    return std::nullopt;
  }
  if (!opt.draft_policy.empty() &&
      ((opt.draft_policy != "fixed" && opt.draft_policy != "adaptive") ||
       (opt.speculative_backend != "dflash2" &&
        opt.speculative_backend != "mtp"))) {
    if (error_msg != nullptr)
      *error_msg =
          "--draft-policy requires a speculative backend and fixed or adaptive";
    return std::nullopt;
  }
  if (opt.min_draft_tokens != 1 && backend == "dflash2") {
    if (error_msg != nullptr)
      *error_msg =
          "DFlash2 requires --min-draft-tokens 1; bound blocks with "
          "--draft-tokens";
    return std::nullopt;
  }
  if (opt.reasoning_mode != "on" && opt.reasoning_mode != "off" &&
      opt.reasoning_mode != "auto") {
    if (error_msg != nullptr) {
      *error_msg = "--think must be on, off, or auto";
    }
    return std::nullopt;
  }
  if (opt.reasoning_effort != "auto" &&
      !ParseReasoningEffort(opt.reasoning_effort).has_value()) {
    if (error_msg != nullptr) {
      *error_msg =
          "--reasoning-effort must be auto, minimal, low, medium, high, "
          "xhigh, or max";
    }
    return std::nullopt;
  }
  if (opt.reasoning_mode == "off" && opt.reasoning_effort != "auto") {
    if (error_msg != nullptr) {
      *error_msg = "--reasoning-effort cannot be set while --think is off";
    }
    return std::nullopt;
  }
  if (opt.preserve_thinking != "on" && opt.preserve_thinking != "off" &&
      opt.preserve_thinking != "auto") {
    if (error_msg != nullptr) {
      *error_msg = "--preserve-thinking must be on, off, or auto";
    }
    return std::nullopt;
  }
  return opt;
}

std::optional<PromptOptions> ParsePromptOptions(
    std::span<const char* const> args, std::string* error_msg) {
  return ParseTextOptions(args, error_msg, "prompt");
}

int RunPrompt(std::span<const char* const> args) {
  std::string parse_err;
  const auto opt_res = ParsePromptOptions(args, &parse_err);
  if (!opt_res.has_value()) {
    if (!parse_err.empty()) {
      std::cerr << "Error: " << parse_err << "\n";
      PrintPromptHelp("gufo");
      return 2;
    }
    PrintPromptHelp("gufo");
    return 0;
  }

  auto opt = *opt_res;

  if (!opt.prompt_file.empty()) {
    std::ifstream file(opt.prompt_file);
    if (!file.is_open()) {
      std::cerr << "Error: could not open prompt file '" << opt.prompt_file
                << "'\n";
      return 1;
    }
    std::string file_content((std::istreambuf_iterator<char>(file)),
                             std::istreambuf_iterator<char>());
    if (!opt.prompt_text.empty()) {
      opt.prompt_text = file_content + "\n" + opt.prompt_text;
    } else {
      opt.prompt_text = std::move(file_content);
    }
  }

  if (opt.prompt_text.empty() && opt.model_path.empty()) {
    PrintPromptHelp("gufo");
    return 0;
  }

  if (opt.model_path.empty()) {
    std::cout
        << "gufo prompt: prompt received: \"" << opt.prompt_text << "\"\n"
        << "(Specify --model <PATH.gguf> to execute local model generation)\n";
    return 0;
  }

  try {
    PromptModel model;
    if (!LoadPromptModel(opt, model))
      return 1;
    auto request = PromptRequest(opt);
    if (opt.use_chat_template) {
      request.messages.push_back(
          {tokenization::ChatRole::kUser, opt.prompt_text});
      AttachImages(opt, request.messages.back());
    } else {
      request.raw_prompt = opt.prompt_text;
    }
    (void)GenerateResponse(model, opt, request);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Generation failed: " << e.what() << '\n';
    return 1;
  }
}

int RunChat(std::span<const char* const> args) {
  std::string parse_err;
  const auto opt_res = ParseTextOptions(args, &parse_err, "chat");
  if (!opt_res.has_value()) {
    if (!parse_err.empty()) {
      std::cerr << "Error: " << parse_err << "\n";
      PrintChatHelp("gufo");
      return 2;
    }
    PrintChatHelp("gufo");
    return 0;
  }

  auto opt = *opt_res;
  if (opt.model_path.empty()) {
    std::cout << "gufo chat: interactive conversation mode\n"
              << "(Specify --model <PATH.gguf> to load model weights)\n";
    return 0;
  }

  try {
    PromptModel model;
    if (!LoadPromptModel(opt, model))
      return 1;
    auto request = PromptRequest(opt);
    std::cout << "=== Gufo Interactive Chat ("
              << model.loaded.runner->Descriptor().model_id
              << ") ===\nType 'exit' or Ctrl+D to quit.\n\n";
    bool first = true;
    for (std::string line; std::cout << ">>> User: " << std::flush,
                           std::getline(std::cin, line);) {
      if (line == "exit" || line == "quit")
        break;
      if (line.empty())
        continue;
      request.messages.push_back(
          {tokenization::ChatRole::kUser, std::move(line)});
      if (first)
        AttachImages(opt, request.messages.back());
      first = false;
      std::cout << "<<< Assistant: ";
      auto answer = GenerateResponse(model, opt, request);
      tokenization::ChatMessage reply{tokenization::ChatRole::kAssistant, ""};
      const auto phase = model.loaded.runner->InitialOutputState(request);
      const auto tags = model.loaded.runner->ReasoningBudgetTags();
      const bool opened = phase == server::OutputPhase::kAuto &&
                          !tags.start.empty() && answer.starts_with(tags.start);
      if (opened || phase == server::OutputPhase::kReasoning) {
        if (opened)
          answer.erase(0, tags.start.size());
        const auto end =
            tags.ends.empty() ? tags.forced_end : tags.ends.front();
        const auto boundary = answer.find(end);
        reply.thought = answer.substr(0, boundary);
        if (boundary != std::string::npos)
          reply.content = answer.substr(boundary + end.size());
      } else
        reply.content = std::move(answer);
      // A token budget can end on just the thought opener. A turn with
      // no text or thought cannot be rendered back into every template.
      if (!reply.thought.empty() || !reply.content.empty())
        request.messages.push_back(std::move(reply));
      std::cout << '\n';
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Generation failed: " << e.what() << '\n';
    return 1;
  }
}

}  // namespace gufo::cli
