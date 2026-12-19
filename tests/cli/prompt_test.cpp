#include "src/cli/prompt/prompt.hpp"

#include <array>
#include <cassert>
#include <iostream>
#include <span>
#include <string>

void TestDefaultOptions() {
  const std::array<const char*, 2> args = {"Hello", "world"};
  const auto opt = gufo::cli::ParsePromptOptions(args);
  assert(opt.has_value());
  assert(opt->prompt_text == "Hello world");
  assert(opt->max_tokens == 128);
  assert(opt->sampling.temperature == 0.0F);
  assert(!opt->sampling_supplied.temperature && !opt->sampling_supplied.top_k);
  assert(opt->use_chat_template);
  assert(opt->system_prompt.empty());
  assert(opt->reasoning_mode == "auto");
  assert(opt->reasoning_effort == "auto");
  assert(opt->preserve_thinking == "auto");
  assert(!opt->verbose);
  assert(opt->draft_tokens == 7);
  assert(opt->min_draft_tokens == 1);
  assert(opt->context == 4096);
}

void TestExplicitFlags() {
  const std::array<const char*, 10> args = {
      "--model", "model.gguf", "-n", "256",  "--temperature",
      "0.7",     "--raw",      "-v", "Test", "prompt"};
  const auto opt = gufo::cli::ParsePromptOptions(args);
  assert(opt.has_value());
  assert(opt->model_path == "model.gguf");
  assert(opt->max_tokens == 256);
  assert(opt->sampling.temperature > 0.69F &&
         opt->sampling.temperature < 0.71F);
  assert(opt->sampling_supplied.temperature && !opt->sampling_supplied.top_p);
  assert(!opt->use_chat_template);
  assert(opt->verbose);
  assert(opt->prompt_text == "Test prompt");
  const std::array<const char*, 3> long_context = {"--context", "16384", "x"};
  assert(gufo::cli::ParsePromptOptions(long_context)->context == 16384);
  const char* neutral[] = {"--temperature=0", "--top-k=0",
                           "--presence-penalty=0", "-s=0", "Hello"};
  const auto zero = gufo::cli::ParsePromptOptions(neutral);
  assert(zero);
  const auto sampling = gufo::sampling::ResolveTextSampling(
      gufo::sampling::TextModelPreset::kQwen38, false, zero->sampling,
      zero->sampling_supplied);
  assert(sampling.temperature == 0 && sampling.top_k == 0 &&
         sampling.presence_penalty == 0 && sampling.seed == 0);
  assert(sampling.top_p == 0.8F);
}

void TestFlashMtpFlags() {
  const char* args[] = {"--speculative",  "mtp", "--mtp-model",   "mtp.gguf",
                        "--draft-tokens", "3",   "--temperature", "0.7",
                        "--seed",         "1",   "Prompt"};
  const auto opt = gufo::cli::ParsePromptOptions(args);
  assert(opt.has_value());
  assert(opt->speculative_backend == "mtp");
  assert(opt->draft_tokens == 3);
  assert(opt->sampling.temperature == 0.7F && opt->sampling.seed == 1);
}

void TestImageFlags() {
  const char* args[] = {"--image", "a.png",           "--image",
                        "b.jpg",   "--add-vision-id", "Compare"};
  const auto opt = gufo::cli::ParsePromptOptions(args);
  assert(opt && opt->add_vision_id);
  assert((opt->image_paths == std::vector<std::string>{"a.png", "b.jpg"}));
  assert(!gufo::cli::ParsePromptOptions(std::array{"Compare"})->add_vision_id);
  std::vector<const char*> many;
  for (unsigned i = 0; i < 17; ++i)
    many.insert(many.end(), {"--image", "a.png"});
  many.push_back("Compare");
  const auto parsed = gufo::cli::ParsePromptOptions(many);
  assert(parsed && parsed->image_paths.size() == 17);
  assert(!gufo::cli::ParsePromptOptions(std::array{"--image", ""}));
}

void TestInvalidFlags() {
  std::string err;
  const std::array<const char*, 1> args1 = {"--model"};
  assert(!gufo::cli::ParsePromptOptions(args1, &err).has_value());
  assert(!err.empty());

  const std::array<const char*, 2> args2 = {"-n", "not_a_number"};
  assert(!gufo::cli::ParsePromptOptions(args2, &err).has_value());

  const std::array<const char*, 2> args3 = {"-t", "invalid_float"};
  assert(!gufo::cli::ParsePromptOptions(args3, &err).has_value());

  const std::array<const char*, 4> args5 = {"--draft-tokens", "3",
                                            "--min-draft-tokens", "4"};
  assert(!gufo::cli::ParsePromptOptions(args5, &err).has_value());

  const std::array<const char*, 2> args6 = {"--top-p", "-0.01"};
  assert(!gufo::cli::ParsePromptOptions(args6, &err).has_value());
  const auto zero_top_p =
      gufo::cli::ParsePromptOptions(std::array{"--top-p", "0"}, &err);
  assert(zero_top_p && zero_top_p->sampling.top_p == 0.0F);

  const std::array<const char*, 6> unsupported_floor = {
      "--speculative",      "dflash2", "--dflash-model", "draft.gguf",
      "--min-draft-tokens", "2"};
  assert(!gufo::cli::ParsePromptOptions(unsupported_floor, &err).has_value());
  assert(err.find("min-draft-tokens") != std::string::npos);
  for (const char* policy : {"fixed", "adaptive", "unknown"}) {
    const std::array<const char*, 6> args = {"--speculative",  "dflash2",
                                             "--dflash-model", "draft.gguf",
                                             "--draft-policy", policy};
    const auto parsed = gufo::cli::ParsePromptOptions(args, &err);
    assert(parsed.has_value() == (std::string_view(policy) != "unknown"));
    if (parsed)
      assert(parsed->draft_policy == policy);
  }
  const std::array<const char*, 6> fixed_mtp = {"--speculative",  "mtp",
                                                "--mtp-model",    "draft.gguf",
                                                "--draft-policy", "fixed"};
  assert(gufo::cli::ParsePromptOptions(fixed_mtp, &err).has_value());
  const std::array<const char*, 2> policy_without_backend = {"--draft-policy",
                                                             "adaptive"};
  assert(!gufo::cli::ParsePromptOptions(policy_without_backend, &err));

  const std::array<const char*, 2> args8 = {"--chat-template", "qwen"};
  assert(!gufo::cli::ParsePromptOptions(args8, &err).has_value());

  const std::array<const char*, 2> args9 = {"--reasoning-budget", "1024"};
  assert(!gufo::cli::ParsePromptOptions(args9, &err).has_value());

  const std::array<const char*, 2> missing_path = {"--speculative", "dflash2"};
  assert(!gufo::cli::ParsePromptOptions(missing_path, &err));
  assert(err.find("requires --") != std::string::npos);
  const std::array<const char*, 2> embedded = {"--speculative", "mtp"};
  const auto mtp = gufo::cli::ParsePromptOptions(embedded, &err);
  assert(mtp && mtp->speculative_backend == "mtp" &&
         mtp->mtp_model_path.empty());
  const std::array<const char*, 5> cpu_spec = {
      "--cpu", "--speculative", "dflash2", "--dflash-model", "draft.gguf"};
  assert(!gufo::cli::ParsePromptOptions(cpu_spec, &err).has_value());
  assert(err.find("ROCm") != std::string::npos);
  const std::array<const char*, 3> cpu_ar = {"--cpu", "--speculative", "off"};
  assert(gufo::cli::ParsePromptOptions(cpu_ar, &err).has_value());
}

void TestSamplingAndReasoningFlags() {
  const std::array<const char*, 29> args = {"--model",
                                            "model.gguf",
                                            "--top-p",
                                            "0.9",
                                            "--top-k",
                                            "50",
                                            "--min-p",
                                            "0.05",
                                            "--min-keep",
                                            "3",
                                            "-s",
                                            "42",
                                            "--repeat-penalty",
                                            "1.15",
                                            "--repeat-last-n",
                                            "128",
                                            "--frequency-penalty",
                                            "0.25",
                                            "--presence-penalty",
                                            "0.5",
                                            "--think",
                                            "on",
                                            "--reasoning-effort",
                                            "high",
                                            "--preserve-thinking",
                                            "off",
                                            "--no-display-prompt",
                                            "-p",
                                            "Explicit prompt text"};
  const auto opt = gufo::cli::ParsePromptOptions(args);
  assert(opt.has_value());
  assert(opt->model_path == "model.gguf");
  assert(opt->sampling.top_p > 0.89F && opt->sampling.top_p < 0.91F);
  assert(opt->sampling.top_k == 50);
  assert(opt->sampling.min_p > 0.04F && opt->sampling.min_p < 0.06F);
  assert(opt->sampling.min_keep == 3);
  assert(opt->sampling.seed == 42);
  assert(opt->sampling.repeat_penalty > 1.14F &&
         opt->sampling.repeat_penalty < 1.16F);
  assert(opt->sampling.repeat_last_n == 128);
  assert(opt->sampling.frequency_penalty > 0.24F &&
         opt->sampling.frequency_penalty < 0.26F);
  assert(opt->sampling.presence_penalty > 0.49F &&
         opt->sampling.presence_penalty < 0.51F);
  const auto resolved = gufo::sampling::ResolveTextSampling(
      gufo::sampling::TextModelPreset::kQwen38, false, opt->sampling,
      opt->sampling_supplied);
  assert(resolved.temperature == 0.7F);
  assert(resolved.top_p == opt->sampling.top_p &&
         resolved.top_k == opt->sampling.top_k &&
         resolved.min_p == opt->sampling.min_p &&
         resolved.min_keep == opt->sampling.min_keep &&
         resolved.seed == opt->sampling.seed &&
         resolved.repeat_penalty == opt->sampling.repeat_penalty &&
         resolved.repeat_last_n == opt->sampling.repeat_last_n &&
         resolved.frequency_penalty == opt->sampling.frequency_penalty &&
         resolved.presence_penalty == opt->sampling.presence_penalty);
  assert(opt->reasoning_mode == "on");
  assert(opt->reasoning_effort == "high");
  assert(opt->preserve_thinking == "off");
  assert(!opt->display_prompt);
  assert(opt->prompt_text == "Explicit prompt text");
}

void TestKvCacheTypeFlag() {
  const auto absent = gufo::cli::ParsePromptOptions(std::array{"Hello"});
  assert(absent && !absent->kv_cache_type.has_value());
  const auto kvarn = gufo::cli::ParsePromptOptions(
      std::array{"--kv-cache-type", "kvarn-k4v2", "Hello"});
  assert(kvarn && kvarn->kv_cache_type == gufo::cli::KvCacheType::kKvarnK4V2);
  assert(kvarn->prompt_text == "Hello");
  const auto fp16 =
      gufo::cli::ParsePromptOptions(std::array{"--kv-cache-type=fp16", "Hi"});
  assert(fp16 && fp16->kv_cache_type == gufo::cli::KvCacheType::kFp16);
  std::string err;
  assert(!gufo::cli::ParsePromptOptions(
      std::array{"--kv-cache-type", "fp32", "Hi"}, &err));
  assert(err.find("--kv-cache-type must be") != std::string::npos);
}

void TestHcModeFlag() {
  const auto absent = gufo::cli::ParsePromptOptions(std::array{"Hello"});
  assert(absent && !absent->model_options.contains("hc-mode"));
  const auto q8 =
      gufo::cli::ParsePromptOptions(std::array{"--hc-mode", "q8", "Hello"});
  assert(q8 && q8->model_options.at("hc-mode") == "q8" &&
         q8->prompt_text == "Hello");
  const auto calibrated = gufo::cli::ParsePromptOptions(
      std::array{"--hc-mode=q8-calibrated", "Hi"});
  assert(calibrated &&
         calibrated->model_options.at("hc-mode") == "q8-calibrated");
  const auto fp16 =
      gufo::cli::ParsePromptOptions(std::array{"--hc-mode", "fp16", "Hi"});
  assert(fp16 && fp16->model_options.at("hc-mode") == "fp16");
  for (const char* bad : {"f16", "Q8", "q8_0", "calibrated"}) {
    std::string err;
    assert(!gufo::cli::ParsePromptOptions(std::array{"--hc-mode", bad, "Hi"},
                                          &err));
    assert(err.find("--hc-mode must be fp16, q8 or q8-calibrated") !=
           std::string::npos);
  }
}

int main() {
  TestDefaultOptions();
  TestExplicitFlags();
  TestSamplingAndReasoningFlags();
  TestFlashMtpFlags();
  TestImageFlags();
  TestInvalidFlags();
  TestKvCacheTypeFlag();
  TestHcModeFlag();
  std::cout << "All prompt CLI tests passed.\n";
  return 0;
}
