#include "src/cli/arg_parser.hpp"

#include <array>
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

#include "src/cli/sampling_options.hpp"
#include "src/cli/text_options.hpp"

void TestBasicFlagsAndOptions() {
  gufo::cli::ArgParser parser("test_app", "A test application");
  bool verbose = false;
  std::string model = "default.gguf";
  int threads = 4;
  float temperature = 0.5f;

  parser.AddFlag("-v", "--verbose", "Enable verbose mode", "General", &verbose);
  parser.AddOption("-m", "--model", "PATH", "Path to model", "Model", &model);
  parser.AddOption("-t", "--threads", "N", "Number of threads", "Compute",
                   &threads);
  parser.AddOption("--temp", "--temperature", "T", "Sampling temperature",
                   "Sampling", &temperature);

  const std::array<const char*, 7> args = {"-v", "--model", "custom.gguf", "-t",
                                           "8",  "--temp",  "0.9"};

  std::string err;
  assert(parser.Parse(args, &err));
  assert(verbose == true);
  assert(model == "custom.gguf");
  assert(threads == 8);
  assert(temperature > 0.89f && temperature < 0.91f);
}

void TestServedModelOptions() {
  gufo::cli::ArgParser parser("serve");
  std::vector<gufo::cli::ServedTextModel> models;
  gufo::cli::RegisterServedTextModels(parser, models);
  const std::array args = {"--served-model-name=first",
                           "-m",
                           "a.gguf",
                           "--served-model-name=alias",
                           "--model=b.gguf",
                           "--served-model-name=second"};
  std::string error;
  assert(parser.Parse(args, &error));
  assert(models.size() == 2 && models[0].path == "a.gguf" &&
         models[1].path == "b.gguf");
  assert((models[0].names == std::vector<std::string>{"first", "alias"}));
  assert((models[1].names == std::vector<std::string>{"second"}));
  assert(!parser.Parse(std::array{"--model", ""}, &error) &&
         error == "--model <PATH> is required");
}

void TestListParsing() {
  gufo::cli::ArgParser parser("test_bench");
  std::vector<std::size_t> depths;
  parser.AddOption("", "--n-depth", "LIST", "List of depths", "Bench", &depths);

  const std::array<const char*, 2> args = {"--n-depth", "4096,8192,16384"};
  std::string err;
  assert(parser.Parse(args, &err));
  assert((depths == std::vector<std::size_t>{4096, 8192, 16384}));

  const std::array<const char*, 2> invalid_args = {"--n-depth", "4096,invalid"};
  assert(!parser.Parse(invalid_args, &err));
  assert(!err.empty());

  for (const char* malformed : {"4096,8192,", "", ",4096", "4096,,8192"}) {
    depths = {1};
    err.clear();
    const std::array<const char*, 2> malformed_args = {"--n-depth", malformed};
    assert(!parser.Parse(malformed_args, &err));
    assert(!err.empty());
    assert((depths == std::vector<std::size_t>{1}));
  }

  const std::array<const char*, 2> single_args = {"--n-depth", "7"};
  assert(parser.Parse(single_args, &err));
  assert((depths == std::vector<std::size_t>{7}));
}

void TestPositionals() {
  gufo::cli::ArgParser parser("test_prompt");
  std::string prompt;
  std::string model;
  parser.AddOption("-m", "--model", "PATH", "Model path", "Model", &model);
  parser.JoinPositionals(&prompt);

  const std::array<const char*, 4> args = {"-m", "model.gguf", "Hello",
                                           "world"};
  std::string err;
  assert(parser.Parse(args, &err));
  assert(model == "model.gguf");
  assert(prompt == "Hello world");
}

void TestHelpFormatting() {
  gufo::cli::ArgParser parser("gufo run", "Run inference on Strix Halo");
  std::string model;
  bool interactive = false;
  parser.AddOption("-m", "--model", "PATH", "Model file", "Model", &model);
  parser.AddFlag("-i", "--interactive", "Interactive chat", "Execution",
                 &interactive);

  std::string help = parser.FormatHelp();
  assert(help.find("Usage: gufo run [OPTIONS]") != std::string::npos);
  assert(help.find("Model:") != std::string::npos);
  assert(help.find("Execution:") != std::string::npos);
  assert(help.find("--model") != std::string::npos);
  assert(help.find("--interactive") != std::string::npos);
}

void TestUnexpectedPositionalsAndParserReuse() {
  gufo::cli::ArgParser parser("test");
  std::string text;
  bool verbose = false;
  parser.AddOption("", "--text", "TEXT", "Text", "Input", &text);
  parser.AddFlag("-v", "--verbose", "Verbose", "General", &verbose);
  std::string error;
  const char* unexpected[] = {"typo"};
  assert(!parser.Parse(unexpected, &error));
  assert(error.find("typo") != std::string::npos);
  const char* help[] = {"--help"};
  assert(parser.Parse(help, &error));
  assert(parser.IsHelpRequested() && error.empty());
  const char* value[] = {"--text", "-v"};
  assert(parser.Parse(value, &error));
  assert(!parser.IsHelpRequested());
  assert(text == "-v" && !verbose);
  assert(parser.WasSupplied("--text") && !parser.WasSupplied("-v"));
  const char* inline_value[] = {"--text=audio"};
  assert(parser.Parse(inline_value, &error));
  assert(text == "audio");
  assert(parser.WasSupplied("--text"));
  assert(parser.Parse(help, &error));
  assert(!parser.WasSupplied("--text"));
}

// The shared sampling CLIs register no acceptance option; serve's one MODE
// option turns typical acceptance on, off is the default, and nothing else
// spells it.
void TestTypicalAcceptanceOption() {
  gufo::cli::ArgParser shared("test_prompt");
  gufo::sampling::SamplingConfig config;
  gufo::cli::RegisterSamplingOptions(shared, &config, "Sampling", false, true);
  std::string error;
  const char* unknown[] = {"--typical-acceptance", "on"};
  assert(!shared.Parse(unknown, &error));
  assert(shared.FormatHelp().find("typical") == std::string::npos);

  gufo::cli::ArgParser parser("test_serve");
  gufo::cli::RegisterTypicalAcceptanceOption(parser, &config);
  assert(!config.typical_acceptance);
  const char* explicit_off[] = {"--typical-acceptance=off"};
  assert(parser.Parse(explicit_off, &error));
  assert(!config.typical_acceptance &&
         parser.WasSupplied("--typical-acceptance"));
  const char* on[] = {"--typical-acceptance", "on"};
  assert(parser.Parse(on, &error));
  assert(config.typical_acceptance);
  const char* off[] = {"--typical-acceptance", "off"};
  assert(parser.Parse(off, &error));
  assert(!config.typical_acceptance);
  const char* invalid[] = {"--typical-acceptance", "true"};
  assert(!parser.Parse(invalid, &error));
  assert(error.find("on or off") != std::string::npos);
  const char* bare[] = {"--typical-acceptance"};
  assert(!parser.Parse(bare, &error));
  const char* alias[] = {"--no-typical-acceptance"};
  assert(!parser.Parse(alias, &error));
  assert(parser.FormatHelp().find("(default: off)") != std::string::npos);
}

// The serve loop guard: one on/off option, off by default.
void TestLoopGuardOption() {
  gufo::cli::ArgParser parser("test_serve");
  gufo::sampling::SamplingConfig config;
  gufo::cli::RegisterLoopGuardOption(parser, &config);
  assert(!config.loop_guard);
  std::string error;
  const char* on[] = {"--loop-guard", "on"};
  assert(parser.Parse(on, &error) && config.loop_guard);
  const char* off[] = {"--loop-guard=off"};
  assert(parser.Parse(off, &error) && !config.loop_guard);
  const char* invalid[] = {"--loop-guard", "yes"};
  assert(!parser.Parse(invalid, &error));
  assert(error.find("on or off") != std::string::npos);
}

// --han-scale-scope takes all or answer; all is the default.
void TestHanScaleScopeOption() {
  using gufo::sampling::HanScaleScope;
  gufo::cli::ArgParser parser("test_serve");
  gufo::sampling::SamplingConfig config;
  gufo::cli::RegisterHanScaleOption(parser, &config);
  std::string error;
  assert(config.han_scale_scope == HanScaleScope::kAll);
  const char* answer[] = {"--han-scale", "0.2", "--han-scale-scope", "answer"};
  assert(parser.Parse(answer, &error));
  assert(config.han_scale == 0.2F &&
         config.han_scale_scope == HanScaleScope::kAnswer);
  const char* all[] = {"--han-scale-scope=all"};
  assert(parser.Parse(all, &error));
  assert(config.han_scale_scope == HanScaleScope::kAll);
  const char* bad[] = {"--han-scale-scope", "thinking"};
  assert(!parser.Parse(bad, &error));
  assert(error.find("--han-scale-scope") != std::string::npos);
  assert(parser.FormatHelp().find("--han-scale-scope") != std::string::npos);
}

int main() {
  TestBasicFlagsAndOptions();
  TestListParsing();
  TestServedModelOptions();
  TestPositionals();
  TestHelpFormatting();
  TestUnexpectedPositionalsAndParserReuse();
  TestTypicalAcceptanceOption();
  TestLoopGuardOption();
  TestHanScaleScopeOption();
  std::cout << "All ArgParser tests passed.\n";
  return 0;
}
