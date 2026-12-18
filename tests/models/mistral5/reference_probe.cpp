// Runs the Mistral 5 F32 reference over a token-id sequence and prints, per
// position, the top logits and the NLL of the next given token, then the
// mean NLL of the continuation. Token ids only (no tokenizer).
//
//   mistral5_reference_probe --model DIR (--tokens 1,2,3 | --tokens-file F)
//       [--prompt-len P] [--top 5] [--dump-logits F] [--dump-hidden F]
//       [--mtp] [--nibbles low|high] [--bf16-weights] [--mxfp8-activations]
//       [--f32-read-mix] [--bf16-streams] [--fp8-kv] [--threads N]
//
// The continuation is tokens[P..]; its NLL sums -log p(tokens[i+1]) over
// positions i >= P - 1 (P defaults to 1: every token after the first).
// --dump-logits writes each position's F32 logits (vocab floats) back to
// back; --dump-hidden each position's final post-norm hidden (dim floats).
// --mtp also runs the MTP module at depth 1 (token i+1 with hidden i) and
// reports its NLL of token i+2.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/mistral5/reference.hpp"

namespace m5 = gufo::models::mistral5;

namespace {

[[noreturn]] void Usage(const std::string& problem) {
  std::cerr << "mistral5_reference_probe: " << problem
            << "\nusage: mistral5_reference_probe --model DIR (--tokens "
               "1,2,3 | --tokens-file F) [--prompt-len P] [--top N] "
               "[--dump-logits F] [--dump-hidden F] [--mtp] [--nibbles "
               "low|high] [--bf16-weights] [--mxfp8-activations] "
               "[--f32-read-mix] [--bf16-streams] [--fp8-kv] [--threads N]\n";
  std::exit(2);
}

std::vector<std::int32_t> ParseTokens(std::string text) {
  std::replace(text.begin(), text.end(), ',', ' ');
  std::istringstream in(text);
  std::vector<std::int32_t> out;
  std::string word;
  while (in >> word) {
    std::size_t used = 0;
    long value = 0;
    try {
      value = std::stol(word, &used);
    } catch (const std::exception&) {
      used = 0;
    }
    if (used != word.size() || value < 0 || value > INT32_MAX)
      Usage("bad token id \"" + word + "\"");
    out.push_back(static_cast<std::int32_t>(value));
  }
  return out;
}

// -log softmax(logits)[target], in double.
double Nll(const std::vector<float>& logits, std::int32_t target) {
  const float top = *std::max_element(logits.begin(), logits.end());
  double sum = 0.0;
  for (const float l : logits)
    sum += std::exp(static_cast<double>(l) - top);
  return std::log(sum) - (static_cast<double>(logits[target]) - top);
}

std::int32_t Argmax(const std::vector<float>& logits) {
  return static_cast<std::int32_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
}

void Dump(std::ofstream& out, std::span<const float> values) {
  if (out.is_open())
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size_bytes()));
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, logits_path, hidden_path;
  std::vector<std::int32_t> tokens;
  std::size_t prompt_len = 1, top = 5;
  bool mtp = false;
  m5::ReferenceOptions options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc)
        Usage(arg + " needs a value");
      return argv[++i];
    };
    if (arg == "--model") {
      model = value();
    } else if (arg == "--tokens") {
      tokens = ParseTokens(value());
    } else if (arg == "--tokens-file") {
      std::ifstream in(value());
      if (!in)
        Usage("cannot read the tokens file");
      std::stringstream text;
      text << in.rdbuf();
      tokens = ParseTokens(text.str());
    } else if (arg == "--prompt-len") {
      prompt_len = std::stoul(value());
    } else if (arg == "--top") {
      top = std::stoul(value());
    } else if (arg == "--dump-logits") {
      logits_path = value();
    } else if (arg == "--dump-hidden") {
      hidden_path = value();
    } else if (arg == "--mtp") {
      mtp = true;
    } else if (arg == "--nibbles") {
      const auto order = value();
      if (order != "low" && order != "high")
        Usage("--nibbles takes low or high");
      options.nibbles = order == "low" ? m5::cpu::NibbleOrder::kLowFirst
                                       : m5::cpu::NibbleOrder::kHighFirst;
    } else if (arg == "--bf16-weights") {
      options.mxfp8_weights = false;
    } else if (arg == "--mxfp8-activations") {
      options.mxfp8_activations = true;
    } else if (arg == "--f32-read-mix") {
      options.bf16_read_mix = false;
    } else if (arg == "--fp8-kv") {
      options.fp8_kv_cache = true;
    } else if (arg == "--bf16-streams") {
      options.bf16_streams = true;
    } else if (arg == "--threads") {
      options.threads = static_cast<unsigned>(std::stoul(value()));
    } else {
      Usage("unknown option " + arg);
    }
  }
  if (model.empty() || tokens.empty())
    Usage("--model and a token sequence are required");
  if (prompt_len < 1 || prompt_len > tokens.size())
    Usage("--prompt-len must lie in [1, token count]");

  try {
    const auto weights = m5::CheckpointWeights::Open(model);
    const auto& config = weights->config;
    for (const auto t : tokens)
      if (static_cast<std::uint32_t>(t) >= config.vocab)
        Usage("token id " + std::to_string(t) + " outside the vocabulary");
    m5::Reference reference(*weights, options);
    std::ofstream logits_out, hidden_out;
    if (!logits_path.empty())
      logits_out.open(logits_path, std::ios::binary);
    if (!hidden_path.empty())
      hidden_out.open(hidden_path, std::ios::binary);

    std::vector<float> logits(config.vocab), mtp_logits(config.vocab),
        h_out(config.hidden);
    double nll = 0.0, mtp_nll = 0.0;
    std::size_t scored = 0, mtp_scored = 0, mtp_hits = 0;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const auto start = std::chrono::steady_clock::now();
      reference.Step(tokens[i], logits);
      const std::chrono::duration<double> took =
          std::chrono::steady_clock::now() - start;
      Dump(logits_out, logits);
      Dump(hidden_out, reference.Hidden());

      std::vector<std::int32_t> order(logits.size());
      std::iota(order.begin(), order.end(), 0);
      const auto n = std::min(top, order.size());
      std::partial_sort(order.begin(), order.begin() + n, order.end(),
                        [&](std::int32_t a, std::int32_t b) {
                          return logits[a] > logits[b];
                        });
      std::printf("pos %zu token %d (%.2f s) top:", i, tokens[i], took.count());
      for (std::size_t k = 0; k < n; ++k)
        std::printf(" %d:%.4f", order[k], logits[order[k]]);
      if (i + 1 < tokens.size()) {
        const double loss = Nll(logits, tokens[i + 1]);
        std::printf(" | next %d nll %.4f", tokens[i + 1], loss);
        if (i + 1 >= prompt_len) {
          nll += loss;
          ++scored;
        }
      }
      if (mtp && i + 2 < tokens.size()) {
        const std::vector<float> h(reference.Hidden().begin(),
                                   reference.Hidden().end());
        reference.MtpStep(tokens[i + 1], h, mtp_logits, h_out);
        const double loss = Nll(mtp_logits, tokens[i + 2]);
        std::printf(" | mtp %d nll %.4f", Argmax(mtp_logits), loss);
        mtp_nll += loss;
        ++mtp_scored;
        mtp_hits += Argmax(mtp_logits) == tokens[i + 2] ? 1 : 0;
      }
      std::printf("\n");
      std::fflush(stdout);
    }
    if (scored)
      std::printf("continuation: %zu tokens, mean nll %.6f, ppl %.4f\n", scored,
                  nll / static_cast<double>(scored),
                  std::exp(nll / static_cast<double>(scored)));
    if (mtp_scored)
      std::printf("mtp depth 1: %zu tokens, mean nll %.6f, top-1 %zu/%zu\n",
                  mtp_scored, mtp_nll / static_cast<double>(mtp_scored),
                  mtp_hits, mtp_scored);
  } catch (const std::exception& e) {
    std::cerr << "mistral5_reference_probe: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
