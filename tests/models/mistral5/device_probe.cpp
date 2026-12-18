// Runs the Mistral 5 device executor over a token-id sequence and writes the
// same dumps as mistral5_reference_probe (F32 logits, vocab floats per
// position; F32 readout hidden, dim floats per position; back to back), so
// the two compare position by position. GPU only; not part of any suite.
//
//   mistral5_device_probe --model DIR (--tokens 1,2,3 | --tokens-file F)
//       [--rows N] [--decode-from P] [--prompt-len P] [--top N]
//       [--dump-logits F] [--dump-hidden F] [--context C]
//       [--nibbles low|high]
//
// --rows N runs the tokens in passes of N rows (1, 5, 16, ...: one decode
// row or a prompt chunk); --decode-from P runs tokens [P..] one row per pass
// after the chunked prefix, so decode follows prefill as in serving.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/mistral5/runtime/executor.hpp"
#include "tests/models/mistral5/probe_common.hpp"

namespace rt = gufo::models::mistral5::runtime;
using namespace gufo::tests::mistral5;

namespace {

[[noreturn]] void Usage(const std::string& problem) {
  std::cerr << "mistral5_device_probe: " << problem
            << "\nusage: mistral5_device_probe --model DIR (--tokens 1,2,3 | "
               "--tokens-file F) [--rows N] [--decode-from P] [--prompt-len "
               "P] [--top N] [--dump-logits F] [--dump-hidden F] [--context "
               "C] [--nibbles low|high]\n";
  std::exit(2);
}

std::uint32_t Count(const std::string& text) {
  std::size_t used = 0;
  unsigned long value = 0;
  try {
    value = std::stoul(text, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used != text.size() || value > UINT32_MAX)
    Usage("bad count \"" + text + "\"");
  return static_cast<std::uint32_t>(value);
}

}  // namespace

int main(int argc, char** argv) {
  std::string model, logits_path, hidden_path;
  std::vector<std::int32_t> tokens;
  std::size_t prompt_len = 1, top = 5;
  std::uint32_t rows = 1, decode_from = 0;
  rt::LoadOptions options;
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
      tokens = ParseTokens(value(), Usage);
    } else if (arg == "--tokens-file") {
      std::ifstream in(value());
      if (!in)
        Usage("cannot read the tokens file");
      std::stringstream text;
      text << in.rdbuf();
      tokens = ParseTokens(text.str(), Usage);
    } else if (arg == "--rows") {
      rows = Count(value());
    } else if (arg == "--decode-from") {
      decode_from = Count(value());
    } else if (arg == "--prompt-len") {
      prompt_len = Count(value());
    } else if (arg == "--top") {
      top = Count(value());
    } else if (arg == "--dump-logits") {
      logits_path = value();
    } else if (arg == "--dump-hidden") {
      hidden_path = value();
    } else if (arg == "--context") {
      options.context = Count(value());
    } else if (arg == "--nibbles") {
      const auto v = value();
      if (v != "low" && v != "high")
        Usage("--nibbles takes low or high");
      options.nibbles = v == "low" ? gufo::quant::Mxfp4Nibbles::kLowEven
                                   : gufo::quant::Mxfp4Nibbles::kHighEven;
    } else {
      Usage("unknown option " + arg);
    }
  }
  if (model.empty() || tokens.empty())
    Usage("--model and a token sequence are required");
  if (prompt_len < 1 || prompt_len > tokens.size())
    Usage("--prompt-len must lie in [1, token count]");
  if (rows < 1)
    Usage("--rows must be positive");
  if (!decode_from || decode_from > tokens.size())
    decode_from = static_cast<std::uint32_t>(tokens.size());
  try {
    if (!options.context)
      options.context = static_cast<std::uint32_t>(tokens.size());
    options.chunk_rows = rows;
    options.all_row_logits = true;
    const auto loaded = rt::LoadDeviceModel(model, options);
    const auto& config = rt::ConfigOf(*loaded);
    hipStream_t stream{};
    if (hipStreamCreate(&stream) != hipSuccess)
      throw std::runtime_error("cannot create a stream");
    rt::Session session(loaded, stream);
    std::ofstream logits_out, hidden_out;
    if (!logits_path.empty())
      logits_out.open(logits_path, std::ios::binary);
    if (!hidden_path.empty())
      hidden_out.open(hidden_path, std::ios::binary);

    std::vector<float> logits, hidden;
    double nll = 0.0;
    std::size_t scored = 0;
    for (std::size_t first = 0; first < tokens.size();) {
      const std::size_t n =
          first < decode_from ? std::min<std::size_t>(rows, decode_from - first)
                              : 1;
      logits.resize(n * config.vocab);
      hidden.resize(n * config.hidden);
      const auto start = std::chrono::steady_clock::now();
      session.Forward(
          std::span(tokens).subspan(first, n),
          {.all_rows = true, .logits = logits.data(), .hidden = hidden.data()});
      const std::chrono::duration<double> took =
          std::chrono::steady_clock::now() - start;
      for (std::size_t r = 0; r < n; ++r) {
        const std::size_t i = first + r;
        const std::vector<float> row(logits.begin() + r * config.vocab,
                                     logits.begin() + (r + 1) * config.vocab);
        Dump(logits_out, row);
        Dump(hidden_out,
             std::span(hidden).subspan(r * config.hidden, config.hidden));
        std::vector<std::int32_t> order(row.size());
        std::iota(order.begin(), order.end(), 0);
        const auto k = std::min(top, order.size());
        std::partial_sort(
            order.begin(), order.begin() + k, order.end(),
            [&](std::int32_t a, std::int32_t b) { return row[a] > row[b]; });
        std::printf("pos %zu token %d (pass %zu rows %.3f s) top:", i,
                    tokens[i], n, took.count());
        for (std::size_t j = 0; j < k; ++j)
          std::printf(" %d:%.4f", order[j], row[order[j]]);
        if (i + 1 < tokens.size()) {
          const double loss = Nll(row, tokens[i + 1]);
          std::printf(" | next %d nll %.4f", tokens[i + 1], loss);
          if (i + 1 >= prompt_len) {
            nll += loss;
            ++scored;
          }
        }
        std::printf("\n");
      }
      std::fflush(stdout);
      first += n;
    }
    if (scored)
      std::printf("continuation: %zu tokens, mean nll %.6f, ppl %.4f\n", scored,
                  nll / static_cast<double>(scored),
                  std::exp(nll / static_cast<double>(scored)));
  } catch (const std::exception& e) {
    std::cerr << "mistral5_device_probe: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
