// Runs the Mistral 5 device executor over a token-id sequence and writes the
// same dumps as mistral5_reference_probe (F32 logits, vocab floats per
// position; F32 readout hidden, dim floats per position; back to back), so
// the two compare position by position. GPU only; not part of any suite.
//
//   mistral5_device_probe --model DIR (--tokens 1,2,3 | --tokens-file F)
//       [--rows N] [--decode-from P] [--prompt-len P] [--top N]
//       [--dump-logits F] [--dump-hidden F] [--context C]
//       [--kv-cache-type TYPE] [--nibbles low|high] [--mtp] [--dump-mtp-logits
//       F]
//
// --rows N runs the tokens in passes of N rows (1, 5, 16, ...: one decode
// row or a prompt chunk); --decode-from P runs tokens [P..] one row per pass
// after the chunked prefix, so decode follows prefill as in serving.
// --mtp also runs the MTP module at depth 1 after each pass: token i+1 with
// the hidden of the pass's last row i (the earlier rows store only their MTP
// cache rows), and prints the reference probe's " | mtp" field and summary
// for those positions; with --rows 1 that is every position, as the
// reference probe prints. --dump-mtp-logits writes those positions' depth-1
// logits (vocab floats each) back to back.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/text/storage.hpp"
#include "src/models/mistral5/runtime/executor.hpp"
#include "tests/models/mistral5/probe_common.hpp"

namespace rt = gufo::models::mistral5::runtime;
using namespace gufo::tests::mistral5;

namespace {

[[noreturn]] void Usage(const std::string& problem) {
  std::cerr << "mistral5_device_probe: " << problem
            << "\nusage: mistral5_device_probe --model DIR (--tokens 1,2,3 | "
               "--tokens-file F) [--rows N (0: the load's default)] "
               "[--decode-from P] [--prompt-len "
               "P] [--top N] [--dump-logits F] [--dump-hidden F] [--context "
               "C] [--kv-cache-type TYPE] [--nibbles low|high] [--mtp] "
               "[--dump-mtp-logits F] "
               "[--last-logits]\n"
               "--last-logits: a pass returns only its last row's logits (the "
               "serving shape); NLL then covers pass-final rows only\n";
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
  std::string model, logits_path, hidden_path, mtp_path;
  bool mtp = false, last_logits = false;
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
    } else if (arg == "--kv-cache-type") {
      const auto type = gufo::cli::ParseKvCacheType(value());
      if (!type || *type == gufo::cli::KvCacheType::kKvarnK4V2)
        Usage("expected FP16 or symmetric KVarN storage");
      options.kvarn_bits = gufo::cli::SymmetricKvBits(type);
    } else if (arg == "--last-logits") {
      last_logits = true;
    } else if (arg == "--mtp") {
      mtp = true;
    } else if (arg == "--dump-mtp-logits") {
      mtp_path = value();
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
  if (!decode_from || decode_from > tokens.size())
    decode_from = static_cast<std::uint32_t>(tokens.size());
  try {
    if (!options.context)
      options.context = static_cast<std::uint32_t>(tokens.size());
    options.chunk_rows = rows;  // zero: the load's default pass width
    options.all_row_logits = !last_logits;
    if (mtp) {
      // One draft: the MTP module and its cache; a verification pass of two
      // rows must fit the chunk.
      options.draft_tokens = 1;
      // The reference's depth-1 logits cover the whole head.
      options.draft_vocab = 0;
      options.chunk_rows = rows ? std::max<std::uint32_t>(rows, 2) : 0;
    }
    const auto loaded = rt::LoadDeviceModel(model, options);
    if (!rows || rows > rt::ChunkRowsOf(*loaded))
      rows = rt::ChunkRowsOf(*loaded);
    const auto& config = rt::ConfigOf(*loaded);
    hipStream_t stream{};
    if (hipStreamCreate(&stream) != hipSuccess)
      throw std::runtime_error("cannot create a stream");
    rt::Session session(loaded, stream);
    std::printf("chunk rows %u, session device bytes %zu, KVarN bits %d\n",
                rt::ChunkRowsOf(*loaded), rt::Session::DeviceBytes(*loaded),
                rt::KvarnBitsOf(*loaded));
    std::ofstream logits_out, hidden_out, mtp_out;
    if (!mtp_path.empty())
      mtp_out.open(mtp_path, std::ios::binary);
    if (!logits_path.empty())
      logits_out.open(logits_path, std::ios::binary);
    if (!hidden_path.empty())
      hidden_out.open(hidden_path, std::ios::binary);

    std::vector<float> logits, hidden, mtp_logits(mtp ? config.vocab : 0);
    double nll = 0.0, mtp_nll = 0.0;
    std::size_t scored = 0, mtp_scored = 0, mtp_hits = 0;
    for (std::size_t first = 0; first < tokens.size();) {
      const std::size_t n =
          first < decode_from ? std::min<std::size_t>(rows, decode_from - first)
                              : 1;
      const std::size_t out_rows = last_logits ? 1 : n;
      logits.resize(out_rows * config.vocab);
      hidden.resize(n * config.hidden);
      const auto start = std::chrono::steady_clock::now();
      session.Forward(std::span(tokens).subspan(first, n),
                      {.all_rows = !last_logits,
                       .logits = logits.data(),
                       .hidden = last_logits ? nullptr : hidden.data()});
      const std::chrono::duration<double> took =
          std::chrono::steady_clock::now() - start;
      // Depth 1 of the pass's last row, as the reference's MtpStep.
      const std::size_t last = first + n - 1;
      const bool drafted = mtp && last + 2 < tokens.size();
      if (drafted) {
        session.Draft(tokens[last + 1], mtp_logits);
        Dump(mtp_out, mtp_logits);
      }
      for (std::size_t r = n - out_rows; r < n; ++r) {
        const std::size_t i = first + r;
        const std::size_t o = r - (n - out_rows);
        const std::vector<float> row(logits.begin() + o * config.vocab,
                                     logits.begin() + (o + 1) * config.vocab);
        Dump(logits_out, row);
        if (!last_logits)
          Dump(hidden_out,
               std::span(hidden).subspan(r * config.hidden, config.hidden));
        std::vector<std::int32_t> order(row.size());
        std::iota(order.begin(), order.end(), 0);
        const auto k = std::min(top, order.size());
        std::partial_sort(
            order.begin(), order.begin() + k, order.end(),
            [&](std::int32_t a, std::int32_t b) { return row[a] > row[b]; });
        std::printf("pos %zu token %d (pass %zu rows %.5f s) top:", i,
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
        if (drafted && i == last) {
          const double loss = Nll(mtp_logits, tokens[i + 2]);
          std::printf(" | mtp %d nll %.4f", Argmax(mtp_logits), loss);
          mtp_nll += loss;
          ++mtp_scored;
          mtp_hits += Argmax(mtp_logits) == tokens[i + 2] ? 1 : 0;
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
    if (mtp_scored)
      std::printf("mtp depth 1: %zu tokens, mean nll %.6f, top-1 %zu/%zu\n",
                  mtp_scored, mtp_nll / static_cast<double>(mtp_scored),
                  mtp_hits, mtp_scored);
  } catch (const std::exception& e) {
    std::cerr << "mistral5_device_probe: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
