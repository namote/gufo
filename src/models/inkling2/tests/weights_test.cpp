// Binds real Inkling 2 Mini GGUFs and checks every tensor. Usage:
//   inkling2_weights_test [--equal] FILE.gguf...
// With --equal all files must hold byte-identical tensors under the
// layout-independent names (the two Unsloth layouts of one quant do). With no
// file the test skips, so it passes where no model is installed.
//   inkling2_weights_test --draft-q8 BF16_DRAFTER.gguf Q8_0_DRAFTER.gguf
// quantizes the BF16 drafter's 27 layer matrices by the load-time rule
// (QuantizeBf16ToQ8_0) and compares them with the Q8_0 drafter's bytes.
//   inkling2_weights_test --dense-q8 BF16_TARGET.gguf Q8_0_TARGET.gguf
// does the same for --inkling-dense-precision q8_0: the BF16 dense matrices
// and head that RetypeDenseToQ8_0 selects, quantized by the engine's threaded
// rule (QuantizeBf16ToQ8_0Parallel, whole tensors, timed), against the Q8_0
// file's tensors of the same names (Unsloth's UD-Q4_K_XL).

#include "src/models/inkling2/weights.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/models/inkling2/dspark_layout.hpp"
#include "src/models/inkling2/tensor_ref.hpp"

namespace {

using namespace gufo::models::inkling2;

int g_failures = 0;

#define CHECK(cond, ...)                                                    \
  do {                                                                      \
    if (!(cond)) {                                                          \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                   #cond);                                                  \
      std::fprintf(stderr, "  " __VA_ARGS__);                               \
      std::fprintf(stderr, "\n");                                           \
      ++g_failures;                                                         \
    }                                                                       \
  } while (false)

struct Loaded {
  std::string path;
  std::unique_ptr<gufo::core::GgufReader> reader;
  std::optional<Inkling2Weights> weights;
};

bool Contains(const std::string& text, const char* part) {
  return text.find(part) != std::string::npos;
}

/// Independent expectations per quant, from the artifact census.
void CheckQuant(const Loaded& f) {
  const auto& w = *f.weights;
  const bool nvfp4 = Contains(f.path, "UD-Q4_K_XL");
  const bool iq4nl = Contains(f.path, "IQ4_NL");
  const bool q8 = Contains(f.path, "Q8_0") && !iq4nl;
  for (std::uint32_t il = 0; il < 24; ++il) {
    const auto& l = w.layers[il];
    const bool tail = il >= 20;  // layers 20-23 are 8-bit in the mixed quants
    CHECK(l.is_global == (il % 6 == 5), "layer %u", il);
    CHECK(l.is_core == (il >= 6 && il < 18), "layer %u", il);
    CHECK(static_cast<bool>(l.attn_res_query) == (il != 0), "layer %u", il);
    CHECK(l.attn_res_query.ne[1] == (l.is_global && il != 0 ? 3U : 1U),
          "layer %u", il);
    CHECK(static_cast<bool>(l.attn_norm) == !l.is_global, "layer %u", il);
    CHECK(static_cast<bool>(l.attn_k_conv_proj) == l.is_global, "layer %u", il);
    CHECK(static_cast<bool>(l.msg_query[kStreamFfn]) == l.is_core, "layer %u",
          il);
    if (nvfp4) {
      const auto want = tail ? GgmlType::kQ8_0 : kNvfp4;
      CHECK(l.ffn_gate_up_exps.type == want && l.ffn_down_exps.type == want,
            "layer %u", il);
      CHECK(static_cast<bool>(l.ffn_gate_up_scale) == !tail, "layer %u", il);
      CHECK(static_cast<bool>(l.ffn_down_scale) == !tail, "layer %u", il);
    } else if (iq4nl) {
      const auto want = tail ? GgmlType::kQ8_0 : GgmlType::kIQ4_NL;
      CHECK(l.ffn_gate_up_exps.type == want && l.ffn_down_exps.type == want,
            "layer %u", il);
    } else if (q8) {
      CHECK(l.ffn_gate_up_exps.type == GgmlType::kQ8_0, "layer %u", il);
      CHECK(l.attn_q.type == GgmlType::kQ8_0, "layer %u", il);
    }
  }
  CHECK(w.token_embd.type == GgmlType::kQ8_0 || !(iq4nl || q8 || nvfp4));
}

/// NVFP4 sizes come from the extension; the reader's reserved span (up to the
/// next tensor) may exceed them only by alignment padding.
void CheckSizing(const Loaded& f) {
  std::size_t nvfp4_tensors = 0;
  std::uint64_t total = 0;
  ForEachTensor(*f.weights, [&](const std::string& name, const TensorRef& t) {
    CHECK(t.data != nullptr && t.size_bytes > 0, "%s", name.c_str());
    if (t.type == kNvfp4) {
      ++nvfp4_tensors;
      CHECK(t.size_bytes == Nvfp4Bytes(t.Elements()), "%s", name.c_str());
    }
    if (t.type == kMxfp8E4m3 || t.type == kUe8m0)
      CHECK(t.size_bytes == t.Elements(), "%s", name.c_str());
    if (const auto* info = f.reader->FindTensor(name)) {
      CHECK(info->size_bytes >= t.size_bytes &&
                info->size_bytes - t.size_bytes < 32,
            "%s: reserved %zu, sized %zu", name.c_str(), info->size_bytes,
            t.size_bytes);
      total += t.size_bytes;
    } else if (name.find(".msg_query.") == std::string::npos &&
               name.find(".loop.") == std::string::npos) {
      CHECK(false, "%s is not a tensor of the file", name.c_str());
    }
  });
  std::printf(
      "  NVFP4 tensors: %zu, sized tensor bytes: %.2f GiB of %.2f GiB file\n",
      nvfp4_tensors, static_cast<double>(total) / (1ULL << 30),
      static_cast<double>(f.reader->GetSize()) / (1ULL << 30));
  CHECK(total <= f.reader->GetSize());
}

/// Tensors that equal bytes under the common naming: the two layouts of one
/// quant.
void CheckEqual(const Loaded& a, const Loaded& b) {
  std::map<std::string, TensorRef> left;
  ForEachTensor(*a.weights,
                [&](const std::string& n, const TensorRef& t) { left[n] = t; });
  std::size_t compared = 0;
  ForEachTensor(*b.weights, [&](const std::string& n, const TensorRef& t) {
    const auto it = left.find(n);
    CHECK(it != left.end(), "%s only in %s", n.c_str(), b.path.c_str());
    if (it == left.end()) {
      return;
    }
    const auto& u = it->second;
    CHECK(u.type == t.type && u.ne == t.ne && u.size_bytes == t.size_bytes,
          "%s", n.c_str());
    CHECK(std::memcmp(u.data, t.data, t.size_bytes) == 0, "%s differs",
          n.c_str());
    left.erase(it);
    ++compared;
  });
  CHECK(left.empty(), "%zu tensors only in %s", left.size(), a.path.c_str());
  std::printf("equal: %zu tensors byte-identical across %s and %s\n", compared,
              a.path.c_str(), b.path.c_str());
}

/// The load-time Q8_0 rule on a BF16 drafter against a Q8_0 drafter.
int DraftQ8(const char* bf16_path, const char* q8_path) {
  std::string error;
  const auto a = gufo::core::GgufReader::OpenFile(bf16_path, &error);
  const auto b =
      a ? gufo::core::GgufReader::OpenFile(q8_path, &error) : nullptr;
  if (!a || !b) {
    std::fprintf(stderr, "cannot open: %s\n", error.c_str());
    return 1;
  }
  constexpr DraftSpec spec{3, 2304, 24, 8, 128, 9216, 8};
  std::uint64_t blocks = 0, diff_blocks = 0, diff_scales = 0, max_q = 0;
  for (unsigned l = 0; l < spec.layers; ++l) {
    for (const auto& m : spec.Matrices()) {
      const std::string name =
          "blk." + std::to_string(l) + "." + std::string(m.suffix);
      const auto* ta = a->FindTensor(name);
      const auto* tb = b->FindTensor(name);
      CHECK(ta && tb && ta->type == GgmlType::kBF16 &&
                tb->type == GgmlType::kQ8_0 &&
                ta->ElementCount() == m.elements &&
                tb->size_bytes >= Q8_0Bytes(m.elements),
            "%s", name.c_str());
      if (!ta || !tb || tb->type != GgmlType::kQ8_0)
        continue;
      std::vector<std::uint8_t> q(Q8_0Bytes(m.elements));
      QuantizeBf16ToQ8_0(static_cast<const std::uint16_t*>(ta->data),
                         m.elements, q.data());
      const auto* ref = static_cast<const std::uint8_t*>(tb->data);
      std::uint64_t nd = 0;
      for (std::uint64_t k = 0; k < m.elements / 32; ++k) {
        const std::uint8_t* x = q.data() + k * 34;
        const std::uint8_t* y = ref + k * 34;
        if (std::memcmp(x, y, 34) != 0) {
          ++nd;
          diff_scales += std::memcmp(x, y, 2) != 0;
          for (int j = 2; j < 34; ++j)
            max_q = std::max<std::uint64_t>(
                max_q, static_cast<std::uint64_t>(std::abs(
                           static_cast<int>(static_cast<std::int8_t>(x[j])) -
                           static_cast<std::int8_t>(y[j]))));
        }
      }
      blocks += m.elements / 32;
      diff_blocks += nd;
    }
  }
  std::printf(
      "draft q8: %llu blocks, %llu differ (%llu scales), max code diff %llu\n",
      static_cast<unsigned long long>(blocks),
      static_cast<unsigned long long>(diff_blocks),
      static_cast<unsigned long long>(diff_scales),
      static_cast<unsigned long long>(max_q));
  CHECK(diff_blocks == 0, "the load-time Q8_0 differs from %s", q8_path);
  std::puts(g_failures == 0 ? "inkling2 weights test: OK"
                            : "inkling2 weights test: FAILED");
  return g_failures == 0 ? 0 : 1;
}

/// --inkling-dense-precision q8_0 on a BF16 target against a Q8_0 target.
int DenseQ8(const char* bf16_path, const char* q8_path) {
  Loaded f[2];
  const char* paths[2] = {bf16_path, q8_path};
  for (int i = 0; i < 2; ++i) {
    std::string error;
    f[i].path = paths[i];
    f[i].reader = gufo::core::GgufReader::OpenFile(
        paths[i], &error, {.allow_unsized_tensors = true});
    if (f[i].reader)
      f[i].weights = Inkling2Weights::Bind(*f[i].reader, &error);
    if (!f[i].weights) {
      std::fprintf(stderr, "%s: %s\n", paths[i], error.c_str());
      return 1;
    }
  }
  const std::size_t retyped = RetypeDenseToQ8_0(*f[0].weights);
  CHECK(retyped == 24 * 6 + 1, "%zu matrices retyped", retyped);
  std::map<std::string, TensorRef> ref;
  ForEachDenseMatrix(*f[1].weights,
                     [&](const std::string& n, TensorRef& t) { ref[n] = t; });
  std::uint64_t blocks = 0, diff_blocks = 0, diff_scales = 0, max_q = 0,
                bf16_bytes = 0, q8_bytes = 0;
  double quant_s = 0;
  std::size_t compared = 0;
  std::vector<std::uint8_t> q;
  ForEachDenseMatrix(*f[0].weights, [&](const std::string& n, TensorRef& t) {
    if (!t.q8_from_bf16)
      return;
    const auto it = ref.find(n);
    CHECK(it != ref.end() && it->second.type == GgmlType::kQ8_0 &&
              it->second.ne == t.ne && it->second.size_bytes == t.size_bytes,
          "%s", n.c_str());
    if (it == ref.end() || it->second.type != GgmlType::kQ8_0 ||
        it->second.size_bytes != t.size_bytes)
      return;
    const std::uint64_t nb = t.Elements() / 32;
    q.resize(t.size_bytes);
    const auto start = std::chrono::steady_clock::now();
    QuantizeBf16ToQ8_0Parallel(static_cast<const std::uint16_t*>(t.data),
                               t.Elements(), q.data());
    quant_s +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    const auto* y0 = static_cast<const std::uint8_t*>(it->second.data);
    for (std::uint64_t k = 0; k < nb; ++k) {
      const std::uint8_t* x = q.data() + k * 34;
      const std::uint8_t* y = y0 + k * 34;
      if (std::memcmp(x, y, 34) == 0)
        continue;
      ++diff_blocks;
      diff_scales += std::memcmp(x, y, 2) != 0;
      for (int j = 2; j < 34; ++j)
        max_q = std::max<std::uint64_t>(
            max_q, static_cast<std::uint64_t>(std::abs(
                       static_cast<int>(static_cast<std::int8_t>(x[j])) -
                       static_cast<std::int8_t>(y[j]))));
    }
    blocks += nb;
    bf16_bytes += t.Elements() * 2;
    q8_bytes += t.size_bytes;
    ++compared;
  });
  std::printf(
      "dense q8: %zu matrices, %llu blocks, %llu differ (%llu scales), max "
      "code diff %llu\n"
      "  BF16 %.3f GiB -> Q8_0 %.3f GiB, quantized in %.2f s (%.1f GB/s of "
      "BF16, page faults included)\n",
      compared, static_cast<unsigned long long>(blocks),
      static_cast<unsigned long long>(diff_blocks),
      static_cast<unsigned long long>(diff_scales),
      static_cast<unsigned long long>(max_q),
      static_cast<double>(bf16_bytes) / (1ull << 30),
      static_cast<double>(q8_bytes) / (1ull << 30), quant_s,
      quant_s > 0 ? static_cast<double>(bf16_bytes) / quant_s / 1e9 : 0.0);
  CHECK(compared == retyped, "%zu of %zu compared", compared, retyped);
  CHECK(diff_blocks == 0, "the load-time Q8_0 differs from %s", q8_path);
  std::puts(g_failures == 0 ? "inkling2 weights test: OK"
                            : "inkling2 weights test: FAILED");
  return g_failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4 && std::string(argv[1]) == "--draft-q8")
    return DraftQ8(argv[2], argv[3]);
  if (argc == 4 && std::string(argv[1]) == "--dense-q8")
    return DenseQ8(argv[2], argv[3]);
  bool equal = false;
  std::vector<Loaded> files;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--equal") {
      equal = true;
      continue;
    }
    Loaded f;
    f.path = argv[i];
    std::string error;
    const auto start = std::chrono::steady_clock::now();
    f.reader = gufo::core::GgufReader::OpenFile(
        f.path, &error, {.allow_unsized_tensors = true});
    if (!f.reader) {
      std::fprintf(stderr, "%s: cannot open: %s\n", f.path.c_str(),
                   error.c_str());
      return 1;
    }
    std::string why;
    f.weights = Inkling2Weights::Bind(*f.reader, &why);
    const auto ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count();
    if (!f.weights) {
      std::fprintf(stderr, "%s: refused: %s\n", f.path.c_str(), why.c_str());
      return 1;
    }
    std::printf("%s (open + bind %.0f ms, %llu file tensors)\n%s",
                f.path.c_str(), ms,
                static_cast<unsigned long long>(f.reader->GetTensorCount()),
                Summarize(*f.weights).c_str());
    CheckQuant(f);
    CheckSizing(f);
    files.push_back(std::move(f));
  }
  if (files.empty()) {
    std::puts("inkling2 weights test: no files given, skipped");
    return 0;
  }
  if (equal) {
    for (std::size_t i = 1; i < files.size(); ++i) {
      CheckEqual(files[0], files[i]);
    }
  }
  std::puts(g_failures == 0 ? "inkling2 weights test: OK"
                            : "inkling2 weights test: FAILED");
  return g_failures == 0 ? 0 : 1;
}
