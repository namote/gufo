// Times the prefill WMMA attention on synthetic caches and selections
// (diagnostic): one prefill chunk at several depths, sparse selections of
// 512 four-token blocks per query that neighbouring queries mostly share.
//
// attn_bench [tokens] [reps] [start positions...]
// attn_bench --masks reps FILE...
//
// A start position of 0 runs the dense causal window. A mask file replays a
// selection dumped from the model (three words: start position, tokens and
// mask words, then the rows' mask words) at its own geometry. Each line prints
// an FNV-1a hash of the output after the first call, so kernel rewrites can be
// checked for identical results.
//
// Each run also times the EXL3 prefill query pass plus attention with an
// unpacked gate copy (AttentionQueryRows unpacks the gate, the kernel reads it)
// against the current one (no copy; the kernel reads the gate halves of the
// packed projection rows); score both against CPU gated attention.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen4exp/cpu_ops.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "tests/models/qwen4exp/attention_reference.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;

using namespace gufo::tests::attention;
constexpr std::uint32_t kSelected = 512;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

template<typename T>
T* Upload(const std::vector<T>& host) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, host.size() * sizeof(T)), "hipMalloc");
  CheckHip(
      hipMemcpy(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
      "hipMemcpy");
  return static_cast<T*>(p);
}

std::vector<float> Values(std::size_t count, std::uint32_t seed, float scale) {
  std::vector<float> host(count);
  for (auto& v : host)
    v = scale * (static_cast<float>(Next(&seed) % 2001) / 1000.0F - 1.0F);
  return host;
}

std::uint64_t Hash(const float* device, std::size_t count) {
  std::vector<std::uint8_t> host(count * sizeof(float));
  CheckHip(hipMemcpy(host.data(), device, host.size(), hipMemcpyDeviceToHost),
           "hipMemcpy");
  std::uint64_t h = 1469598103934665603ULL;
  for (std::uint8_t c : host)
    h = (h ^ c) * 1099511628211ULL;
  return h;
}

}  // namespace

std::vector<std::uint32_t> ReadWords(const char* path) {
  std::FILE* file = std::fopen(path, "rb");
  if (file == nullptr)
    throw std::runtime_error(std::string("cannot open ") + path);
  std::vector<std::uint32_t> words;
  std::uint32_t word = 0;
  while (std::fread(&word, sizeof(word), 1, file) == 1)
    words.push_back(word);
  std::fclose(file);
  if (words.size() < 3 ||
      words.size() != 3 + std::size_t{words[1]} * words[2] ||
      words[2] < (words[0] + words[1] + kRatio * 32 - 1) / (kRatio * 32))
    throw std::runtime_error(std::string("malformed mask file ") + path);
  return words;
}

int main(int argc, char** argv) try {
  const bool replay = argc > 1 && std::string(argv[1]) == "--masks";
  std::uint32_t tokens = replay || argc <= 1 ? 4096 : std::atoi(argv[1]);
  const int reps = argc > 2 ? std::atoi(argv[2]) : 5;
  std::vector<std::uint32_t> starts;
  std::vector<std::vector<std::uint32_t>> replays;
  for (int i = 3; i < argc; ++i) {
    if (replay) {
      replays.push_back(ReadWords(argv[i]));
      starts.push_back(replays.back()[0]);
    } else {
      starts.push_back(static_cast<std::uint32_t>(std::atoi(argv[i])));
    }
  }
  if (starts.empty())
    starts = {0, 8192, 32768, 65536, 118000};
  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  for (std::size_t run_index = 0; run_index < starts.size(); ++run_index) {
    const std::uint32_t start_pos = starts[run_index];
    if (replay)
      tokens = replays[run_index][1];
    const std::uint32_t n_kv = start_pos + tokens;
    const std::size_t q_count = std::size_t{tokens} * kHeads * kDim;
    const std::size_t kv_count = std::size_t{n_kv} * kKvHeads * kDim;
    float* d_q = Upload(Values(q_count, 0x1234ABCDU, 4.0F));
    float* d_gate = Upload(Values(q_count, 0x0BADF00DU, 3.0F));
    std::vector<__half> kh(kv_count);
    std::vector<__half> vh(kv_count);
    {
      std::uint32_t s = 0xBADC0FFEU;
      for (std::size_t i = 0; i < kv_count; ++i) {
        kh[i] =
            __float2half(static_cast<float>(Next(&s) % 2001) / 1000.0F - 1.0F);
        vh[i] =
            __float2half(static_cast<float>(Next(&s) % 2001) / 1000.0F - 1.0F);
      }
    }
    __half* d_k = Upload(kh);
    __half* d_v = Upload(vh);
    // Sixteen-query groups share a base selection; each query swaps a fifth
    // of it, so four packed queries select a union of roughly 1.6x 512.
    const std::uint32_t blocks = (n_kv + kRatio - 1) / kRatio;
    const std::uint32_t mask_words =
        replay ? replays[run_index][2] : (blocks + 31) / 32;
    std::uint32_t* d_mask = nullptr;
    std::vector<std::uint32_t> mask;
    if (replay) {
      mask.assign(replays[run_index].begin() + 3, replays[run_index].end());
      d_mask = Upload(mask);
    } else if (start_pos != 0) {
      mask.resize(std::size_t{tokens} * mask_words);
      std::vector<std::uint32_t> base;
      std::uint32_t s = 0xDEADBEEFU;
      for (std::uint32_t t = 0; t < tokens; ++t) {
        const std::uint32_t complete = (start_pos + t + 1) / kRatio;
        if (!complete)
          continue;
        if (t % 16 == 0 || base.empty()) {
          base.clear();
          for (std::uint32_t j = 0; j < kSelected; ++j)
            base.push_back(Next(&s) % complete);
        }
        std::uint32_t* row = mask.data() + std::size_t{t} * mask_words;
        for (std::uint32_t b : base) {
          if (Next(&s) % 5 == 0)
            b = Next(&s) % complete;
          row[b / 32] |= 1U << (b % 32);
        }
      }
      d_mask = Upload(mask);
    }
    float* d_out = Upload(std::vector<float>(q_count));
    const auto run = [&] {
      if (!q::WmmaCausalAttention(d_q, d_gate, d_k, d_v, d_mask, mask_words,
                                  d_out, tokens, start_pos, kHeads, kKvHeads,
                                  kDim, kRatio, nullptr))
        throw std::runtime_error("attention rejected the geometry");
    };
    run();
    CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
    const std::uint64_t hash = Hash(d_out, q_count);
    run();
    std::vector<float> ms(reps);
    for (int i = 0; i < reps; ++i) {
      CheckHip(hipEventRecord(start, nullptr), "hipEventRecord");
      run();
      CheckHip(hipEventRecord(stop, nullptr), "hipEventRecord");
      CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
      CheckHip(hipEventElapsedTime(&ms[i], start, stop), "hipEventElapsedTime");
    }
    std::sort(ms.begin(), ms.end());
    std::printf("start %6u tokens %u %s  %8.3f ms  hash %016llx\n", start_pos,
                tokens, d_mask ? "sparse" : "dense ", ms[reps / 2],
                static_cast<unsigned long long>(hash));
    {
      // Query pass + attention, old (unpacked gate) vs new (packed gate).
      const std::uint32_t pair = 2 * kHeads * kDim;
      const auto qg = Values(std::size_t{tokens} * pair, 0x51ED5EEDU, 3.0F);
      const auto gamma = Values(kDim, 0x6A33A000U, 0.5F);
      float* d_qg = Upload(qg);
      float* d_gamma = Upload(gamma);
      std::uint32_t* d_start = nullptr;
      CheckHip(hipMalloc(&d_start, sizeof(std::uint32_t)), "hipMalloc");
      CheckHip(hipMemcpy(d_start, &start_pos, sizeof(std::uint32_t),
                         hipMemcpyHostToDevice),
               "hipMemcpy");
      float* d_out_new = Upload(std::vector<float>(q_count));
      const auto pass = [&](bool packed) {
        if (!q::AttentionQueryRows(
                d_qg, pair, d_gamma, d_q, packed ? nullptr : d_gate, tokens,
                kHeads, kDim, 64, d_start, 1.0e7F, 1.0e-6F, false, nullptr,
                nullptr, gufo::models::qwen4exp::YarnRope{}) ||
            !q::WmmaCausalAttention(
                d_q, packed ? d_qg + kDim : d_gate, d_k, d_v, d_mask,
                mask_words, packed ? d_out_new : d_out, tokens, start_pos,
                kHeads, kKvHeads, kDim, kRatio, nullptr, false, nullptr,
                nullptr, packed ? pair : 0))
          throw std::runtime_error("query pass/attention rejected");
      };
      const auto time = [&](bool packed) {
        pass(packed);
        std::vector<float> t(reps);
        for (int i = 0; i < reps; ++i) {
          CheckHip(hipEventRecord(start, nullptr), "hipEventRecord");
          pass(packed);
          CheckHip(hipEventRecord(stop, nullptr), "hipEventRecord");
          CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
          CheckHip(hipEventElapsedTime(&t[i], start, stop),
                   "hipEventElapsedTime");
        }
        std::sort(t.begin(), t.end());
        return t[reps / 2];
      };
      const float old_ms = time(false);
      const float new_ms = time(true);
      const float old_again = std::min(old_ms, time(false));
      const float new_again = std::min(new_ms, time(true));
      CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
      std::vector<float> unpacked(q_count), packed(q_count), query(kQWidth),
          gate(kQWidth);
      CheckHip(
          hipMemcpy(unpacked.data(), d_out, q_count * 4, hipMemcpyDeviceToHost),
          "unpacked output");
      CheckHip(hipMemcpy(packed.data(), d_out_new, q_count * 4,
                         hipMemcpyDeviceToHost),
               "packed output");
      double worst = 0;
      for (unsigned row = 0; row < tokens; ++row) {
        const auto a =
            std::span(unpacked).subspan(std::size_t{row} * kQWidth, kQWidth);
        const auto b =
            std::span(packed).subspan(std::size_t{row} * kQWidth, kQWidth);
        if (row && row + 1 != tokens &&
            std::equal(a.begin(), a.end(), b.begin(), [](float u, float v) {
              return std::isfinite(u) && u == v;
            }))
          continue;
        for (unsigned h = 0; h < kHeads; ++h) {
          const float* source =
              qg.data() + std::size_t{row} * pair + 2 * h * kDim;
          auto qh = std::span(query).subspan(h * kDim, kDim);
          std::copy_n(source, kDim, qh.begin());
          std::copy_n(source + kDim, kDim, gate.begin() + h * kDim);
          gufo::models::qwen4exp::cpu::RmsNorm(qh, gamma.data(), 1e-6F);
          gufo::models::qwen4exp::cpu::Rope(qh.data(), 1, kDim, 64,
                                            start_pos + row, 1e7F);
        }
        const auto exact = ReferenceAttention<double>(
            query, gate, kh, vh,
            mask.empty() ? nullptr
                         : mask.data() + std::size_t{row} * mask_words,
            mask_words, 1, start_pos + row);
        worst = std::max({worst, CpuError(exact, a), CpuError(exact, b)});
      }
      std::printf(
          "  query pass + attention: unpacked %.3f ms packed %.3f ms CPU max "
          "error %.6g\n",
          old_again, new_again, worst);
      if (!(worst < 2e-2))
        throw std::runtime_error("query pass attention exceeds CPU bound");
      for (void* p :
           {static_cast<void*>(d_qg), static_cast<void*>(d_gamma),
            static_cast<void*>(d_start), static_cast<void*>(d_out_new)})
        CheckHip(hipFree(p), "hipFree");
    }
    for (void* p : {static_cast<void*>(d_q), static_cast<void*>(d_gate),
                    static_cast<void*>(d_k), static_cast<void*>(d_v),
                    static_cast<void*>(d_mask), static_cast<void*>(d_out)})
      if (p != nullptr)
        CheckHip(hipFree(p), "hipFree");
  }
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
