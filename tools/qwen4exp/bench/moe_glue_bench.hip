// Flash-Next EXL3 prefill MoE glue: the gate/up rotation (RotateGateUpTokens)
// and down-input preparation (RestoreActivateScaleBuckets) with plain stores,
// as a compile-time store policy against the production kernels, which
// store their FP16 slabs with streaming (non-temporal) stores. Each is timed
// alone and followed by the routed bucket GEMMs that read its output (gate
// and up, or down), since the store policy mainly moves cost between the
// producer and its consumer. c03 shapes: 512 experts, top-10, hidden 2560,
// expert FF 640, K4 gate/up/down banks, 2,048 and 4,096 token chunks with a
// skewed routing. µs/call is the best of kReps averages over kCalls calls.
// Both storage policies are checked against scalar F32 rotation and SwiGLU.
// Results: docs/GFX1151-KNOWHOW.md, "Flash-Next B6".
//
// Build (CMake, links the production library):
//   cmake --build --preset gpu-test --target qwen4exp_moe_glue_bench
// Run:
//   build/gpu-test/tests/models/qwen4exp/qwen4exp_moe_glue_bench
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/core/quant/exl3/device.hpp"
#include "src/core/quant/exl3/prefill_gemm.hpp"
#include "src/kernels/rocm/gemm/prefill_fp16.hpp"
#include "src/kernels/rocm/moe/exl3_activation.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/runtime/device_model.hpp"
#include "tools/qwen4exp/bench/exl3_glue_reference.hpp"

namespace ex = gufo::quant::exl3;
namespace fn = gufo::models::qwen4exp::rocm;

namespace {

constexpr unsigned kExperts = 512, kUsed = 10, kHidden = 2560, kFf = 640;
constexpr unsigned kTileRows = 64;
constexpr int kCalls = 8;
constexpr int kReps = 5;

void Ck(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

std::uint32_t Next(std::uint32_t* s) {
  *s ^= *s << 13;
  *s ^= *s >> 17;
  *s ^= *s << 5;
  return *s;
}

template<class T>
T* Upload(const std::vector<T>& h) {
  T* d = nullptr;
  Ck(hipMalloc(&d, h.size() * sizeof(T)), "malloc");
  Ck(hipMemcpy(d, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice),
     "upload");
  return d;
}

template<class T>
T* Alloc(std::size_t count) {
  T* d = nullptr;
  Ck(hipMalloc(&d, count * sizeof(T)), "malloc");
  Ck(hipMemset(d, 0, count * sizeof(T)), "memset");
  return d;
}

template<class T>
std::vector<T> Download(const T* d, std::size_t count) {
  std::vector<T> h(count);
  Ck(hipMemcpy(h.data(), d, count * sizeof(T), hipMemcpyDeviceToHost),
     "download");
  return h;
}

std::uint16_t Half(float v) {
  _Float16 h = static_cast<_Float16>(v);
  std::uint16_t bits;
  std::memcpy(&bits, &h, 2);
  return bits;
}

// One expert linear: random trellis words, suh/svh near +-1.
ex::DeviceLinear Linear(unsigned k, unsigned n, std::uint32_t seed) {
  const ex::BitRate rate{4, false};
  std::vector<std::uint16_t> trellis(std::size_t{k / 16} * (n / 16) *
                                     rate.TileWords());
  for (auto& w : trellis)
    w = static_cast<std::uint16_t>(Next(&seed));
  std::vector<std::uint16_t> suh(k), svh(n);
  for (auto& v : suh)
    v = Half((Next(&seed) & 1 ? -1.0F : 1.0F) *
             (0.75F + 0.5F * static_cast<float>(Next(&seed) % 1024) / 1024));
  for (auto& v : svh)
    v = Half((Next(&seed) & 1 ? -1.0F : 1.0F) * 0.05F);
  return {Upload(trellis),    Upload(suh), Upload(svh), k, n, rate,
          ex::Codebook::kMul1};
}

template<class F>
double TimeUs(hipStream_t stream, F&& body) {
  hipEvent_t a, b;
  Ck(hipEventCreate(&a), "event");
  Ck(hipEventCreate(&b), "event");
  body();
  Ck(hipStreamSynchronize(stream), "warm");
  float best = 1e30F;
  for (int r = 0; r < kReps; ++r) {
    Ck(hipEventRecord(a, stream), "record");
    for (int c = 0; c < kCalls; ++c)
      body();
    Ck(hipEventRecord(b, stream), "record");
    Ck(hipEventSynchronize(b), "sync");
    float ms = 0;
    Ck(hipEventElapsedTime(&ms, a, b), "elapsed");
    best = std::min(best, ms);
  }
  Ck(hipEventDestroy(a), "destroy");
  Ck(hipEventDestroy(b), "destroy");
  return 1e3 * best / kCalls;
}

// Old and new alternate (old, new, new, old) against clock drift; the best
// of each is kept.
template<class Old, class New>
void Compare(hipStream_t stream, const char* what, Old&& old_body,
             New&& new_body) {
  double old_us = TimeUs(stream, old_body);
  double new_us = TimeUs(stream, new_body);
  new_us = std::min(new_us, TimeUs(stream, new_body));
  old_us = std::min(old_us, TimeUs(stream, old_body));
  std::printf("  %-40s old %9.1f  new %9.1f  (%+.1f%%)\n", what, old_us, new_us,
              100.0 * (new_us - old_us) / old_us);
}

}  // namespace

int main() {
  hipStream_t stream;
  Ck(hipStreamCreate(&stream), "stream");
  std::vector<ex::DeviceLinear> gate(kExperts), up(kExperts), down(kExperts);
  for (unsigned e = 0; e < kExperts; ++e) {
    gate[e] = Linear(kHidden, kFf, 0x1000U + e);
    up[e] = Linear(kHidden, kFf, 0x2000U + e);
    down[e] = Linear(kFf, kHidden, 0x3000U + e);
  }
  const auto* d_gate = Upload(gate);
  const auto* d_up = Upload(up);
  const auto* d_down = Upload(down);
  const ex::BitRate rate{4, false};
  for (const unsigned rows : {2048U, 4096U}) {
    const unsigned assignments = rows * kUsed;
    // Skewed top-10: distinct experts per token, low ids favoured.
    std::uint32_t seed = 0x5EED0000U + rows;
    std::vector<std::int32_t> ids(assignments);
    for (unsigned t = 0; t < rows; ++t) {
      for (unsigned s = 0; s < kUsed; ++s) {
        for (;;) {
          const float u = static_cast<float>(Next(&seed) % 65536) / 65536.0F;
          const auto e = static_cast<std::int32_t>(u * u * kExperts);
          bool fresh = true;
          for (unsigned p = 0; p < s; ++p)
            fresh = fresh && ids[t * kUsed + p] != e;
          if (fresh) {
            ids[t * kUsed + s] = e;
            break;
          }
        }
      }
    }
    std::vector<float> x(std::size_t{rows} * kHidden);
    for (auto& v : x)
      v = (static_cast<float>(Next(&seed) % 4096) - 2048.0F) / 1024.0F;
    const auto* d_ids = Upload(ids);
    const auto* d_x = Upload(x);
    const unsigned max_buckets =
        std::min(assignments, kExperts + assignments / kTileRows);
    auto* offsets = Alloc<std::uint32_t>(kExperts + 1);
    auto* slots = Alloc<std::int32_t>(assignments);
    auto* inverse = Alloc<std::int32_t>(assignments);
    auto* buckets = Alloc<fn::Exl3ExpertBucket>(max_buckets);
    auto* bucket_count = Alloc<std::uint32_t>(1);
    fn::Exl3BuildExpertBuckets(d_ids, assignments, kExperts, kTileRows, offsets,
                               slots, buckets, bucket_count, max_buckets,
                               stream, inverse);
    const std::size_t in_count = std::size_t{assignments} * kHidden;
    const std::size_t ff_count = std::size_t{assignments} * kFf;
    auto* old_gin = Alloc<std::uint16_t>(in_count);
    auto* old_uin = Alloc<std::uint16_t>(in_count);
    auto* new_gin = Alloc<std::uint16_t>(in_count);
    auto* new_uin = Alloc<std::uint16_t>(in_count);
    auto* gate_y = Alloc<std::uint16_t>(ff_count);
    auto* up_y = Alloc<std::uint16_t>(ff_count);
    auto* old_down_in = Alloc<std::uint16_t>(ff_count);
    auto* new_down_in = Alloc<std::uint16_t>(ff_count);
    auto* old_exp = Alloc<std::int32_t>(assignments);
    auto* new_exp = Alloc<std::int32_t>(assignments);
    auto* down_out = Alloc<std::uint16_t>(in_count);

    const auto old_rotate = [&] {
      hipLaunchKernelGGL((ex::bucket::RotateGateUpTokens<false>),
                         dim3((kHidden / 128 + 7) / 8, rows), dim3(256), 0,
                         stream, d_gate, d_up, d_x, old_gin, old_uin, d_ids,
                         inverse, kHidden, kUsed);
      Ck(hipGetLastError(), "old rotation");
    };
    const auto new_rotate = [&] {
      fn::Exl3RotateGateUpTokens(d_gate, d_up, d_x, new_gin, new_uin, d_ids,
                                 inverse, rows, kHidden, kUsed, stream);
    };
    const auto gate_up = [&](const std::uint16_t* gin,
                             const std::uint16_t* uin) {
      gufo::hip::LaunchExl3PrefillBucketInnerHalf(
          d_gate, buckets, bucket_count, max_buckets, kTileRows, gin, gate_y,
          kHidden, kFf, rate, ex::Codebook::kMul1, nullptr, stream);
      gufo::hip::LaunchExl3PrefillBucketInnerHalf(
          d_up, buckets, bucket_count, max_buckets, kTileRows, uin, up_y,
          kHidden, kFf, rate, ex::Codebook::kMul1, nullptr, stream);
    };
    const auto old_restore = [&] {
      const ex::bucket::PackedRows packed{offsets, nullptr, kExperts};
      hipLaunchKernelGGL((ex::bucket::ActivateExpertRows<true, false>),
                         dim3(assignments), dim3(32 * (kFf / 128)), 0, stream,
                         d_gate, d_up, d_down, packed,
                         reinterpret_cast<const _Float16*>(gate_y),
                         reinterpret_cast<const _Float16*>(up_y), old_down_in,
                         old_exp, kFf, nullptr);
      Ck(hipGetLastError(), "old restore");
    };
    const auto new_restore = [&] {
      fn::Exl3RestoreActivateScale(d_gate, d_up, d_down, offsets, kExperts,
                                   gate_y, up_y, new_down_in, new_exp,
                                   assignments, kFf, stream);
    };
    const auto down_gemm = [&](const std::uint16_t* in, const std::int32_t* e) {
      gufo::hip::LaunchExl3PrefillBucketInnerHalf(
          d_down, buckets, bucket_count, max_buckets, kTileRows, in, down_out,
          kFf, kHidden, rate, ex::Codebook::kMul1, e, stream);
    };

    // Complete both producers before downloading their outputs.
    old_rotate();
    new_rotate();
    gate_up(new_gin, new_uin);
    old_restore();
    new_restore();
    Ck(hipStreamSynchronize(stream), "complete EXL3 glue");
    const gufo::bench::exl3::GlueReference oracle(ids, kExperts, kUsed);
    oracle.Rotation(gate, x, kHidden, old_gin, new_gin);
    oracle.Rotation(up, x, kHidden, old_uin, new_uin);
    oracle.Activation(gate, up, down, kFf, gate_y, up_y, old_down_in,
                      new_down_in, old_exp, new_exp);
    const auto exponents = Download(new_exp, assignments);
    const auto scaled = std::count_if(exponents.begin(), exponents.end(),
                                      [](std::int32_t e) { return e > 0; });
    std::printf(
        "rows %u (%u assignments, %u bucket slots, %ld scaled down rows)\n",
        rows, assignments, max_buckets, static_cast<long>(scaled));
    Compare(stream, "gate/up rotation", old_rotate, new_rotate);
    Compare(
        stream, "rotation + gate/up GEMMs",
        [&] {
          old_rotate();
          gate_up(old_gin, old_uin);
        },
        [&] {
          new_rotate();
          gate_up(new_gin, new_uin);
        });
    Compare(stream, "restore/activate/scale", old_restore, new_restore);
    Compare(
        stream, "restore + down GEMM",
        [&] {
          old_restore();
          down_gemm(old_down_in, old_exp);
        },
        [&] {
          new_restore();
          down_gemm(new_down_in, new_exp);
        });
    const std::vector<const void*> owned{
        old_gin,     old_uin,     new_gin, new_uin,      gate_y,   up_y,
        old_down_in, new_down_in, old_exp, new_exp,      down_out, offsets,
        slots,       inverse,     buckets, bucket_count, d_ids,    d_x};
    for (const void* p : owned)
      Ck(hipFree(const_cast<void*>(p)), "free");
  }
  return 0;
}
