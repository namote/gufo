// FN-C item 9b: the c03 EXL3 prefill glue the item replaces, old route
// against new, at 512 / 2,048 / 4,096 rows (c03 shapes):
//   buckets  Exl3BuildExpertBuckets (512 experts, 8 per token) with the
//            per-expert scans against the chunked counting sort. Slots,
//            inverse, offsets, descriptors must be equal.
// µs/call is the best of kReps averages over kCalls calls, old and new
// alternating. Exits nonzero on a mismatch.
//
// Build: cmake --build --preset gpu-test --target
// qwen38_flash_next_exl3_prefill_glue_bench Run:
// build/gpu-test/tests/models/qwen38_flash_next/qwen38_flash_next_exl3_prefill_glue_bench
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/models/qwen38_flash_next/kernels/rocm/exl3_moe.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace fn = gufo::models::qwen38_flash_next::rocm;

namespace {

constexpr unsigned kExperts = 512, kUsed = 8;
constexpr int kReps = 5, kCalls = 20;

void Ck(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(2);
  }
}

template<typename T>
T* Alloc(std::size_t count) {
  void* p = nullptr;
  Ck(hipMalloc(&p, count * sizeof(T)), "hipMalloc");
  return static_cast<T*>(p);
}

template<typename T>
std::vector<T> Get(const T* p, std::size_t count) {
  std::vector<T> v(count);
  Ck(hipMemcpy(v.data(), p, count * sizeof(T), hipMemcpyDeviceToHost), "get");
  return v;
}

template<typename T>
T* Put(const std::vector<T>& v) {
  T* p = Alloc<T>(v.size());
  Ck(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
     "put");
  return p;
}

// Best of kReps averages; old and new alternate within each repetition.
template<typename A, typename B>
void Time(const char* name, unsigned rows, A old_route, B new_route) {
  hipEvent_t a, b;
  Ck(hipEventCreate(&a), "event");
  Ck(hipEventCreate(&b), "event");
  float best[2] = {1e30F, 1e30F};
  for (int rep = 0; rep < kReps; ++rep) {
    for (int which = 0; which < 2; ++which) {
      Ck(hipEventRecord(a, nullptr), "record");
      for (int i = 0; i < kCalls; ++i)
        which == 0 ? old_route() : new_route();
      Ck(hipEventRecord(b, nullptr), "record");
      Ck(hipEventSynchronize(b), "sync");
      float ms = 0.0F;
      Ck(hipEventElapsedTime(&ms, a, b), "elapsed");
      best[which] = std::min(best[which], ms * 1000.0F / kCalls);
    }
  }
  std::printf("%-8s rows %5u  old %8.1f us  new %8.1f us  (%+.1f%%)\n", name,
              rows, best[0], best[1], 100.0 * (best[1] / best[0] - 1.0));
  Ck(hipEventDestroy(a), "event");
  Ck(hipEventDestroy(b), "event");
}

bool Buckets(unsigned rows) {
  const unsigned assignments = rows * kUsed;
  const unsigned capacity = std::min(assignments, kExperts + assignments / 64);
  std::vector<std::int32_t> ids(assignments);
  std::uint32_t s = 7;
  for (unsigned t = 0; t < rows; ++t)
    for (unsigned u = 0; u < kUsed; ++u) {
      // Distinct experts per token, a skewed popularity.
      s = s * 1664525U + 1013904223U;
      const unsigned base =
          (s >> 8) % 4 == 0 ? (s >> 12) % 16 : (s >> 12) % kExperts;
      ids[t * kUsed + u] =
          static_cast<std::int32_t>((base + 61 * u) % kExperts);
    }
  auto* d_ids = Put(ids);
  struct Out {
    std::uint32_t* offsets = Alloc<std::uint32_t>(kExperts + 1);
    std::int32_t* slots;
    std::int32_t* inverse;
    fn::Exl3ExpertBucket* buckets;
    std::uint32_t* count = Alloc<std::uint32_t>(1);
  } a, b;
  for (Out* o : {&a, &b}) {
    o->slots = Alloc<std::int32_t>(assignments);
    o->inverse = Alloc<std::int32_t>(assignments);
    o->buckets = Alloc<fn::Exl3ExpertBucket>(capacity);
  }
  const auto temp_bytes = fn::Exl3BucketChunkBytes(assignments, kExperts);
  auto* temp = Alloc<std::uint8_t>(temp_bytes);
  const auto build = [&](Out& o, bool chunked) {
    fn::Exl3BuildExpertBuckets(d_ids, assignments, kExperts, 64, o.offsets,
                               o.slots, o.buckets, o.count, capacity, nullptr,
                               o.inverse, chunked ? temp : nullptr,
                               chunked ? temp_bytes : 0);
  };
  build(a, false);
  build(b, true);
  Ck(hipDeviceSynchronize(), "buckets");
  const bool ok =
      Get(a.offsets, kExperts + 1) == Get(b.offsets, kExperts + 1) &&
      Get(a.slots, assignments) == Get(b.slots, assignments) &&
      Get(a.inverse, assignments) == Get(b.inverse, assignments) &&
      Get(a.count, 1) == Get(b.count, 1) &&
      std::memcmp(Get(a.buckets, capacity).data(),
                  Get(b.buckets, capacity).data(),
                  capacity * sizeof(fn::Exl3ExpertBucket)) == 0;
  std::printf("buckets  rows %5u  %s\n", rows, ok ? "equal" : "MISMATCH");
  Time("buckets", rows, [&] { build(a, false); }, [&] { build(b, true); });
  for (Out* o : {&a, &b})
    for (void* p :
         {static_cast<void*>(o->offsets), static_cast<void*>(o->slots),
          static_cast<void*>(o->inverse), static_cast<void*>(o->buckets),
          static_cast<void*>(o->count)})
      Ck(hipFree(p), "free");
  Ck(hipFree(temp), "free");
  Ck(hipFree(d_ids), "free");
  return ok;
}

}  // namespace

int main() {
  bool ok = true;
  for (unsigned rows : {512U, 2048U, 4096U}) {
    ok = Buckets(rows) && ok;
  }
  return ok ? 0 : 1;
}
