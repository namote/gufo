// Routed MXFP4 decode GEMV on gfx1151: the production RoutedMxfp4Tiles
// against candidate lane layouts, at the routed decode shapes (one token,
// `used` experts drawn at random from `experts`, so weights come from DRAM:
// the stacked experts are far beyond the 32 MiB MALL).
//
//   mxfp4_routed_bench [k n experts used reps [banks]]
//
// Prints per-launch time (hipEvent over `reps` back-to-back launches, each
// with its own random tile set), GB/s over the weight bytes read, and the
// largest relative difference to the production kernel's output. With
// `banks` > 1 it instead allocates that many separate expert banks (as a
// model holds one per layer), fills them on the device and times the
// production kernel on each bank alone and on all banks in turn.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "src/kernels/rocm/moe/mxfp4.hip"

#define HIP_OK(expr)                                                   \
  do {                                                                 \
    const hipError_t e_ = (expr);                                      \
    if (e_ != hipSuccess) {                                            \
      std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__,           \
                   hipGetErrorString(e_));                             \
      std::exit(1);                                                    \
    }                                                                  \
  } while (0)

using gufo::hip::moe::Mxfp4Tiles;
using gufo::hip::moe::RouteTile;

namespace {

__global__ void FillBytes(std::uint32_t* w, std::size_t words,
                          std::uint32_t seed) {
  for (std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
       i < words; i += std::size_t(gridDim.x) * blockDim.x) {
    std::uint32_t h = std::uint32_t(i) * 2654435761U ^ seed;
    h ^= h >> 15;
    w[i] = (h * 2246822519U) & 0x7e7e7e7eU;  // finite E8M0 scale bytes
  }
}

// One block per tile: one word every `stride` bytes of the tile's expert.
__global__ void TouchExperts(const std::uint8_t* w, const RouteTile* tiles,
                             std::size_t expert_bytes, std::size_t stride,
                             std::uint32_t* sink) {
  const auto* base = w + tiles[blockIdx.x].expert * expert_bytes;
  std::uint32_t acc = 0;
  for (std::size_t o = threadIdx.x * stride; o < expert_bytes;
       o += blockDim.x * stride)
    acc ^= *reinterpret_cast<const std::uint32_t*>(base + o);
  if (acc == 0x9e3779b9U)
    *sink = acc;
}

// Production kernel on `banks` separate banks (as a model holds one per
// layer): one bank, the banks in turn, and the banks in turn with the next
// launch's experts touched ahead on a side stream.
int Banks(unsigned k, unsigned n, unsigned experts, unsigned used,
          unsigned reps, unsigned banks, std::mt19937& rng) {
  const std::size_t bytes =
      std::size_t(experts) * n * gufo::quant::Mxfp4RowBytes(k);
  std::vector<std::uint8_t*> w(banks);
  for (unsigned b = 0; b < banks; ++b) {
    HIP_OK(hipMalloc(&w[b], bytes));
    FillBytes<<<1024, 256>>>(reinterpret_cast<std::uint32_t*>(w[b]),
                             bytes / 4, b * 977U + 1);
  }
  HIP_OK(hipDeviceSynchronize());
  std::vector<float> hx(std::size_t(used) * k);
  for (auto& v : hx) v = std::uniform_real_distribution<float>(-1, 1)(rng);
  float *x, *y;
  HIP_OK(hipMalloc(&x, hx.size() * 4));
  HIP_OK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
  HIP_OK(hipMalloc(&y, std::size_t(used) * n * 4));
  // Tile sets: `used` random experts, or `used` consecutive experts from a
  // random first one (one contiguous range, as a dense projection reads).
  std::vector<RouteTile> ht(std::size_t(reps) * used * 2);
  for (unsigned r = 0; r < reps; ++r) {
    std::vector<unsigned> pick;
    while (pick.size() < used) {
      const unsigned e = rng() % experts;
      if (std::find(pick.begin(), pick.end(), e) == pick.end())
        pick.push_back(e);
    }
    const unsigned first = rng() % (experts - used + 1);
    for (unsigned i = 0; i < used; ++i) {
      RouteTile t{};
      t.count = 1;
      t.slots[0] = i;
      t.expert = pick[i];
      ht[std::size_t(r) * used + i] = t;
      t.expert = first + i;
      ht[(std::size_t(reps) + r) * used + i] = t;
    }
  }
  RouteTile* tiles;
  HIP_OK(hipMalloc(&tiles, ht.size() * sizeof(RouteTile)));
  HIP_OK(hipMemcpy(tiles, ht.data(), ht.size() * sizeof(RouteTile),
                   hipMemcpyHostToDevice));
  std::uint32_t* count;
  HIP_OK(hipMalloc(&count, 4));
  HIP_OK(hipMemcpy(count, &used, 4, hipMemcpyHostToDevice));
  std::uint32_t* sink;
  HIP_OK(hipMalloc(&sink, 4));
  hipEvent_t a, b;
  HIP_OK(hipEventCreate(&a));
  HIP_OK(hipEventCreate(&b));
  hipStream_t side;
  HIP_OK(hipStreamCreateWithFlags(&side, hipStreamNonBlocking));
  std::vector<hipEvent_t> started(reps);
  for (auto& e : started)
    HIP_OK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
  const std::size_t expert_bytes = std::size_t(n) * gufo::quant::Mxfp4RowBytes(k);
  const auto set = [&](unsigned r, bool contiguous) {
    return tiles + (std::size_t(contiguous ? reps : 0) + r) * used;
  };
  const auto launch = [&](const std::uint8_t* bank, const RouteTile* t) {
    gufo::hip::moe::RoutedMxfp4Tiles(bank, x, k, 1, {t, count, used, 1}, y, n,
                                     n, k, experts, 0.F, nullptr);
  };
  const auto time = [&](auto&& body) {
    float ms = 0;
    for (int pass = 0; pass < 2; ++pass) {
      HIP_OK(hipEventRecord(a));
      body();
      HIP_OK(hipEventRecord(b));
      HIP_OK(hipEventSynchronize(b));
      HIP_OK(hipEventElapsedTime(&ms, a, b));
    }
    return 1e3 * ms / reps;
  };
  const double mb = double(used) * n * gufo::quant::Mxfp4RowBytes(k) / 1e6;
  std::printf("k %u n %u experts %u used %u banks %u: %.2f MB per launch\n",
              k, n, experts, used, banks, mb);
  for (const bool contiguous : {false, true}) {
    const double alone = time([&] {
      for (unsigned r = 0; r < reps; ++r) launch(w[0], set(r, contiguous));
    });
    const double turn = time([&] {
      for (unsigned r = 0; r < reps; ++r)
        launch(w[r % banks], set(r, contiguous));
    });
    // Touch ahead: while launch r runs, a side-stream block reads one word
    // per `stride` bytes of launch r + 1's experts (address translation
    // and the first lines), never waited on by the main stream.
    for (const std::size_t stride : {std::size_t(65536), std::size_t(4096)}) {
      const double touched = time([&] {
        for (unsigned r = 0; r < reps; ++r) {
          HIP_OK(hipEventRecord(started[r], nullptr));
          launch(w[r % banks], set(r, contiguous));
          if (r + 1 < reps) {
            HIP_OK(hipStreamWaitEvent(side, started[r], 0));
            TouchExperts<<<used, 256, 0, side>>>(
                w[(r + 1) % banks], set(r + 1, contiguous), expert_bytes,
                stride, sink);
          }
        }
      });
      std::printf("%s experts: one bank %.1f us; banks in turn %.1f us; in "
                  "turn, next launch touched every %zu bytes %.1f us\n",
                  contiguous ? "consecutive" : "random", alone, turn, stride,
                  touched);
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const unsigned k = argc > 1 ? std::atoi(argv[1]) : 768;
  const unsigned n = argc > 2 ? std::atoi(argv[2]) : 4096;
  const unsigned experts = argc > 3 ? std::atoi(argv[3]) : 512;
  const unsigned used = argc > 4 ? std::atoi(argv[4]) : 10;
  const unsigned reps = argc > 5 ? std::atoi(argv[5]) : 200;
  const unsigned banks = argc > 6 ? std::atoi(argv[6]) : 1;
  const std::size_t row_bytes = gufo::quant::Mxfp4RowBytes(k);
  if (!row_bytes || k % 256 || !used || used > experts) {
    std::fprintf(stderr, "k must be a multiple of 256, 0 < used <= experts\n");
    return 1;
  }
  const std::size_t bytes = std::size_t(experts) * n * row_bytes;
  std::mt19937 rng(7);
  if (banks > 1)
    return Banks(k, n, experts, used, reps, banks, rng);
  std::vector<std::uint8_t> host(bytes);
  for (std::size_t r = 0; r < std::size_t(experts) * n; ++r) {
    auto* row = host.data() + r * row_bytes;
    for (unsigned i = 0; i < k / 2; ++i) row[i] = rng();
    for (unsigned i = 0; i < k / 32; ++i) row[k / 2 + i] = 120 + rng() % 8;
    const float s = 0.01F;
    std::memcpy(row + k / 2 + k / 32, &s, 4);
    std::memset(row + k / 2 + k / 32 + 4, 0, 4);
  }
  std::uint8_t* w;
  HIP_OK(hipMalloc(&w, bytes));
  HIP_OK(hipMemcpy(w, host.data(), bytes, hipMemcpyHostToDevice));
  host.clear();
  host.shrink_to_fit();
  std::vector<float> hx(std::size_t(used) * k);
  for (auto& v : hx) v = std::uniform_real_distribution<float>(-1, 1)(rng);
  float *x, *y, *y_ref;
  HIP_OK(hipMalloc(&x, hx.size() * 4));
  HIP_OK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
  HIP_OK(hipMalloc(&y, std::size_t(used) * n * 4));
  HIP_OK(hipMalloc(&y_ref, std::size_t(used) * n * 4));
  // reps tile sets of `used` distinct experts, one assignment each.
  std::vector<RouteTile> ht(std::size_t(reps) * used);
  for (unsigned r = 0; r < reps; ++r) {
    std::vector<unsigned> pick;
    while (pick.size() < used) {
      const unsigned e = rng() % experts;
      if (std::find(pick.begin(), pick.end(), e) == pick.end())
        pick.push_back(e);
    }
    for (unsigned i = 0; i < used; ++i) {
      RouteTile t{};
      t.expert = pick[i];
      t.count = 1;
      t.slots[0] = i;
      ht[std::size_t(r) * used + i] = t;
    }
  }
  RouteTile* tiles;
  HIP_OK(hipMalloc(&tiles, ht.size() * sizeof(RouteTile)));
  HIP_OK(hipMemcpy(tiles, ht.data(), ht.size() * sizeof(RouteTile),
                   hipMemcpyHostToDevice));
  std::uint32_t* count;
  HIP_OK(hipMalloc(&count, 4));
  HIP_OK(hipMemcpy(count, &used, 4, hipMemcpyHostToDevice));
  hipEvent_t a, b;
  HIP_OK(hipEventCreate(&a));
  HIP_OK(hipEventCreate(&b));
  std::vector<float> ref(std::size_t(used) * n), got(ref.size());
  // x is per assignment here (input_divisor 1); slots are 0..used-1.
  const auto run = [&](const char* name, unsigned tile_rows, auto&& launch) {
    // Correctness on the first tile set.
    HIP_OK(hipMemset(y, 0, got.size() * 4));
    launch(Mxfp4Tiles{tiles, count, used, tile_rows});
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(got.data(), y, got.size() * 4, hipMemcpyDeviceToHost));
    double worst = 0;
    for (std::size_t i = 0; i < got.size(); ++i)
      worst = std::max(worst, std::fabs(double(got[i]) - ref[i]) /
                                  (std::fabs(double(ref[i])) + 1e-3));
    for (int pass = 0; pass < 2; ++pass) {
      HIP_OK(hipEventRecord(a));
      for (unsigned r = 0; r < reps; ++r)
        launch(Mxfp4Tiles{tiles + std::size_t(r) * used, count, used,
                          tile_rows});
      HIP_OK(hipEventRecord(b));
      HIP_OK(hipEventSynchronize(b));
    }
    float ms;
    HIP_OK(hipEventElapsedTime(&ms, a, b));
    const double us = 1e3 * ms / reps;
    const double gbs = double(used) * n * row_bytes / (us * 1e3);
    std::printf("%-28s %7.1f us %6.1f GB/s  rel %.2e\n", name, us, gbs, worst);
  };
  // Reference output: production kernel with one-assignment tiles.
  gufo::hip::moe::RoutedMxfp4Tiles(w, x, k, 1, {tiles, count, used, 1}, y_ref,
                                   n, n, k, experts, 0.F, nullptr);
  HIP_OK(hipDeviceSynchronize());
  HIP_OK(hipMemcpy(ref.data(), y_ref, ref.size() * 4, hipMemcpyDeviceToHost));
  std::printf("k %u n %u experts %u used %u: %.2f MB per launch\n", k, n,
              experts, used, double(used) * n * row_bytes / 1e6);
  for (unsigned tr : {8u, 1u}) {
    char name[64];
    std::snprintf(name, sizeof name, "production tile_rows %u", tr);
    run(name, tr, [&](Mxfp4Tiles t) {
      gufo::hip::moe::RoutedMxfp4Tiles(w, x, k, 1, t, y, n, n, k, experts, 0.F,
                                       nullptr);
    });
  }
  // Rows per wave, one-assignment tiles.
  const auto rows = [&]<unsigned Rows>() {
    char name[64];
    std::snprintf(name, sizeof name, "Tokens 1 Rows %u", Rows);
    run(name, 1, [&](Mxfp4Tiles t) {
      const dim3 grid((n + gufo::hip::moe::kWaves * Rows - 1) /
                          (gufo::hip::moe::kWaves * Rows),
                      used);
      gufo::hip::moe::RoutedMxfp4TileKernel<1, Rows>
          <<<grid, gufo::hip::moe::kWaves * 32>>>(w, x, k, 1, t, y, n, n, k,
                                                  experts, 0.F);
    });
  };
  rows.template operator()<1>();
  rows.template operator()<2>();
  rows.template operator()<4>();
  rows.template operator()<8>();
  return 0;
}
