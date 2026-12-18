// Routed MXFP4 prefill expert GEMMs on gfx1151: the production
// ProjectHalfTiles (F16 WMMA over expert buckets) at a prompt pass's shapes.
// Each token routes to `used` distinct experts drawn at random (uniform, or
// skewed toward low expert ids with `skew` > 0), buckets are built by the
// production BuildBuckets, and the up projection (squared ReLU, F16 out)
// and the down projection (F16 out) are timed back to back.
//
//   mxfp4_prefill_bench [rows hidden inter experts used reps skew height]
//
// `height` 0 takes the production HalfTileRows.
//
// Prints us per launch (hipEvent over `reps` launches), GB/s over the
// expert weight bytes the buckets touch (each bucket reads its expert's
// matrix once), and the largest error of sampled rows against an F64 host
// reference over the resident values (relative to the row's largest |y|).
#ifndef ENGINE_ENABLE_HIP
#define ENGINE_ENABLE_HIP 1
#endif
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "src/kernels/rocm/moe/group.hip"
#include "src/kernels/rocm/moe/half.hip"

#define HIP_OK(expr)                                                   \
  do {                                                                 \
    const hipError_t e_ = (expr);                                      \
    if (e_ != hipSuccess) {                                            \
      std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__,           \
                   hipGetErrorString(e_));                             \
      std::exit(1);                                                    \
    }                                                                  \
  } while (0)

namespace moe = gufo::hip::moe;
using gufo::core::GgmlType;

namespace {
std::vector<std::uint8_t> RandomRows(std::mt19937& rng, std::size_t rows,
                                     unsigned k) {
  const std::size_t row_bytes = gufo::quant::Mxfp4RowBytes(k);
  std::vector<std::uint8_t> host(rows * row_bytes);
  for (std::size_t r = 0; r < rows; ++r) {
    auto* row = host.data() + r * row_bytes;
    for (unsigned i = 0; i < k / 2; ++i) row[i] = rng();
    for (unsigned i = 0; i < k / 32; ++i) row[k / 2 + i] = 120 + rng() % 8;
    const float s = 0.01F;
    std::memcpy(row + k / 2 + k / 32, &s, 4);
    std::memset(row + k / 2 + k / 32 + 4, 0, 4);
  }
  return host;
}

float Half(std::uint16_t h) {
  return float(__builtin_bit_cast(_Float16, h));
}
}  // namespace

int main(int argc, char** argv) {
  const unsigned rows = argc > 1 ? std::atoi(argv[1]) : 2048;
  const unsigned hidden = argc > 2 ? std::atoi(argv[2]) : 768;
  const unsigned inter = argc > 3 ? std::atoi(argv[3]) : 4096;
  const unsigned experts = argc > 4 ? std::atoi(argv[4]) : 512;
  const unsigned used = argc > 5 ? std::atoi(argv[5]) : 10;
  const unsigned reps = argc > 6 ? std::atoi(argv[6]) : 20;
  const double skew = argc > 7 ? std::atof(argv[7]) : 0.0;
  const float clamp = 10.F;
  const unsigned pairs = rows * used;
  std::mt19937 rng(7);

  // Routing: `used` distinct experts per token.
  std::vector<double> weight(experts);
  for (unsigned e = 0; e < experts; ++e) weight[e] = std::pow(e + 1.0, -skew);
  std::vector<int> ids(pairs);
  for (unsigned t = 0; t < rows; ++t) {
    std::vector<double> w = weight;
    for (unsigned s = 0; s < used; ++s) {
      std::discrete_distribution<int> pick(w.begin(), w.end());
      const int e = pick(rng);
      ids[t * used + s] = e;
      w[e] = 0;
    }
  }
  std::vector<unsigned> load(experts);
  for (int e : ids) ++load[e];

  const auto up_host = RandomRows(rng, std::size_t(experts) * inter, hidden);
  const auto down_host = RandomRows(rng, std::size_t(experts) * hidden, inter);
  std::vector<_Float16> x_host(std::size_t(rows) * hidden);
  std::normal_distribution<float> normal(0.F, 1.F);
  for (auto& v : x_host) v = _Float16(normal(rng));

  void *up, *down;
  _Float16 *x, *act, *y;
  int *d_ids, *slots, *tokens;
  unsigned *bounds, *bucket_count;
  moe::Bucket* buckets;
  const unsigned height = argc > 8 && std::atoi(argv[8])
                              ? std::atoi(argv[8])
                              : moe::HalfTileRows(pairs, experts, false);
  const unsigned capacity = moe::BucketCapacity(pairs, experts, height);
  HIP_OK(hipMalloc(&up, up_host.size()));
  HIP_OK(hipMalloc(&down, down_host.size()));
  HIP_OK(hipMalloc(&x, x_host.size() * 2));
  HIP_OK(hipMalloc(&act, std::size_t(pairs) * inter * 2));
  HIP_OK(hipMalloc(&y, std::size_t(pairs) * hidden * 2));
  HIP_OK(hipMalloc(&d_ids, pairs * 4));
  HIP_OK(hipMalloc(&slots, pairs * 4));
  HIP_OK(hipMalloc(&tokens, pairs * 4));
  HIP_OK(hipMalloc(&bounds, (experts + 1) * 4));
  HIP_OK(hipMalloc(&bucket_count, 4));
  HIP_OK(hipMalloc(&buckets, capacity * sizeof(moe::Bucket)));
  HIP_OK(hipMemcpy(up, up_host.data(), up_host.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(down, down_host.data(), down_host.size(),
                   hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(x, x_host.data(), x_host.size() * 2, hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(d_ids, ids.data(), pairs * 4, hipMemcpyHostToDevice));
  HIP_OK(moe::BuildBuckets(d_ids, pairs, experts, height, bounds, slots,
                           {.tiles = buckets, .size = bucket_count,
                            .capacity = capacity},
                           nullptr, nullptr, nullptr, 0, false, used, tokens));
  HIP_OK(hipDeviceSynchronize());
  unsigned n_buckets = 0;
  HIP_OK(hipMemcpy(&n_buckets, bucket_count, 4, hipMemcpyDeviceToHost));

  const moe::HalfTiles up_map{nullptr,  reinterpret_cast<int*>(bounds),
                              tokens,   slots,
                              capacity, height,
                              buckets,  bucket_count};
  const moe::HalfTiles down_map{nullptr,  reinterpret_cast<int*>(bounds),
                                slots,    slots,
                                capacity, height,
                                buckets,  bucket_count};
  const auto run_up = [&] {
    if (!moe::ProjectHalfTiles(GgmlType::kMXFP4, up, nullptr,
                               reinterpret_cast<__half*>(x), up_map,
                               moe::HalfActivation::SquaredRelu(clamp),
                               nullptr, reinterpret_cast<__half*>(act), inter,
                               hidden, nullptr)) {
      std::fprintf(stderr, "up rejected\n");
      std::exit(1);
    }
  };
  const auto run_down = [&] {
    if (!moe::ProjectHalfTiles(GgmlType::kMXFP4, down, nullptr,
                               reinterpret_cast<__half*>(act), down_map, {},
                               nullptr, reinterpret_cast<__half*>(y), hidden,
                               inter, nullptr)) {
      std::fprintf(stderr, "down rejected\n");
      std::exit(1);
    }
  };
  run_up();
  run_down();
  HIP_OK(hipDeviceSynchronize());

  // Bytes: every bucket reads its expert's whole matrix.
  std::vector<moe::Bucket> host_buckets(n_buckets);
  HIP_OK(hipMemcpy(host_buckets.data(), buckets,
                   n_buckets * sizeof(moe::Bucket), hipMemcpyDeviceToHost));
  const double up_bytes = double(n_buckets) * inter *
                          gufo::quant::Mxfp4RowBytes(hidden);
  const double down_bytes = double(n_buckets) * hidden *
                            gufo::quant::Mxfp4RowBytes(inter);
  unsigned active = 0, max_load = 0;
  for (unsigned l : load) active += l != 0, max_load = std::max(max_load, l);

  hipEvent_t start, stop;
  HIP_OK(hipEventCreate(&start));
  HIP_OK(hipEventCreate(&stop));
  float up_ms = 0, down_ms = 0;
  for (int pass = 0; pass < 2; ++pass) {
    HIP_OK(hipEventRecord(start));
    for (unsigned r = 0; r < reps; ++r) run_up();
    HIP_OK(hipEventRecord(stop));
    HIP_OK(hipEventSynchronize(stop));
    HIP_OK(hipEventElapsedTime(&up_ms, start, stop));
    HIP_OK(hipEventRecord(start));
    for (unsigned r = 0; r < reps; ++r) run_down();
    HIP_OK(hipEventRecord(stop));
    HIP_OK(hipEventSynchronize(stop));
    HIP_OK(hipEventElapsedTime(&down_ms, start, stop));
  }
  const double up_us = up_ms * 1e3 / reps, down_us = down_ms * 1e3 / reps;

  // Host reference over sampled pairs, F64 over the resident values; the
  // down reference takes the device's F16 activations as input.
  std::vector<std::uint16_t> act_host(std::size_t(pairs) * inter),
      y_host(std::size_t(pairs) * hidden);
  HIP_OK(hipMemcpy(act_host.data(), act, act_host.size() * 2,
                   hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(y_host.data(), y, y_host.size() * 2, hipMemcpyDeviceToHost));
  const auto up_row = gufo::quant::Mxfp4RowBytes(hidden);
  const auto down_row = gufo::quant::Mxfp4RowBytes(inter);
  double up_err = 0, down_err = 0;
  for (unsigned sample = 0; sample < 48; ++sample) {
    const unsigned p = (sample * 2654435761u) % pairs, t = p / used;
    const int e = ids[p];
    double peak = 0, worst = 0;
    std::vector<double> ref(inter);
    for (unsigned n = 0; n < inter; ++n) {
      const auto* row = up_host.data() + (std::size_t(e) * inter + n) * up_row;
      double sum = 0;
      for (unsigned i = 0; i < hidden; ++i)
        sum += double(gufo::quant::Mxfp4ResidentValue(row, hidden, i)) *
               double(x_host[std::size_t(t) * hidden + i]);
      ref[n] = gufo::hip::activation::ClampedSquaredRelu(float(sum), clamp);
      peak = std::max(peak, std::abs(ref[n]));
    }
    for (unsigned n = 0; n < inter; ++n)
      worst = std::max(
          worst, std::abs(Half(act_host[std::size_t(p) * inter + n]) - ref[n]));
    up_err = std::max(up_err, worst / std::max(peak, 1e-30));
    peak = worst = 0;
    std::vector<double> out(hidden);
    for (unsigned n = 0; n < hidden; ++n) {
      const auto* row =
          down_host.data() + (std::size_t(e) * hidden + n) * down_row;
      double sum = 0;
      for (unsigned i = 0; i < inter; ++i)
        sum += double(gufo::quant::Mxfp4ResidentValue(row, inter, i)) *
               double(Half(act_host[std::size_t(p) * inter + i]));
      out[n] = sum;
      peak = std::max(peak, std::abs(sum));
    }
    for (unsigned n = 0; n < hidden; ++n)
      worst = std::max(
          worst, std::abs(Half(y_host[std::size_t(p) * hidden + n]) - out[n]));
    down_err = std::max(down_err, worst / std::max(peak, 1e-30));
  }
  std::printf(
      "rows %u pairs %u experts %u (active %u, max load %u) height %u "
      "buckets %u\n",
      rows, pairs, experts, active, max_load, height, n_buckets);
  std::printf("up   %ux%u: %8.1f us  %6.1f GB/s  err %.2e\n", hidden, inter,
              up_us, up_bytes / up_us / 1e3, up_err);
  std::printf("down %ux%u: %8.1f us  %6.1f GB/s  err %.2e\n", inter, hidden,
              down_us, down_bytes / down_us / 1e3, down_err);
  return 0;
}
