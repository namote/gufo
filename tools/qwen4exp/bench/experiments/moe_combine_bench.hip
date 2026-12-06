// Flash-Next EXL3 prefill MoE tail (W3): RestoreDownBuckets (scatter, FP32
// raw rows) + MoeEpilogue against the fused PrefillCombineKernel on FP16 raw
// rows (the q6-gated raw path), at 2048 tokens x 10 experts x 2560: time and
// relative L2.
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/kernels/rocm/moe/exl3.hip"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace fnr = gufo::quant::exl3;
namespace ex = gufo::quant::exl3;

namespace {
void Ck(hipError_t e) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
    std::exit(1);
  }
}
template<class T>
T* Up(const std::vector<T>& v) {
  T* p;
  Ck(hipMalloc(&p, v.size() * sizeof(T)));
  Ck(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return p;
}
float TimeIt(const auto& fn, int reps) {
  hipEvent_t a, b;
  Ck(hipEventCreate(&a));
  Ck(hipEventCreate(&b));
  for (int i = 0; i < 2; ++i)
    fn();
  Ck(hipEventRecord(a));
  for (int i = 0; i < reps; ++i)
    fn();
  Ck(hipEventRecord(b));
  Ck(hipEventSynchronize(b));
  float ms = 0;
  Ck(hipEventElapsedTime(&ms, a, b));
  return ms / float(reps);
}
}  // namespace

int main() {
  constexpr unsigned rows = 2048, used = 10, experts = 512, width = 2560;
  constexpr unsigned A = rows * used;
  std::vector<std::int32_t> ids(A), slots(A), inverse(A), exps(A);
  std::uint32_t lcg = 9;
  for (auto& v : ids) {
    lcg = lcg * 1664525U + 1013904223U;
    v = int((lcg >> 8) % experts);
  }
  std::vector<std::uint32_t> offsets(experts + 1, 0);
  for (int e : ids)
    ++offsets[e + 1];
  for (unsigned e = 0; e < experts; ++e)
    offsets[e + 1] += offsets[e];
  std::vector<std::uint32_t> next(offsets.begin(), offsets.end() - 1);
  for (unsigned a = 0; a < A; ++a) {
    const unsigned p = next[ids[a]]++;
    slots[p] = int(a);
    inverse[a] = int(p);
    exps[p] = int(a % 5) - 1;  // -1 (fallback rows), 0, 1..3
  }
  std::vector<std::uint16_t> svh(width);
  for (unsigned i = 0; i < width; ++i)
    svh[i] = __half_as_ushort(__float2half(0.75F + float(i % 97) / 400.0F));
  auto* d_svh = Up(svh);
  std::vector<ex::DeviceLinear> bank(experts);
  for (auto& l : bank) {
    l.svh = d_svh;
    l.n = width;
  }
  std::vector<float> raw(std::size_t(A) * width), w(A),
      sh(std::size_t(rows) * width), gate(rows * 3);
  for (std::size_t i = 0; i < raw.size(); ++i)
    raw[i] = float(int(i * 2654435761U % 2001) - 1000) / 37.0F;
  for (unsigned i = 0; i < A; ++i)
    w[i] = 0.05F + 0.01F * float(i % 13);
  for (std::size_t i = 0; i < sh.size(); ++i)
    sh[i] = float(int(i % 31) - 15) * 0.0125F;
  for (unsigned i = 0; i < gate.size(); ++i)
    gate[i] = float(int(i % 7) - 3) * 0.5F;
  auto* d_bank = Up(bank);
  auto* d_off = Up(offsets);
  auto* d_slots = Up(slots);
  auto* d_inv = Up(inverse);
  auto* d_ids = Up(ids);
  auto* d_exp = Up(exps);
  auto* d_raw = Up(raw);
  std::vector<std::uint16_t> raw16(raw.size());
  for (std::size_t i = 0; i < raw.size(); ++i) {
    const int e = exps[i / width];
    const float unscaled = e > 0 ? std::ldexp(raw[i], -e) : raw[i];
    raw16[i] = __half_as_ushort(__float2half(unscaled));
  }
  auto* d_raw16 = Up(raw16);
  auto* d_work = Up(raw);
  auto* d_w = Up(w);
  auto* d_sh = Up(sh);
  auto* d_g = Up(gate);
  float *d_scatter, *d_ref, *d_new;
  Ck(hipMalloc(&d_scatter, raw.size() * 4));
  Ck(hipMalloc(&d_ref, sh.size() * 4));
  Ck(hipMalloc(&d_new, sh.size() * 4));
  const auto old_path = [&] {
    Ck(hipMemcpyAsync(d_work, d_raw, raw.size() * 4, hipMemcpyDeviceToDevice));
    const ex::bucket::PackedRows packed{d_off, d_slots, experts};
    hipLaunchKernelGGL(fnr::RestoreExpertRows<ex::bucket::PackedRows>,
                       dim3(width / 128, A), dim3(32), 0, nullptr, d_bank,
                       packed, d_exp, d_work, width, d_scatter);
    gufo::models::qwen4exp::rocm::MoeEpilogue(
        d_scatter, d_w, d_sh, d_g + 1, 3, d_ref, rows, used, width, nullptr);
  };
  const auto new_path = [&] {
    const fnr::Exl3PrefillMoeRows moe{d_bank, d_ids,   d_inv, d_raw16, d_w,
                                      d_sh,   d_g + 1, 3u,    used,    width};
    hipLaunchKernelGGL((fnr::CombineRows<_Float16, true>),
                       dim3((width / 128 + 7) / 8, rows), dim3(256), 0, nullptr,
                       moe, d_new);
  };
  old_path();
  new_path();
  Ck(hipDeviceSynchronize());
  std::vector<float> a(sh.size()), b(sh.size());
  Ck(hipMemcpy(a.data(), d_ref, a.size() * 4, hipMemcpyDeviceToHost));
  Ck(hipMemcpy(b.data(), d_new, b.size() * 4, hipMemcpyDeviceToHost));
  if (const char* dump = std::getenv("FN_COMBINE_DUMP")) {
    // Fused-combine output bytes, to compare builds bit for bit.
    if (FILE* f = std::fopen(dump, "wb")) {
      std::fwrite(b.data(), 4, b.size(), f);
      std::fclose(f);
    }
  }
  // Both runs use the unrounded FP32 inner products as their model oracle.
  // The packed path stores each unscaled operand once in FP16.
  std::vector<float> restored(width), reference(width);
  double worst[2]{};
  for (unsigned t = 0; t < rows; ++t) {
    std::fill(reference.begin(), reference.end(), 0.f);
    for (unsigned slot = 0; slot < used; ++slot) {
      const unsigned assignment = t * used + slot;
      const unsigned packed = inverse[assignment];
      const int exponent = std::max(0, exps[packed]);
      for (unsigned j = 0; j < width; ++j)
        restored[j] =
            std::ldexp(raw[std::size_t(packed) * width + j], -exponent);
      ex::HadamardBlocks(std::span(restored));
      for (unsigned j = 0; j < width; ++j)
        reference[j] +=
            w[assignment] * (restored[j] * float(ex::HalfToDouble(svh[j])));
    }
    double err[2]{}, energy = 0;
    const float sigmoid = 1.f / (1.f + std::exp(-gate[t * 3 + 1]));
    for (unsigned j = 0; j < width; ++j) {
      const auto index = std::size_t(t) * width + j;
      const float expected = reference[j] + sigmoid * sh[index];
      if (!std::isfinite(a[index]) || !std::isfinite(b[index]) ||
          !std::isfinite(expected))
        throw std::runtime_error("nonfinite EXL3 combine result");
      energy += double(expected) * expected;
      const double da = double(a[index]) - expected,
                   db = double(b[index]) - expected;
      err[0] += da * da;
      err[1] += db * db;
    }
    for (unsigned i = 0; i < 2; ++i)
      worst[i] =
          std::max(worst[i], std::sqrt(err[i] / std::max(energy, 1e-30)));
  }
  std::printf(
      "MoE tail CPU F32 maximum row relative L2: FP32 %.6g, FP16 %.6g\n",
      worst[0], worst[1]);
  if (worst[0] > 1e-5 || worst[1] > 1e-3)
    throw std::runtime_error("EXL3 combine exceeds its CPU error budget");
  const float copy = TimeIt(
      [&] {
        Ck(hipMemcpyAsync(d_work, d_raw, raw.size() * 4,
                          hipMemcpyDeviceToDevice));
      },
      10);
  const float t_old = TimeIt(old_path, 10) - copy, t_new = TimeIt(new_path, 10);
  std::printf(
      "MoE tail %u tokens: FP32 restore+scatter+epilogue %.3f ms | "
      "FP16 fused combine %.3f ms\n",
      rows, t_old, t_new);
  return 0;
}
