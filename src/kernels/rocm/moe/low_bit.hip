#include <algorithm>
#include <stdexcept>

#include "src/kernels/rocm/moe/activation.hpp"
#include "src/kernels/rocm/moe/combine.hpp"
#include "src/kernels/rocm/moe/dispatch.hpp"
#include "src/kernels/rocm/moe/half_product.hpp"
#include "src/kernels/rocm/moe/low_bit.hpp"
#include "src/kernels/rocm/moe/nv_weight.hpp"
#include "src/kernels/rocm/recurrent/residual_conv.hpp"
#include "src/kernels/rocm/w8a8/residual_gemv.hpp"

namespace gufo::hip::moe {
namespace {
namespace q8 = ::gufo::hip::w8a8;

struct NvTileWeights : NvWeight {
  __device__ q8::ResidualBlock operator()(const uint8_t* row,
                                          unsigned b) const {
    q8::ResidualBlock block;
#pragma unroll
    for (unsigned h = 0; h < 2; h++) {
      int8_t values[16];
      Strip(row, 2 * b + h, values, block.scale[h]);
      __builtin_memcpy(&block.codes[h], values, 16);
    }
    return block;
  }
  __device__ ::gufo::hip::moe::HalfFragment operator()(const void* base,
                                                       unsigned channels,
                                                       unsigned col, unsigned k,
                                                       unsigned b, unsigned h,
                                                       unsigned p) const {
    const auto* row = static_cast<const uint8_t*>(base) +
                      (size_t(p) * channels + col) * RowBytes(k);
    int8_t values[16];
    float scale;
    Strip(row, b * 2 + h, values, scale);
    ::gufo::hip::moe::HalfFragment v;
#pragma unroll
    for (unsigned i = 0; i < 16; ++i)
      v[i] = _Float16(float(values[i]) * scale);
    return v;
  }
};
template<bool Gate>
struct ExpertTile {
  static constexpr unsigned kProducts = Gate ? 2 : 1;
  const uint8_t* weights;
  size_t bank_bytes;
  unsigned rows, tokens, input;
  const int* pairs;
  unsigned first, c0, channels, used;
  float scale, beta, linear_beta;
  const float* route;
  float* out;
  __device__ unsigned Pair(unsigned t) const {
    return pairs ? pairs[first + t] : first + t;
  }
  __device__ unsigned InputToken(unsigned t) const {
    return Gate ? Pair(t) / used : Pair(t);
  }
  __device__ const uint8_t* Weights(unsigned bank) const {
    return weights + bank * bank_bytes;
  }
  __device__ void Store(unsigned t, unsigned c, float g, float u) const {
    out[size_t(Pair(t)) * channels + c0 + c] =
        Situ(g * scale, u * scale, beta, linear_beta);
  }
  __device__ void Store(unsigned t, unsigned c, float v) const {
    const auto p = Pair(t);
    out[size_t(p) * channels + c0 + c] = (route[p] * scale) * v;
  }
};
template<bool Gate, bool Grouped>
struct ExpertTiles {
  const uint8_t* weights;
  const float* scales;
  const int* ids;
  CompactRows groups;
  const float* route;
  float* out;
  unsigned channels, used, experts, ids_stride;
  size_t row_bytes;
  float beta, linear_beta;
  __device__ ExpertTile<Gate> operator()(unsigned block) const {
    const unsigned tiles = (channels + 15) / 16, a = block / tiles,
                   c = (block % tiles) * 16;
    if constexpr (Grouped)
      if (a >= unsigned(*groups.nd))
        return {};
    const unsigned e =
        Grouped ? groups.ue[a] : ids[size_t(a / used) * ids_stride + a % used];
    if (e >= experts)
      return {};
    const size_t bank_bytes = channels * row_bytes;
    return {weights + size_t(e) * ExpertTile<Gate>::kProducts * bank_bytes +
                c * row_bytes,
            bank_bytes,
            min(16u, channels - c),
            Grouped ? unsigned(groups.un[a]) : 1u,
            0,
            Grouped ? groups.sorted : nullptr,
            Grouped ? unsigned(groups.ub[a]) : a,
            c,
            channels,
            used,
            scales ? scales[e] : 1.f,
            beta,
            linear_beta,
            route,
            out};
  }
};
template<bool Gate>
struct HalfOutput {
  static constexpr unsigned kProducts = Gate ? 2 : 1;
  void* out;
  unsigned channels;
  PackedRows rows;
  const float* scales;
  float beta, linear_beta;
  __device__ void Store(int e, unsigned row, unsigned c, float gate,
                        float up) const {
    const float scale = scales ? scales[e] : 1.f;
    static_cast<_Float16*>(out)[size_t(row) * channels + c] =
        _Float16(Situ(gate * scale, up * scale, beta, linear_beta));
  }
  __device__ void Store(int e, unsigned row, unsigned c, float value) const {
    const float scale = scales ? scales[e] : 1.f;
    static_cast<float*>(out)[size_t(rows.pairs[row]) * channels + c] =
        (rows.weights[row] * scale) * value;
  }
};
__global__ void ActivatePairs(const float* gu, float* out, unsigned cols,
                              size_t n, float beta, float linear_beta) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const size_t first = 2 * (i / cols) * cols + i % cols;
    out[i] = Situ(gu[first], gu[first + cols], beta, linear_beta);
  }
}
__device__ float CombinedInput(const float* pairs, const float* state,
                               int64_t row, unsigned c, unsigned channels,
                               unsigned used) {
  if (row < 0)
    return state[size_t(c) * 3 + (row + 3)];
  float sum[1];
  CombineRow<1>(pairs + size_t(row) * used * channels + c, nullptr, used,
                channels, sum);
  return sum[0];
}
__global__ void ConvolvePairs(const float* pairs, const float* state,
                              const float* taps, float* cur, unsigned tokens,
                              unsigned channels, unsigned used, float scale) {
  const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels)
    return;
  const unsigned first = blockIdx.y * 16;
  float hist[3];
  for (int j = 0; j < 3; ++j)
    hist[j] =
        CombinedInput(pairs, state, int64_t(first) + j - 3, c, channels, used);
  for (unsigned t = first; t < min(tokens, first + 16); ++t) {
    const float x = CombinedInput(pairs, state, t, c, channels, used);
    float conv = 0;
    for (unsigned j = 0; j < 3; ++j)
      conv += hist[j] * taps[size_t(c) * 4 + j];
    conv += x * taps[size_t(c) * 4 + 3];
    cur[size_t(t) * channels + c] += scale * (x + conv);
    hist[0] = hist[1];
    hist[1] = hist[2];
    hist[2] = x;
  }
}
__global__ void CaptureHistory(const float* pairs, const float* old,
                               float* state, unsigned tokens, unsigned channels,
                               unsigned used) {
  const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < channels)
    recurrent::KeepHistory(
        [&](int r) { return CombinedInput(pairs, old, r, c, channels, used); },
        old ? old + size_t(c) * 3 : nullptr, state + size_t(c) * 3, tokens);
}
}  // namespace
void ResidualExperts(hipStream_t s, LowBit fmt, bool gate, const void* w,
                     const float* scales, Rows layout, CompactRows groups,
                     const float* route, float* y, unsigned channels,
                     unsigned k, const float* x, float beta, float lb) {
  if (!layout.pairs || !channels)
    return;
  if (!k || k % (fmt == LowBit::NVFP4 ? 64 : 32) || (!groups.nd && !layout.ids))
    throw std::invalid_argument("invalid expert projection shape");
  layout.input_divisor = gate ? layout.used : 1;
  if (!Dispatch(layout, channels, k, [&](const Rows& map) {
        if (map.ldy != channels || map.ldx != k)
          return false;
        auto run = [&]<bool Gate, bool Grouped>(auto load) {
          ExpertTiles<Gate, Grouped> tiles{static_cast<const uint8_t*>(w),
                                           scales,
                                           map.ids,
                                           groups,
                                           route,
                                           y,
                                           channels,
                                           map.used,
                                           map.experts,
                                           map.ids_stride,
                                           load.RowBytes(k),
                                           beta,
                                           lb};
          const unsigned jobs =
              Grouped ? std::min(map.experts, map.pairs) : map.pairs;
          const unsigned blocks = jobs * ((channels + 15) / 16);
          if constexpr (Grouped)
            q8::ResidualGemv<4><<<blocks, 256, 0, s>>>(
                tiles,
                q8::PackedResidualInput{static_cast<const uint8_t*>(groups.qx)},
                k, load);
          else
            q8::ResidualGemv<1><<<blocks, 256, 0, s>>>(
                tiles, q8::RawResidualInput{x, unsigned(map.ldx)}, k, load);
        };
        auto project = [&](auto load) {
          if (gate) {
            if (!groups.nd)
              run.template operator()<true, false>(load);
            else
              run.template operator()<true, true>(load);
          } else {
            if (!groups.nd)
              run.template operator()<false, false>(load);
            else
              run.template operator()<false, true>(load);
          }
        };
        if (fmt == LowBit::NVFP4)
          project(NvTileWeights{});
        else
          project(q8::ResidualQ8Weights{});
        return true;
      }))
    throw std::invalid_argument("invalid residual expert rows");
}
void HalfExperts(hipStream_t s, LowBit fmt, bool gate, const void* w,
                 const float* scales, const void* input, void* output,
                 PackedRows rows, Rows layout, unsigned max_items,
                 unsigned channels, unsigned k, float beta, float lb) {
  if (!max_items || !channels)
    return;
  if (!k || k % (fmt == LowBit::NVFP4 ? 64 : 32))
    throw std::invalid_argument("invalid expert WMMA width");
  const size_t bytes = fmt == LowBit::NVFP4
                           ? NvTileWeights::RowBytes(k)
                           : q8::ResidualQ8Weights::RowBytes(k);
  layout.source = gate ? rows.tokens : nullptr;
  layout.destination = rows.pairs;
  layout.input_divisor = gate ? layout.used : 1;
  if (!Dispatch(layout, channels, k, [&](const Rows& map) {
        if (map.ldy != channels || map.ldx != k)
          return false;
        ::gufo::hip::moe::HalfItems items{
            w,          static_cast<const _Float16*>(input),
            rows.count, rows.expert,
            rows.first, rows.rows,
            map.source, bytes * channels * (gate ? 2 : 1)};
        auto run = [&]<bool Gate>(auto load) {
          ::gufo::hip::moe::
              IndexedHalfGemm<<<max_items*((channels + 63) / 64), 256, 0, s>>>(
                  items,
                  HalfOutput<Gate>{output, channels, rows, scales, beta, lb},
                  channels, k, load);
        };
        auto project = [&](auto load) {
          if (gate)
            run.template operator()<true>(load);
          else
            run.template operator()<false>(load);
        };
        if (fmt == LowBit::NVFP4)
          project(NvTileWeights{});
        else
          project(::gufo::hip::moe::IndexedQ8Weights{});
        return true;
      }))
    throw std::invalid_argument("invalid packed expert rows");
}
void SituPairs(hipStream_t s, const float* gu, float* out, unsigned c,
               unsigned rows, float beta, float lb) {
  const size_t n = size_t(c) * rows;
  if (n)
    ActivatePairs<<<(n + 255) / 256, 256, 0, s>>>(gu, out, c, n, beta, lb);
}
void SaveCombinedHistory(hipStream_t s, const float* pairs, const float* old,
                         float* state, unsigned t, unsigned c, unsigned used) {
  if (c)
    CaptureHistory<<<(c + 255) / 256, 256, 0, s>>>(pairs, old, state, t, c,
                                                   used);
}
void CombinedConv(hipStream_t s, const float* pairs, float* state,
                  const float* taps, float* cur, unsigned t, unsigned c,
                  unsigned used, float scale) {
  if (!c || !t)
    return;
  ConvolvePairs<<<dim3((c + 255) / 256, (t + 15) / 16), 256, 0, s>>>(
      pairs, state, taps, cur, t, c, used, scale);
  SaveCombinedHistory(s, pairs, state, state, t, c, used);
}
}  // namespace gufo::hip::moe
