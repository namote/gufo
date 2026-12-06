#pragma once

#include "src/kernels/rocm/w8a8/split_gemm.hpp"

namespace gufo::hip::w8a8 {

// Per-16 activation scale with an optional second int8 plane for the
// rounding residual. The second step is (scale / 2) / 127.
struct Residual16 {
  Words code[2];
  float scale[2];
};

__device__ inline Residual16 Quantize16(const float* x, bool residual) {
  float peak = 0;
  float values[16];
  __builtin_memcpy(values, x, sizeof(values));
#pragma unroll
  for (int i = 0; i < 16; ++i)
    peak = fmaxf(peak, fabsf(values[i]));
  Residual16 q{};
  q.scale[0] = peak / 127.0f;
  q.scale[1] = q.scale[0] * (1.0f / 254.0f);
  const float inverse[] = {peak > 0 ? 127.0f / peak : 0.0f,
                           q.scale[0] > 0 ? 254.0f / q.scale[0] : 0.0f};
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    if (p && !residual)
      break;
    std::int8_t codes[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float normalized =
          isfinite(inverse[p]) ? values[i] * inverse[p]
                               : (q.scale[p] ? values[i] / q.scale[p] : 0.0F);
      const float code = fmaxf(-127.0F, fminf(127.0F, rintf(normalized)));
      codes[i] = static_cast<std::int8_t>(code);
      values[i] -= code * q.scale[p];
    }
    __builtin_memcpy(&q.code[p], codes, sizeof(codes));
  }
  return q;
}

template<class Vec>
__device__ inline int SignedDot16(Vec w, Vec x) {
  int result = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    result = __builtin_amdgcn_sudot4(true, int(w[i]), true, int(x[i]), result,
                                     false);
  return result;
}

template<class Vec>
__device__ inline float ScaledDot32(Vec w0, Vec w1, float dw, Vec x0, Vec x1,
                                    float d0, float d1) {
  return dw * (d0 * SignedDot16(w0, x0) + d1 * SignedDot16(w1, x1));
}

struct RawResidualInput {
  const float* x;
  unsigned stride;
  __device__ Residual16 Load(unsigned token, unsigned input, unsigned k,
                             unsigned group) const {
    return Quantize16(
        x + std::size_t{token} * stride + std::size_t{input} * k + group * 16,
        true);
  }
};

struct PackedResidualInput {
  const std::uint8_t* x;
  __device__ Residual16 Load(unsigned token, unsigned, unsigned k,
                             unsigned group) const {
    const unsigned groups = k / 16;
    const auto* row =
        x + std::size_t{token} * (2 * k + 2 * groups * sizeof(float));
    Residual16 value;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      value.code[p] = reinterpret_cast<const Words*>(
          row + p * k)[(group % 2) * (groups / 2) + group / 2];
      value.scale[p] =
          reinterpret_cast<const float*>(row + 2 * k)[p * groups + group];
    }
    return value;
  }
};

struct ResidualBlock {
  Words codes[2];
  float scale[2];
  __device__ float Dot(const Residual16 (&a)[2], int p) const {
    return scale[0] * a[0].scale[p] * SignedDot16(codes[0], a[0].code[p]) +
           scale[1] * a[1].scale[p] * SignedDot16(codes[1], a[1].code[p]);
  }
};
struct ResidualQ8Block {
  Words codes[2];
  float scale;
  __device__ float Dot(const Residual16 (&a)[2], int p) const {
    return ScaledDot32(codes[0], codes[1], scale, a[0].code[p], a[1].code[p],
                       a[0].scale[p], a[1].scale[p]);
  }
};
struct ResidualQ8Weights {
  __device__ ResidualQ8Block operator()(const uint8_t* row,
                                        unsigned block) const {
    const auto* w = row + size_t(block) * 34;
    ResidualQ8Block result;
    __builtin_memcpy(result.codes, w + 2, sizeof(result.codes));
    result.scale = __half2float(*reinterpret_cast<const __half*>(w));
    return result;
  }
  __host__ __device__ static size_t RowBytes(unsigned k) {
    return size_t(k / 32) * 34;
  }
};

// A wave owns an output channel, each lane streams one K32 block. Reuse
// the activation strip across 16 channels and both products of a paired bank.
template<int Tokens, class Matrices, class Input,
         class Weights = ResidualQ8Weights>
__global__ __launch_bounds__(256) void ResidualGemv(Matrices matrices, Input x,
                                                    unsigned k,
                                                    Weights load = {}) {
  if constexpr (requires { matrices.prefix_tiles; }) {
    if (matrices.template RunAux<Tokens>(blockIdx.x, blockIdx.y * Tokens,
                                         matrices.tokens, x.x, x.stride))
      return;
  }
  const auto tile = matrices(blockIdx.x);
  if (tile.rows == 0)
    return;
  const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  const unsigned blocks = k / 32;
  __shared__ Residual16 activations[Tokens][32][2];
  for (unsigned root = blockIdx.y * Tokens; root < tile.tokens;
       root += gridDim.y * Tokens) {
    float sum[tile.kProducts][2][Tokens]{};
    for (unsigned first = 0; first < blocks; first += 32) {
      for (unsigned j = threadIdx.x; j < Tokens * 64; j += blockDim.x) {
        const unsigned t = j / 64, b = (j / 2) % 32, h = j % 2;
        if (root + t < tile.tokens && first + b < blocks)
          activations[t][b][h] = x.Load(tile.InputToken(root + t), tile.input,
                                        k, (first + b) * 2 + h);
      }
      __syncthreads();
#pragma unroll
      for (unsigned group = 0; group < 2; ++group) {
        const unsigned r = group * 8 + wave, b = first + lane;
        if (r < unsigned(tile.rows) && b < blocks) {
#pragma unroll
          for (unsigned product = 0; product < tile.kProducts; ++product) {
            const auto w = load(
                tile.Weights(product) + std::size_t{r} * Weights::RowBytes(k),
                b);
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
              if (root + t >= tile.tokens)
                break;
              const auto& a = activations[t][lane];
#pragma unroll
              for (int p = 0; p < 2; ++p)
                sum[product][group][t] += w.Dot(a, p);
            }
          }
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (unsigned group = 0; group < 2; ++group) {
      const unsigned r = group * 8 + wave;
#pragma unroll
      for (int t = 0; t < Tokens; ++t) {
        float v[tile.kProducts];
#pragma unroll
        for (unsigned product = 0; product < tile.kProducts; ++product) {
          v[product] = sum[product][group][t];
#pragma unroll
          for (int d = 16; d; d /= 2)
            v[product] += __shfl_down(v[product], d, 32);
        }
        if (!lane && r < unsigned(tile.rows) && root + t < tile.tokens) {
          if constexpr (tile.kProducts == 1)
            tile.Store(root + t, r, v[0]);
          else
            tile.Store(root + t, r, v[0], v[1]);
        }
      }
    }
  }
}

struct ResidualRows {
  const Words* codes;
  const float* scales;
  unsigned groups, per;
  static constexpr bool kHalfScales = true;
  __device__ int planes() const { return 2; }
  __device__ Words Codes(int input, unsigned tok, unsigned b, int p,
                         unsigned h) const {
    return codes[((std::size_t{tok} * per + input) * 2 + p) * groups +
                 h * (groups / 2) + b];
  }
  __device__ float Scale(int input, unsigned tok, unsigned b, int p,
                         unsigned h) const {
    return scales[((std::size_t{tok} * per + input) * 2 + p) * groups + b * 2 +
                  h];
  }
};

template<bool InRow>
__global__ void PackResidualRows(const float* x, Words* codes, float* scales,
                                 unsigned k, unsigned per, unsigned stride,
                                 unsigned groups_per_block) {
  const unsigned row = blockIdx.x, groups = k / 16;
  x += std::size_t{row / per} * stride + (row % per) * k;
  if constexpr (InRow) {
    auto* data = reinterpret_cast<std::uint8_t*>(codes) +
                 std::size_t{row} * (2 * k + 2 * groups * sizeof(float));
    codes = reinterpret_cast<Words*>(data);
    scales = reinterpret_cast<float*>(data + 2 * k);
  } else {
    codes += std::size_t{row} * 2 * groups;
    scales += std::size_t{row} * 2 * groups;
  }
  for (unsigned g = threadIdx.x; g < groups; g += blockDim.x) {
    const Residual16 q = Quantize16(x + g * 16, true);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const std::size_t base = std::size_t(p) * groups;
      codes[base + (g % groups_per_block) * (groups / groups_per_block) +
            g / groups_per_block] = q.code[p];
      scales[base + g] = q.scale[p];
    }
  }
}

}  // namespace gufo::hip::w8a8
