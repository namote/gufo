// Load-time 4-bit copy of the MTP draft head prefix (DeviceModel::
// SetDraftVocab, upstream #1209 on an EXL3 head, #1459 on a Q8_0 head) and
// its two-bit sketch for greedy drafts (upstream #1459). Built without
// fast math or contraction (CMakeLists.txt): the quantizer rounds as ggml's
// single-precision reference, like its CPU test (draft_head_q4k.hpp).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "src/core/quant/exl3/reference.hpp"
#include "src/models/qwen4exp/draft_head_q4k.hpp"
#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

#pragma clang fp contract(off)

namespace gufo::models::qwen4exp::rocm {
namespace {

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Q4_K draft head: ") + what + ": " +
                             hipGetErrorString(status));
}

// out[c][r] = in[r][c] for a rows x cols matrix.
__global__ void TransposeKernel(const float* in, float* out, unsigned rows,
                                unsigned cols) {
  __shared__ float tile[32][33];
  const unsigned c = blockIdx.x * 32 + threadIdx.x;
  const unsigned r0 = blockIdx.y * 32;
  for (unsigned i = threadIdx.y; i < 32; i += blockDim.y)
    if (r0 + i < rows && c < cols)
      tile[i][threadIdx.x] = in[std::size_t{r0 + i} * cols + c];
  __syncthreads();
  const unsigned r = r0 + threadIdx.x;
  const unsigned c0 = blockIdx.x * 32;
  for (unsigned i = threadIdx.y; i < 32; i += blockDim.y)
    if (c0 + i < cols && r < rows)
      out[std::size_t{c0 + i} * rows + r] = tile[threadIdx.x][i];
}

// One thread per superblock of `count` rows. Row n's value k is
// columns[k * count + n] (the transposed dense chunk).
__global__ void QuantizeColumnsKernel(const float* columns, unsigned count,
                                      unsigned superblocks_per_row,
                                      q4k::Block* out) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= std::size_t{count} * superblocks_per_row)
    return;
  const unsigned n = static_cast<unsigned>(index / superblocks_per_row);
  const unsigned s = static_cast<unsigned>(index % superblocks_per_row);
  q4k::QuantizeSuperblock(columns + std::size_t{s} * 256 * count + n, count,
                          out + index);
}

// One thread per Q4_K superblock of a Q8_0 head (eight Q8_0 blocks): the
// dequantized values (code * d, as ggml's dequantize_row_q8_0) through the
// same quantize_row_q4_K_ref arithmetic as the EXL3 copy.
__global__ void QuantizeQ8_0Kernel(const std::uint8_t* q8, std::size_t count,
                                   q4k::Block* out) {
  constexpr std::size_t kQ8Block = 34;  // FP16 d, then 32 int8 codes
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  float values[256];
  for (int b = 0; b < 8; ++b) {
    const std::uint8_t* block = q8 + (index * 8 + b) * kQ8Block;
    const float d = q4k::HalfFloat(static_cast<std::uint16_t>(
        block[0] | static_cast<std::uint16_t>(block[1]) << 8));
    for (int i = 0; i < 32; ++i)
      values[32 * b + i] =
          static_cast<float>(static_cast<std::int8_t>(block[2 + i])) * d;
  }
  q4k::QuantizeSuperblock(values, 1, out + index);
}

// One block per Q4_K row, one thread per 32-weight group (upstream #1459's
// SketchQ4KKernel): the group's dequantized values (get_scale_min_k4,
// d * sc * q - dmin * m) as four levels (c - 1.5) * scale. The scale
// minimizes the group's squared error among multiples of its RMS and is
// stored as e in row_scale * 2^(-e / 16), row_scale being the row's largest
// group scale.
constexpr unsigned kSketchThreads = 256;
__global__ void SketchQ4KKernel(const q4k::Block* rows, DraftSketchGroup* codes,
                                std::uint8_t* scales, float* row_scales,
                                std::uint32_t groups) {
  __shared__ float largest[kSketchThreads / 32];
  const std::size_t row = blockIdx.x;
  const std::uint32_t j_group = threadIdx.x;
  const bool active = j_group < groups;
  const std::size_t g = row * groups + (active ? j_group : 0);
  const q4k::Block& b = rows[g / 8];
  const int j = static_cast<int>(g % 8);
  const std::uint8_t* s = b.scales;
  const int sc = j < 4 ? s[j] & 63 : (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
  const int m = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
  const float d = q4k::HalfFloat(b.d) * static_cast<float>(sc);
  const float dm = q4k::HalfFloat(b.dmin) * static_cast<float>(m);
  float x[32];
  float sum2 = 0.0F;
  for (int i = 0; i < 32; ++i) {
    const std::uint8_t q = b.qs[32 * (j / 2) + i];
    const int l = j % 2 == 0 ? q & 0xF : q >> 4;
    x[i] = d * static_cast<float>(l) - dm;
    sum2 += x[i] * x[i];
  }
  const auto code = [](float v, float scale) {
    return std::max(0, std::min(3, static_cast<int>(floorf(v / scale + 2.0F))));
  };
  const auto error_of = [&](float scale) {
    float error = 0.0F;
    for (int i = 0; i < 32; ++i) {
      const float diff =
          (static_cast<float>(code(x[i], scale)) - 1.5F) * scale - x[i];
      error += diff * diff;
    }
    return error;
  };
  const float rms = sqrtf(sum2 / 32.0F);
  float best_scale = 0.0F;
  float best_error = INFINITY;
  for (int step = 0; step <= 16 && rms > 0.0F; ++step) {
    const float scale = rms * (0.6F + 0.05F * static_cast<float>(step));
    const float error = error_of(scale);
    if (error < best_error) {
      best_error = error;
      best_scale = scale;
    }
  }
  if (!active)
    best_scale = 0.0F;
  float top = best_scale;
  for (int offset = 16; offset > 0; offset /= 2)
    top = fmaxf(top, __shfl_xor(top, offset, 32));
  if (threadIdx.x % 32 == 0)
    largest[threadIdx.x / 32] = top;
  __syncthreads();
  float row_scale = 0.0F;
  for (unsigned w = 0; w < kSketchThreads / 32; ++w)
    row_scale = fmaxf(row_scale, largest[w]);
  if (!active)
    return;
  if (threadIdx.x == 0)
    row_scales[row] = row_scale;
  // The nearer stored scale by squared error, of the two around log2.
  int e = 255;
  float scale = 0.0F;
  if (best_scale > 0.0F) {
    const float exact = -16.0F * log2f(best_scale / row_scale);
    const int lo = std::max(0, std::min(255, static_cast<int>(floorf(exact))));
    const int hi = std::min(255, lo + 1);
    const float s_lo = row_scale * exp2f(-static_cast<float>(lo) / 16.0F);
    const float s_hi = row_scale * exp2f(-static_cast<float>(hi) / 16.0F);
    e = error_of(s_lo) <= error_of(s_hi) ? lo : hi;
    scale = e == lo ? s_lo : s_hi;
  }
  DraftSketchGroup out{};
  for (int i = 0; i < 32; ++i) {
    const int c = scale > 0.0F ? code(x[i], scale) : 0;
    // Weight 16 h + 4 s + b: word h, byte b, bits 2 s.
    const int within = i % 16;
    out.words[i / 16] |= static_cast<std::uint32_t>(c)
                         << (8 * (within % 4) + 2 * (within / 4));
  }
  codes[g] = out;
  // A zero group decodes through code 0 times a tiny scale: e = 255 with
  // all codes 0 leaves -1.5 * 2^-16 * row_scale per weight.
  scales[g] = static_cast<std::uint8_t>(e);
}

}  // namespace

void QuantizeQ8_0ToQ4K(const void* q8, void* q4k, std::size_t rows,
                       std::uint32_t cols, hipStream_t stream) {
  if (cols % 256 != 0)
    throw std::invalid_argument("Q4_K draft head: unsupported shape");
  const std::size_t count = rows * (cols / 256);
  if (count == 0)
    return;
  hipLaunchKernelGGL(QuantizeQ8_0Kernel,
                     dim3(static_cast<unsigned>((count + 63) / 64)), dim3(64),
                     0, stream, static_cast<const std::uint8_t*>(q8), count,
                     static_cast<q4k::Block*>(q4k));
  Check(hipGetLastError(), "Q8_0 quantize launch");
}

void SketchQ4K(const void* q4k, DraftSketchGroup* codes, std::uint8_t* scales,
               float* row_scales, std::size_t rows, std::uint32_t cols,
               hipStream_t stream) {
  if (cols % 256 != 0 || cols / 32 > kSketchThreads)
    throw std::invalid_argument("draft head sketch: unsupported shape");
  if (rows == 0)
    return;
  hipLaunchKernelGGL(SketchQ4KKernel, dim3(static_cast<unsigned>(rows)),
                     dim3(kSketchThreads), 0, stream,
                     static_cast<const q4k::Block*>(q4k), codes, scales,
                     row_scales, cols / 32);
  Check(hipGetLastError(), "sketch launch");
}

std::size_t DraftHeadQ4KChunkFloats(std::uint32_t cols) {
  return std::size_t{kDraftHeadQ4KChunkRows} * cols;
}

void BuildDraftHeadQ4K(const quant::exl3::DeviceLinear& head,
                       std::uint32_t rows, void* q4k, float* scratch_a,
                       float* scratch_b, hipStream_t stream) {
  const std::uint32_t k = head.k;
  if (k % 256 != 0 || rows % 128 != 0 || rows > head.n)
    throw std::invalid_argument("Q4_K draft head: unsupported shape");
  auto* out = static_cast<q4k::Block*>(q4k);
  for (std::uint32_t n0 = 0; n0 < rows; n0 += kDraftHeadQ4KChunkRows) {
    const std::uint32_t count = std::min(kDraftHeadQ4KChunkRows, rows - n0);
    // A dense row of the projection y = x W (reference.hpp):
    //   W[n][i] = svh[n] * sum_m H[n][m] * suh[i] * (H W'[m])[i]
    // with H the orthonormal, symmetric 128-block Hadamard rotation.
    quant::exl3::LaunchReferenceDequantF32(head, n0, count, scratch_a, stream);
    quant::exl3::LaunchReferenceRotateRows(scratch_a, k, count, k, nullptr,
                                           head.suh, scratch_a, k, stream);
    hipLaunchKernelGGL(TransposeKernel, dim3((k + 31) / 32, (count + 31) / 32),
                       dim3(32, 8), 0, stream, scratch_a, scratch_b, count, k);
    Check(hipGetLastError(), "transpose launch");
    // scratch_b is [k][count]: rotate each input column along the rows.
    quant::exl3::LaunchReferenceRotateRows(scratch_b, count, k, count, nullptr,
                                           head.svh + n0, scratch_b, count,
                                           stream);
    const unsigned per_row = k / 256;
    const std::size_t blocks = std::size_t{count} * per_row;
    hipLaunchKernelGGL(QuantizeColumnsKernel,
                       dim3(static_cast<unsigned>((blocks + 63) / 64)),
                       dim3(64), 0, stream, scratch_b, count, per_row,
                       out + std::size_t{n0} * per_row);
    Check(hipGetLastError(), "quantize launch");
  }
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{TransposeKernel};

}  // namespace gufo::models::qwen4exp::rocm
