#include "src/kernels/rocm/activation/gates.hpp"
#include "src/kernels/rocm/activation/tiled.hpp"
#include "src/kernels/rocm/elementwise/rows.hpp"
// Elementwise activations: SiLU scale, SwiGLU, sigmoid gates and the
// F32 to F16/BF16 narrowing for hipBLAS inputs.
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace act = hip::activation;
void SiluScale(float* x, float scale, std::size_t count, hipStream_t stream) {
  act::Apply<false, false><<<Blocks(count), kThreads, 0, stream>>>(
      x, nullptr, scale, count, 0, 0, nullptr);
}

bool SiluScaleQ8_1(float* x, float scale, std::uint32_t rows, std::uint32_t k,
                   std::uint32_t k_padded, void* x_q8, hipStream_t stream) {
  if (k == 0 || k % 32 != 0 || k_padded < k || k_padded % 32 != 0) {
    return false;
  }
  const std::size_t count = static_cast<std::size_t>(rows) * k;
  act::Apply<false, true><<<Blocks(count), kThreads, 0, stream>>>(
      x, nullptr, scale, count, k, k_padded, x_q8);
  return true;
}

void Swiglu(float* gate, const float* up, std::size_t count,
            hipStream_t stream) {
  act::SwiGlu(gate, up, gate, nullptr, 1, count, count, stream);
}

void SwigluHalf(const float* gate, const float* up, __half* out,
                std::size_t count, hipStream_t stream) {
  act::SwiGlu(gate, up, nullptr, nullptr, 1, count, count, stream, out);
}

bool SwigluQ8Tiled(const float* gate, const float* up, void* out_q8,
                   std::size_t n_rows, std::size_t k, hipStream_t stream) {
  if (k % 32)
    return false;
  act::SwiGluTiled<false>(gate, up, out_q8, n_rows, k, stream);
  return true;
}

void SigmoidMul(float* x, const float* g, std::size_t count,
                hipStream_t stream) {
  act::Apply<true, false>
      <<<Blocks(count), kThreads, 0, stream>>>(x, g, 0, count, 0, 0, nullptr);
}

bool SigmoidMulRotate(float* x, const float* g, std::uint32_t rows,
                      std::uint32_t width, const Exl3InputSlabs& slabs,
                      hipStream_t stream) {
  if (rows == 0 || slabs.count != 1 || slabs.k != width ||
      width % hip::exl3::kSegment != 0 || rows > slabs.pass_rows)
    return false;
  const std::uint32_t items = rows * (width / hip::exl3::kSegment);
  hipLaunchKernelGGL(act::SigmoidMulRotateKernel, dim3((items + 7) / 8),
                     dim3(256), 0, stream, x, g, rows, width, slabs);
  return true;
}

bool SigmoidMulQ8_1(float* x, const float* g, std::size_t count, void* x_q8,
                    hipStream_t stream) {
  if (count == 0 || count % 32 != 0) {
    return false;
  }
  act::Apply<true, true><<<Blocks(count), kThreads, 0, stream>>>(
      x, g, 0, count, count, count, x_q8);
  return true;
}

void ConvertBf16ToF16InPlace(void* data, std::size_t count,
                             hipStream_t stream) {
  hipLaunchKernelGGL(act::Bf16ToF16Kernel, dim3(Blocks(count)), dim3(kThreads),
                     0, stream, static_cast<std::uint16_t*>(data), count);
}

void NarrowActivations(const float* x, void* out, bool bf16, std::size_t count,
                       hipStream_t stream) {
  if (bf16)
    hip::elementwise::Convert(x, static_cast<hip_bfloat16*>(out), count,
                              stream);
  else
    hip::elementwise::Convert(x, static_cast<__half*>(out), count, stream);
}

void PleGate(const float* key_n, const float* query_n, const float* value,
             float* gated, std::uint32_t n_tokens, std::uint32_t hidden,
             std::uint32_t streams, hipStream_t stream) {
  hipLaunchKernelGGL(act::PleGateKernel, dim3(n_tokens, streams),
                     dim3(kThreads), 0, stream, key_n, query_n, value, gated,
                     hidden, streams);
}

void PleInject(float* res, const float* gated, const float* conv,
               std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(act::PleInjectKernel, dim3(Blocks(count)), dim3(kThreads),
                     0, stream, res, gated, conv, count);
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{act::Apply<false, false>};

}  // namespace gufo::models::qwen4exp::rocm
