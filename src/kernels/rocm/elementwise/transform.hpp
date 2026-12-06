#pragma once
#include <hip/hip_runtime.h>

namespace gufo::hip::elementwise {
template<class Operation>
__global__ void TransformKernel(size_t count, Operation operation) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    operation(i);
}
template<class Operation>
void Transform(size_t count, hipStream_t stream, Operation operation) {
  if (count)
    TransformKernel<<<(count + 255) / 256, 256, 0, stream>>>(count, operation);
}
}  // namespace gufo::hip::elementwise
