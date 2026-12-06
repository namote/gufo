# Qwen4 profile kernels

The 16-head attention launcher is declared in [kernels.hpp](kernels.hpp).
Its implementation in [wmma_heads16.hip.cpp](../wmma_heads16.hip.cpp)
records its upstream revision. GGML expert projections and the Q6_K
output head use the [shared GGML kernels](../../../../../kernels/rocm/ggml/).
