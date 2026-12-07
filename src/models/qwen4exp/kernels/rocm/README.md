# qwen4exp ROCm launchers

[`kernels.hpp`](kernels.hpp) declares the launchers used by the executor.
The adapters bind model tensors and epilogues to [shared ROCm kernels](../../../../kernels/rocm/).

| Model adapter | Shared operators |
| --- | --- |
| [`embed_norm.hip.cpp`](embed_norm.hip.cpp) | [Embedding](../../../../kernels/rocm/embedding/) and [normalization](../../../../kernels/rocm/norm/) |
| [`hc.hip.cpp`](hc.hip.cpp) | [Hyper-connection mixes and residuals](../../../../kernels/rocm/residual/) |
| [`activation.hip.cpp`](activation.hip.cpp) | [Activation and gating](../../../../kernels/rocm/activation/) |
| [`small_gemm.hip.cpp`](small_gemm.hip.cpp), [`projection_ops.hip`](../../../../kernels/rocm/w8a8/projection_ops.hip) | [GGML projections](../../../../kernels/rocm/ggml/) and [W8A8 products](../../../../kernels/rocm/w8a8/) |
| [`dense_gemm.hip.cpp`](dense_gemm.hip.cpp) | [Dense GEMM](../../../../kernels/rocm/gemm/) with [model epilogues](dense_gemm.hpp) |
| [`exl3_moe.cpp`](exl3_moe.cpp) | [EXL3](../../../../kernels/rocm/exl3/) and [expert routing](../../../../kernels/rocm/moe/) |
| [`attention_launch.hpp`](attention_launch.hpp) | [Dense and selected attention](../../../../kernels/rocm/attention/) |
| [`mtp.hip.cpp`](mtp.hip.cpp), [`draft_head.hip.cpp`](draft_head.hip.cpp) | [Candidate selection, log probabilities and verification](../../../../kernels/rocm/sampling/) |

The [runtime](../../runtime/README.md) also launches [recurrent operators](../../../../kernels/rocm/recurrent/) directly.
