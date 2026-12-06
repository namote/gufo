# qwen4exp HIP kernels

**Start with [`kernels.hpp`](kernels.hpp)**: every launcher the runtime calls,
grouped by stage, with its layout and rounding contract. The files here are
shared by every profile (most were written for the Flash-Next dimensions;
`../../route_policy.hpp` decides when another profile takes them). Each
translation unit holds one stage:

| File | Stage |
| --- | --- |
| `embed_norm.hip.cpp` | Token embedding, RMSNorm rows |
| `hc.hip.cpp` | Hyper-connection mix epilogues, combines, deferred residual |
| `activation.hip.cpp` | SiLU, SwiGLU, sigmoid gates, F32 to F16/BF16 narrowing |
| `small_gemm.hip.cpp` | Small-batch GGUF GEMMs and the stable HC down route |
| `w8a8.hip.cpp`, `w8a8_wave64.hip.cpp` | Q8_0 x Q8 activation GEMMs (wave32 and the wave64 variant), activation tiling |
| `dense_gemm.hip.cpp` (shared GEMM with model epilogues in `dense_gemm.hpp`) | Dense F16/BF16 WMMA GEMM and its fused epilogues (QKV + norm + RoPE, HC up/mix, SSM projection, EXL3 plain prefill) |
| `routed_f16.hip.cpp` | Assignment compaction and launchers for shared expert projections |
| `exl3_moe.cpp` | Host adapter for tensor slices and selection of the shared EXL3 decode launch at load |
| `moe_glue.hip.cpp` | Router top-k, expert counts, expert-output epilogues |
| `recurrent.hip.cpp` | Gated DeltaNet, SSM convolution, PLE gate/conv/inject, rolling history |
| `kvarn_quantize.hip.cpp` | KVarN group and pass-boundary writers with IEEE arithmetic |
| `mtp.hip.cpp` | MTP head glue, argmax, draft logits, candidate selection, scoring log-softmax |
| `kernels_internal.hpp` | Private device helpers shared by the TUs above |
| [Shared attention](../../../../kernels/rocm/attention/) | Dense and selected attention, indexer, input preparation and row rotation |
| `code_objects.hpp` | Kernel module registration and preload |
| [Shared GGML projections](../../../../kernels/rocm/ggml/) | Block-quantized matrix products and the Q6_K output head |

These kernels move to the shared library by op family
([docs/ARCHITECTURE.md](../../../../../docs/ARCHITECTURE.md), section 4). Moves
may change device code; quality and speed decide.
