# Qwen4 profile kernels

HIP kernels written for one non-Flash-Next profile of the `qwen4exp` engine
(today Qwen4-35B-A3B, `Profile::kQwen4_35bA3b` in
[`../../../profiles.hpp`](../../../profiles.hpp)) go here: in practice, the
kernels imported from upstream gufo's `src/models/qwen4_35b_a3b/` package.
Shared and Flash-Next kernels stay in [`..`](../README.md) and
[`../mmq/`](../mmq/VENDOR.md).

Rules for a file here:

- Its header comment names the upstream file it came from as
  `path@commit` (for example
  `src/models/qwen4_35b_a3b/kernels/rocm/mmq/mmvq.hip.cpp@816c2f8a`) and says
  what was changed.
- It is its own translation unit. It must not move an existing kernel, or a
  helper an existing kernel uses, out of its current translation unit: that
  can change the existing kernel's code (see the note at the top of
  [`../kernels_internal.hpp`](../kernels_internal.hpp)).
- A route to it is decided from data: the profile table or a shape
  predicate in [`../../../route_policy.hpp`](../../../route_policy.hpp), never
  a test of the profile at the call site.

| File | Upstream source | Replaces, for Qwen4 shapes |
| --- | --- | --- |
| `kernels.hpp` | | Launchers; each takes the arguments of the shared launcher it replaces |
| `wmma_attention.hip.cpp` | `WmmaCausalAttentionKernel` (16 query heads) | `Attention` per-query prefill (route::WmmaPrefill::kHeads16). The 16-head instance of the shared body `../wmma_attention.hpp` (upstream's `kQueryHeads` template), not a copy |
| `routed_down.hip.cpp` | `RoutedDownF16Kernel<kQ5_K>` | mmq routed experts of the Q5_K-down layers (route::RoutedDown::kQ5K) |
| `hc_mix_fused.hip.cpp` | `HcMixQ8FusedKernel<kTokens, 2048, 256>` | the separate decode HC kernels (HcCombineQ8_1, Q8_0 down, SiluScaleQ8_1, Q8_0 up, HcMixEpilogue) for 1-8 tokens, byte for byte (route::FusedHcMixerKernel::kHidden2048Rank256) |
| `dense_gemm.hip.cpp` | `DenseF16GEMMKernel` epilogues for 16 heads and 8192 conv channels, `HcMixF16Gemm` with 32-row-tile groups, the four-row-tile SSM output projection | Dense + PrepareAttention, Dense + SsmConv, W8A8 down + Dense up + mixer, W8A8 output projection |

Upstream paths are under `src/models/qwen4_35b_a3b/kernels/rocm/` at
`816c2f8a`; each file's header names what it took. `wmma_attention.hip.cpp`,
`dense_gemm.hip.cpp` and `routed_down.hip.cpp` instantiate the shared bodies
`../wmma_attention.hpp`, `../dense_gemm.hpp` and `../routed_down.hpp` (which
keep this engine's KVarN, block-table and gate-stride extensions) with the
Qwen4 constants or format. `hc_mix_fused.hip.cpp` is still a copy of
`../hc.hip.cpp`'s fused mixer with upstream's Qwen4 change applied, its
kernel renamed (`Qwen4...`) so profiles tell them apart. The HC down
projection needed no new kernel: `../w8a8.hip.cpp` `HcDownF16Gemm` launches
its existing tiles over rank 256 (route::HcDownF16Tiles).

The one upstream kernel imported before this directory
existed, the native Q6_K output-head GEMV (`mul_mat_vec_q6k_dense` and
`qfn_mmq_q6_K_dense_vec_preq`, from
`src/models/qwen4_35b_a3b/kernels/rocm/mmq/mmvq.hip.cpp@816c2f8a` and
`.../mmq/q4n_mmq.hip.cpp@816c2f8a`), stays in `../mmq/mmvq.hip.cpp` and
`../mmq/qfn_mmq.hip.cpp`. It is built from the vendored llama.cpp headers that
the `gufo_qwen4exp_mmq` library compiles with its own flags (`get_int_b2`,
`warp_reduce_sum`, `ggml_hip_dp4a`, the `block_q6_K` and `block_q8_1`
layouts), and moving it out would change the translation unit of the
Flash-Next mmq kernels beside it. It serves any profile whose output head is
Q6_K (`route::UploadEncoding::kNativeQ6K`), not Qwen4 alone. The host
re-encoding of IQ4_NL and Q6_K (`../../../host_reencode.*`) follows upstream's
upload rules but is host code rewritten here, so it is not a kernel import
either.
