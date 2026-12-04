# `qwen4exp` engine (Qwen3.8-Flash-Next, Qwen4-35B-A3B)

Model package for the GGUF architecture `qwen4exp`, which carries
Qwen3.8-Flash-Next and Qwen4-35B-A3B: hyper-connection (HC) residual streams,
Gated DeltaNet and sparse-attention layers, routed MoE with a shared expert,
per-layer embeddings (PLE), MTP drafting, and GGUF or native EXL3 weights.
Start with [`engine.hpp`](engine.hpp), the API the server calls, then
[`runtime/`](runtime/README.md) and [`kernels/rocm/`](kernels/rocm/README.md).
Everything here is in `gufo::models::qwen4exp`; the GPU code is in its
`rocm` namespace. User documentation, benchmarks and quality records are in
[docs/models/qwen3.8-flash-next/](../../../docs/models/qwen3.8-flash-next/).

| Path | Contents |
| --- | --- |
| `profiles.hpp` | The size profiles (`Profile`) and one `ProfileTraits` entry per profile: the dimensions the loader matches, the upload precision, whether the kernels are qualified, the chat template family and the MTP cost table. Every per-profile decision reads it; nothing else tests which profile is loaded |
| `route_policy.hpp` | Kernel routes. Config-level routes are decided once (`RoutePolicyFor`, stored by the executor); shape-level predicates take the actual launch shape. Upload re-encoding by tensor role and stored format (`UploadEncodingFor`) |
| `config.*`, `rope_scaling.*`, `native_metadata.*` | Architecture parameters from GGUF or a native EXL3 pack, static YaRN, native pack metadata |
| `weights.*`, `exl3_weights.*`, `exl3_ngram.*`, `ngram.*` | Host weight views (GGUF and EXL3 descriptors) and the PLE n-gram embedding tables |
| `engine.*` | The Gufo-facing API: one resident model, sessions, shared projection batches |
| `continuation_*` | Continuation-cache adapter: state inventory, capacity checks and hooks |
| `mtp_*.hpp`, `draft_vocab.hpp`, `continuation_hooks.hpp` | MTP draft policy, cost tables (selected per profile in `profiles.hpp`), sampling and the draft vocabulary; host callbacks of adapter-owned sessions |
| `host_reencode.*` | Host re-encoding of IQ4_NL, Q6_K and Q5_K to Q8_0 on upload |
| `reference.*`, `cpu_ops.*` | Scalar F32 reference model (`gufo_qwen4exp_reference`, built only by validation targets) |
| [`kernels/rocm/`](kernels/rocm/) | HIP device code. `kernels.hpp` declares the model kernel launchers, `exl3_moe.hpp` the EXL3 routed expert launchers and `exl3_prefill_combine.hpp` the EXL3 prefill MoE combine. The `*.hip.cpp` files hold one stage each: `embed_norm`, `hc`, `activation`, `small_gemm`, `w8a8`, `routed_f16`, `dense_gemm`, `recurrent` (GDN, SSM convolution, PLE), `attention_prep`, `kvarn_quantize`, `attention_select` (indexer), `attention` (decode and WMMA prefill), `moe_glue` and `mtp`. They share the private `kernels_internal.hpp`. `exl3_moe.hip.cpp` holds the EXL3 routed expert GEMMs, and `w8a8_wave64.hip.cpp` the wave64 W8A8 GEMM |
| `kernels/rocm/mmq/` | Quantized GEMM kernels adapted from llama.cpp in the `qfn_mmq` namespace; see its [VENDOR.md](kernels/rocm/mmq/VENDOR.md) |
| [`kernels/rocm/qwen4/`](kernels/rocm/qwen4/README.md) | Profile-specific kernels imported from upstream gufo, each with its `path@commit` provenance; why the native Q6_K head stays in `mmq/` |
| [`runtime/`](runtime/) | Host runtime. `device_model.*` uploads the model and `blaslt.*` wraps hipBLASLt. `executor.hpp` is the executor. Its stages are split into `executor.cpp` (lifetime, sessions, K/V rows), `executor_snapshot.cpp`, `executor_dense.cpp`, `executor_moe.cpp`, `executor_hc.cpp`, `executor_ple.cpp`, `executor_gdn.cpp`, `executor_attention.cpp`, `executor_forward.cpp`, `executor_mtp.cpp` and `executor_batch.cpp` (batched multi-session decode). They share the private `executor_internal.hpp` and `executor_snapshot.hpp` |

Tests are in [tests/models/qwen4exp/](../../../tests/models/qwen4exp/README.md).
Benchmarks and model tools are in
[tools/qwen4exp/](../../../tools/qwen4exp/README.md), and the
EXL3 conversion pipeline is in [tools/exl3_quant/](../../../tools/exl3_quant/README.md).

Most device code uses `-O3 -ffast-math -fno-finite-math-only`. The draft head
and KVarN group quantizers require IEEE rounding. Moving a
kernel or a shared helper between translation units can change its code,
because interprocedural optimization sees a different set of callers. After
such a move, compare the per-kernel code objects. See the note at the top of
`kernels/rocm/kernels_internal.hpp`.
