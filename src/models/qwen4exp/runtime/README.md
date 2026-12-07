# qwen4exp host runtime

**Start with [`executor.hpp`](executor.hpp)**: the `Executor` (one resident
model) and its `Session`s. The implementation is split by stage:

| File | Contents |
| --- | --- |
| `device_model.{hpp,cpp}` | Uploads GGUF or EXL3 weights to the GPU |
| [Shared BLASLt cache](../../../core/hip/blaslt_cache.hpp) | hipBLASLt plans for dense 16-bit projections |
| `executor.cpp` | Executor and session lifetime, sizing, K/V rows, rollback depth, KVarN planning, side stream, diagnostics |
| `executor_forward.cpp` | The forward pass: graph capture/replay, per-layer body, speculative commit and rollback |
| `executor_dense.cpp` | Dense projections: Q8 inputs, GGUF/F16/EXL3 routes, rotated-input slabs |
| `executor_hc.cpp`, `executor_ple.cpp` | Hyper-connection combine and mix; per-layer embeddings |
| `executor_gdn.cpp`, `executor_attention.cpp`, `executor_moe.cpp` | Linear-attention, full-attention and MoE layers |
| `executor_mtp.cpp` | MTP drafting and verification |
| `executor_snapshot.{hpp,cpp}` | Session snapshots, prefill checkpoints, the saved-session format |
| `executor_batch.cpp` | Batched decode across sessions |
| `executor_internal.hpp` | Private helpers shared by the executor files |
| [`../route_policy.hpp`](../route_policy.hpp) | Which shape-specialized kernel routes a model takes (fused HC mixer, QKV/SSM epilogues, row groups, WMMA prefill attention, ...); a route is on when its kernel's shape rule accepts the launch, and the generic route named beside each predicate runs otherwise. Predicates that still test exact dimensions are debt to convert to shape rules |
| [`../profiles.hpp`](../profiles.hpp) | The size profiles and everything decided per profile (dimensions, upload precision, kernels qualified, chat family, MTP cost table), one table |

Decisions are taken in three places, each once:

- **Per profile**: `Traits(config.profile)` in `profiles.hpp`. `DeviceModel::Upload` reads the precision and whether the kernels are qualified; nothing tests the profile itself.
- **Per model (config-level routes)**: `Executor::Create` stores `route::RoutePolicyFor(config)`, and call sites read `Executor::routes()` (the fused HC mixer, the wide HC projection pair, the WMMA prefill context limit).
- **Per launch (shape-level routes)**: predicates that take the actual rows, columns, token or batch count stay calls at the launch site. The list of both kinds is at the top of `route_policy.hpp`.

Upload re-encoding is a pure function of the tensor role and its stored format (`route::UploadEncodingFor`, `../host_reencode.hpp`), never of the profile.
