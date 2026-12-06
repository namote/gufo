# Quantized HIP kernels

Adapted from `ggml-org/llama.cpp` at
`5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a` (MIT; see [licenses/llama.cpp.txt](../../../../../../licenses/llama.cpp.txt)
and [THIRD_PARTY_NOTICES.md](../../../../../../THIRD_PARTY_NOTICES.md)).
The upstream source directory is `ggml/src/ggml-cuda`; Gufo builds these
sources with HIP for AMD Strix Halo (`gfx1151`).

`qfn_mmq.h` is the public adapter. It supplies Q8_0 dense projections and
Q4_K, Q5_K, Q5_1 and Q8_0 routed expert projections, including the paired
Q4_K gate/up path. `qfn_ggml_stubs.*` supplies the minimal context and scratch
pool without the ggml graph runtime. Gufo owns scheduling and HIP graphs.

The kernels use native HIP runtime, hipBLAS and HIP numeric types. The
upstream runtime aliases, NVIDIA capability dispatch and PTX branches have
been removed; retained matrix fragments use AMD WMMA/MFMA. Headers use the
`.hpp` suffix. Each translation unit registers one kernel with
`../code_objects.hpp`, so the executor loads its code object at creation.
Comments tagged `ds4:` mark changes carried over from Gufo's former DeepSeek
V4 Flash copy of this tier (removed on 2026-12-05), which adapted code from
`antirez/ds4` and `xangel82/DS4-GB10-GX10-DSpark-CUDA` (MIT; see
[licenses/ds4.txt](../../../../../../licenses/ds4.txt) and
[licenses/DS4-GB10.txt](../../../../../../licenses/DS4-GB10.txt)).

This tier is frozen: import nothing more into it.
[docs/ARCHITECTURE.md](../../../../../../docs/ARCHITECTURE.md) (section 11)
replaces it with our own GGUF-quant GEMM and GEMV families. Until then a
change here runs the Flash-Next operator tests under `tests/models/qwen4exp/`
plus the AR/MTP session replay.
The routed GEMM test compares supported formats against a floating-point
reference and checks the paired adapter against two separate projections.
Build and validate through Nix as described in `AGENTS.md`.
