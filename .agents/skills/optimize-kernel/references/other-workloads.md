# Audio, image, video and vision workloads

Lessons carried over from the previous skill text (sources: the models'
`docs/models/<model>/EXPERIMENTS.md`). Most have no KNOWHOW entry; add one
with numbers when a lesson is re-measured.

- **Reference caching over faster GEMVs (TTS).** Reusing an exact
  waveform-reference frontier (convolution history and attention KV, keyed by
  codec IDs) saved more request time than faster individual GEMVs. Qualify
  replacement, cancellation and the decoder's context reset.
- **Races hide at small shapes.** A TTS speaker-softmax race passed at a small
  shape and failed an independent FP64 check at 1536 channels: all waves must
  consume the shared maximum before scratch is reused for sums.
- **Lossless weight packing can be a bad trade**: 2 % TTS speed for over 2 GiB
  of extra copies was rejected. Non-temporal loads won cold microbenchmarks but
  lost complete TTS requests.
- **rocBLAS rotates the K reduction per output tile**: matching that rotation
  made native ASR convolutions byte-exact to PyTorch.
- **BF16 image kernels**: branchless round-to-nearest-even conversion and fused
  gate/up, SiLU and output packing helped; keep NaN payload handling. A BF16
  activation has 65,536 inputs: test the whole domain, including signed zero
  and subnormals, before substituting an intrinsic.
- **Convolutions**: reuse overlapping windows in LDS, keeping the original
  channel/tap order. Fuse normalization/RoPE or activation only while every
  intermediate BF16 rounding stays.
- **H3**: fused gate/up keeps two BF16 results before FP32 SwiGLU; AdaLN and
  SwiGLU write straight into the next projection's packed layout, removing a
  tensor and a packing pass. Pairing even/odd WMMA output lanes gave
  contiguous vector stores with identical bytes. Splitting large projection
  interiors from their single ragged tail removed bounds work. For long
  attention, pack V once into dead projection scratch; transposing V in every
  tile was slower. A near-identical single block can still drift over 50
  blocks. Prefer an analytic case or one block; do not generate full videos
  during routine kernel work.
- **Vision**: above 4096 patches, chunked stages with smaller attention tiles
  cut scratch (3840x2176: 3293 -> 977 MiB) but encoded 29 % slower (65,475 ->
  84,294 ms); smaller images keep the old sequence (KNOWHOW
  "political-sensitivity direction", image memory headroom, 2026-11-11). Ragged
  BLAS tails changed rounding. Per-stage relative-RMS bars (all 29
  stages under 1 %) qualified the native EXL3 vision port (KNOWHOW "Native
  EXL3 vision", 2026-11-04).
- **Handles**: H3 kept 32 MiB per rocBLAS handle; delete unused handles and
  share them only across sequential work.
- **Startup**: cold HIP registration can serialize page faults; prefault
  existing mappings in bounded parallel chunks and fault only active component
  ranges. Image components load lazily, so measure the first image request.
