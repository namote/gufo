// Flash-Next EXL3 prefill cases of qwen4exp_exl3_ops_test: dense,
// plain and indexer projections, expert buckets and tail, GDN prefill, shared
// overlap and the scratch estimate.

#include <functional>

#include "src/models/qwen4exp/cpu_ops.hpp"
#include "tests/models/qwen4exp/exl3_ops_fixture.hpp"

void NarrowIndexerPrefill() {
  BeginCase("singleton K5 indexer X3 stage and row boundaries");
  constexpr unsigned rows = 2049, k = 2560, n = 640;
  Buffers buffers;
  Bank bank(buffers, k, n, 5, 1, 23);
  const auto input = Input(rows * k);
  std::vector<std::uint16_t> half(input.size());
  std::transform(input.begin(), input.end(), half.begin(),
                 [](float x) { return ex::HalfFromDouble(x); });
  auto* x = buffers.Copy(half);
  const auto& weight = bank.descriptors[0];
  using Access = gpu::ExecutorTestAccess;
  auto* reference = buffers.Make<float>(rows * n);
  std::vector<gufo::hip::Exl3GemmProblem> chunks;
  for (unsigned first = 0; first < rows; first += 64)
    chunks.push_back({weight.trellis, weight.svh, x + first * k,
                      reference + first * n, std::min(64U, rows - first), 0});
  auto* descriptors = buffers.Copy(chunks);
  for (unsigned i = 0; i < chunks.size(); ++i)
    gufo::hip::LaunchExl3PrefillGemmGrouped(descriptors + i, 1, chunks[i].rows,
                                            k, n, weight.rate, weight.codebook,
                                            false, nullptr);
  const auto expected = Access::Read<float>(reference, rows * n);
  Require(
      std::ranges::all_of(expected, [](float v) { return std::isfinite(v); }) &&
          std::ranges::any_of(expected, [](float v) { return v != 0; }),
      "indexer control must be finite and nonzero");
  std::vector<std::uint16_t> codes(std::size_t{k} * n);
  ex::DequantInner(bank.trellis.data(), k, n, weight.rate, weight.codebook,
                   codes.data());
  std::vector<float> decoded(codes.size());
  for (std::size_t i = 0; i < codes.size(); ++i)
    decoded[i] = float(ex::HalfToDouble(codes[i]));
  std::vector<std::vector<float>> cpu_rows(rows);
  for (unsigned t = 0; t < rows; ++t) {
    std::vector<float> activation(k);
    for (unsigned j = 0; j < k; ++j)
      activation[j] = float(ex::HalfToDouble(half[t * k + j]));
    auto& cpu = cpu_rows[t];
    cpu.resize(n);
    for (unsigned j = 0; j < k; ++j)
      for (unsigned r = 0; r < n; ++r)
        cpu[r] =
            std::fma(decoded[std::size_t(j) * n + r], activation[j], cpu[r]);
    ex::HadamardBlocks(cpu);
    for (unsigned r = 0; r < n; ++r)
      cpu[r] *= float(ex::HalfToDouble(bank.svh[r]));
  }
  for (unsigned count : {64U, 65U, 2048U, 2049U}) {
    auto* output = buffers.Make<float>(count * n + 8);
    Check(hipMemset(output, 0xFF, count * n * sizeof(float)));
    Check(hipMemset(output + count * n, 0x7F, 8 * sizeof(float)));
    const std::vector<gufo::hip::Exl3GemmProblem> problem{
        {weight.trellis, weight.svh, x, output, count, 0}};
    gufo::hip::LaunchExl3PrefillGemmGrouped(buffers.Copy(problem), 1, count, k,
                                            n, weight.rate, weight.codebook,
                                            false, nullptr);
    const auto actual = Access::Read<float>(output, count * n);
    // The independent CPU matrix is reused at each batch boundary.
    for (unsigned t = 0; t < count; ++t) {
      const auto baseline = std::span(expected).subspan(t * n, n);
      const auto candidate = std::span(actual).subspan(t * n, n);
      const auto& cpu = cpu_rows[t];
      const double bound = std::ldexp(double(k) / 16, -23);
      Near(baseline, cpu, bound, "narrow indexer vs CPU");
      Near(candidate, cpu, bound, "grouped indexer vs CPU");
    }
    for (auto word : Access::Read<std::uint32_t>(output + count * n, 8))
      Require(word == 0x7F7F7F7FU, "singleton indexer overwrote its guard");
  }
}

void DensePrefillProjection() {
  BeginCase("executor grouped K7 dense X3, slices and chunk bits");
  constexpr unsigned rows = 65, k = 256;
  MtpExecutorFixture f(rows, 640);
  auto& exec = *f.exec;
  using Access = gpu::ExecutorTestAccess;
  Bank q(f.buffers, k, 128, 7, 1, 17);
  Bank key(f.buffers, k, 640, 7, 1, 23);
  Bank value(f.buffers, k, 640, 7, 1, 71);
  const std::array<Bank*, 3> banks{&q, &key, &value};
  const auto input = Input(rows * k);
  auto* x = f.buffers.Copy(input);
  std::array<float*, 3> output{}, second{};
  for (unsigned i = 0; i < banks.size(); ++i) {
    output[i] = f.buffers.Make<float>(rows * banks[i]->n + 8);
    second[i] = f.buffers.Make<float>(rows * banks[i]->n + 8);
  }
  std::string error;
  const auto queue = [&](unsigned first, unsigned count, const auto& dst) {
    Require(Access::DensePrefill(exec, {&q.weight, &key.weight, &value.weight},
                                 {dst[0] + first * q.n, dst[1] + first * key.n,
                                  dst[2] + first * value.n},
                                 x + first * k, count, &error),
            error);
  };
  const auto download = [&](const auto& dst) {
    std::array<std::vector<float>, 3> result;
    Check(hipStreamSynchronize(exec.stream()));
    for (unsigned i = 0; i < banks.size(); ++i) {
      result[i] = Access::Read<float>(dst[i], rows * banks[i]->n);
      Require(std::ranges::all_of(result[i],
                                  [](float v) { return std::isfinite(v); }),
              "dense X3 left unwritten or nonfinite outputs");
      Require(Access::Read<std::uint32_t>(dst[i] + rows * banks[i]->n, 1)[0] ==
                  0x7F7F7F7FU,
              "dense X3 overwrote its output guard");
    }
    return result;
  };
  const auto poison = [&](const auto& dst) {
    for (unsigned i = 0; i < banks.size(); ++i) {
      Check(hipMemset(dst[i], 0xFF, rows * banks[i]->n * sizeof(float)));
      Check(hipMemset(dst[i] + rows * banks[i]->n, 0x7F, 8 * sizeof(float)));
    }
  };
  const auto project = [&](unsigned chunk) {
    poison(output);
    Require(exec.BeginMtpCycleDiagnostics(&error), error);
    for (unsigned first = 0; first < rows; first += chunk)
      queue(first, std::min(chunk, rows - first), output);
    gpu::Executor::MtpCycleDiagnostics d;
    Require(exec.EndMtpCycleDiagnostics(0, 0, &d, &error), error);
    const auto groups = (rows + chunk - 1) / chunk;
    Require(d.prefill_dense_rows == 3 * rows &&
                d.prefill_dense_rotation_groups == groups &&
                d.prefill_dense_gemm_groups == 2 * groups,
            "shared-input rotations or equal-N GEMMs were not grouped");
    return download(output);
  };
  const double bound = std::ldexp(double(k / 16), -23);
  std::array<std::vector<float>, 3> expected;
  for (unsigned i = 0; i < banks.size(); ++i)
    expected[i] = banks[i]->ReferenceRows(input, true);
  for (unsigned chunk : {rows, 1U, 3U, 8U, 9U, 32U, 33U, 64U}) {
    const auto actual = project(chunk);
    for (unsigned i = 0; i < banks.size(); ++i)
      Near(actual[i], expected[i], bound,
           "dense X3 CPU check chunk=" + std::to_string(chunk));
  }
  const auto check_slice = [&](std::span<const float> actual, unsigned begin,
                               unsigned width) {
    std::vector<float> slice(rows * width);
    for (unsigned row = 0; row < rows; ++row)
      std::copy_n(expected[1].data() + row * key.n + begin, width,
                  slice.data() + row * width);
    Near(actual, slice, bound, "dense indexer slice against CPU");
  };
  // Two descriptor uploads are queued before either GEMM completes. Host
  // mapped tables reused without stream ordering would leave output poisoned.
  poison(output);
  poison(second);
  queue(0, rows, output);
  queue(0, rows, second);
  const auto a = download(output), b = download(second);
  for (unsigned i = 0; i < banks.size(); ++i) {
    Near(a[i], expected[i], bound, "first queued descriptor group");
    Near(b[i], expected[i], bound, "second queued descriptor group");
  }
  // Production indexer Q/K are views of a 640-column parent. Require exact
  // extraction from full X3 output at the allocation boundary, for all tails.
  auto slice = key.weight;
  slice.output_begin = 512;
  slice.rows = 128;
  auto* sliced = f.buffers.Make<float>(rows * slice.rows + 8);
  for (unsigned chunk : {1U, 9U, 33U, 64U, 65U}) {
    Check(hipMemset(sliced, 0xFF, rows * slice.rows * sizeof(float)));
    Check(hipMemset(sliced + rows * slice.rows, 0x7F, 8 * sizeof(float)));
    for (unsigned first = 0; first < rows; first += chunk)
      Require(Access::DensePrefill(exec, {&slice},
                                   {sliced + first * slice.rows}, x + first * k,
                                   std::min(chunk, rows - first), &error),
              error);
    Check(hipStreamSynchronize(exec.stream()));
    const auto actual = Access::Read<float>(sliced, rows * slice.rows);
    check_slice(actual, slice.output_begin, slice.rows);
    Require(Access::Read<std::uint32_t>(sliced + rows * slice.rows, 1)[0] ==
                0x7F7F7F7FU,
            "dense X3 slice overwrote its guard");
  }
  // A prefix uses the wider tile; an unaligned suffix must retain the full
  // parent's 128-channel rotations before extraction.
  for (auto [begin, width] : {std::pair{0U, 512U}, std::pair{513U, 127U}}) {
    auto view = key.weight;
    view.output_begin = begin;
    view.rows = width;
    auto* dst = f.buffers.Make<float>(rows * width + 8);
    for (unsigned chunk : {64U, 65U}) {
      Check(hipMemset(dst, 0xFF, rows * width * sizeof(float)));
      Check(hipMemset(dst + rows * width, 0x7F, 8 * sizeof(float)));
      for (unsigned first = 0; first < rows; first += chunk)
        Require(Access::DensePrefill(exec, {&view}, {dst + first * width},
                                     x + first * k,
                                     std::min(chunk, rows - first), &error),
                error);
      Check(hipStreamSynchronize(exec.stream()));
      const auto actual = Access::Read<float>(dst, rows * width);
      check_slice(actual, begin, width);
      for (auto word : Access::Read<std::uint32_t>(dst + rows * width, 8))
        Require(word == 0x7F7F7F7FU, "output slice overwrote its guard");
    }
  }
  auto query = key.weight;
  query.rows = 512;
  auto* queries = f.buffers.Make<float>(rows * query.rows + 8);
  for (unsigned chunk : {1U, 9U, 33U, 64U, 65U}) {
    Check(hipMemset(queries, 0xFF, rows * query.rows * sizeof(float)));
    Check(hipMemset(queries + rows * query.rows, 0x7F, 8 * sizeof(float)));
    Check(hipMemset(sliced, 0xFF, rows * slice.rows * sizeof(float)));
    Check(hipMemset(sliced + rows * slice.rows, 0x7F, 8 * sizeof(float)));
    Require(exec.BeginMtpCycleDiagnostics(&error), error);
    for (unsigned first = 0; first < rows; first += chunk)
      Require(Access::DensePrefill(
                  exec, {&query, &slice},
                  {queries + first * query.rows, sliced + first * slice.rows},
                  x + first * k, std::min(chunk, rows - first), &error),
              error);
    gpu::Executor::MtpCycleDiagnostics d;
    Require(exec.EndMtpCycleDiagnostics(0, 0, &d, &error), error);
    const auto groups = (rows + chunk - 1) / chunk;
    Require(d.prefill_dense_rows == rows &&
                d.prefill_dense_rotation_groups == groups &&
                d.prefill_dense_gemm_groups == groups,
            "shared indexer slices repeated their parent projection");
    Check(hipStreamSynchronize(exec.stream()));
    for (const auto& [view, dst] :
         {std::pair{&query, queries}, std::pair{&slice, sliced}}) {
      const auto actual = Access::Read<float>(dst, rows * view->rows);
      check_slice(actual, view->output_begin, view->rows);
      Require(Access::Read<std::uint32_t>(dst + rows * view->rows, 1)[0] ==
                  0x7F7F7F7FU,
              "shared indexer slice overwrote its guard");
    }
  }
  auto other_slice = slice;
  other_slice.exl3 = value.weight.exl3;
  Require(!Access::DensePrefill(exec, {&query, &other_slice}, {queries, sliced},
                                x, rows, &error),
          "slices of different parents must not share a projection");
}

void PlainOperandPrecision() {
  BeginCase("plain prefill rounds to FP16; decode retains FP32 cancellation");
  constexpr unsigned rows = 65, k = 128, n = 128;
  MtpExecutorFixture fixture(rows, 128, 6, false, k);
  auto& exec = *fixture.exec;
  std::string error;
  Buffers buffers;
  std::vector<float> input(rows * k), expected(rows * n);
  for (unsigned row = 0; row < rows; ++row) {
    const float difference = std::ldexp(float(1 + row % 7), -17);
    input[row * k] = 1.0F + difference;
    input[row * k + 1] = 1.0F;
    std::fill_n(expected.data() + row * n, n, difference);
  }
  auto* x = buffers.Copy(input);
  auto* y = buffers.Make<float>(rows * n);
  gpu::DeviceTensor plain;
  plain.rows = n;
  plain.cols = k;
  for (auto type : {gufo::core::GgmlType::kF16, gufo::core::GgmlType::kBF16,
                    gufo::core::GgmlType::kF32}) {
    plain.type = type;
    std::vector<float> weights(n * k);
    for (unsigned j = 0; j < n; ++j) {
      weights[j * k] = 1;
      weights[j * k + 1] = -1;
    }
    if (type == gufo::core::GgmlType::kF32) {
      plain.data = buffers.Copy(weights);
    } else {
      std::vector<std::uint16_t> bits(weights.size());
      for (std::size_t j = 0; j < bits.size(); ++j)
        bits[j] = type == gufo::core::GgmlType::kF16
                      ? ex::HalfFromDouble(weights[j])
                      : static_cast<std::uint16_t>(
                            std::bit_cast<std::uint32_t>(weights[j]) >> 16);
      plain.data = buffers.Copy(bits);
    }
    for (unsigned chunk : {1U, 8U, 9U, 32U, 33U, 64U, 65U}) {
      Check(hipMemset(y, 0xFF, rows * n * sizeof(float)));
      for (unsigned first = 0; first < rows; first += chunk)
        gpu::Exl3Projection(plain, x + first * k, y + first * n,
                            std::min(chunk, rows - first), {}, nullptr, false);
      Near(gpu::ExecutorTestAccess::Read<float>(y, rows * n), expected, 0.0,
           "exactly representable F32 cancellation result");
      // Approved prefill contract returns to the pre-66b2d89c FP16 input
      // boundary. These two inputs become identical halves, so their exact
      // dot product is zero; decode above must retain the nonzero FP32 dot.
      // gfx1151 WMMA (f32_16x16x16_f16) does not cancel exactly: 1*1 +
      // (-1)*1 returns -2^-24 (probe: a=(1,-1), b=(1,1) -> -0x1p-24; scaled
      // operands give the same -2^-24 relative residue). Bound the residue
      // by 2^-23 of the absolute product sum (2 here) for every chunk.
      Check(hipMemsetAsync(y, 0xFF, rows * n * sizeof(float), exec.stream()));
      for (unsigned first = 0; first < rows; first += chunk)
        Require(gpu::ExecutorTestAccess::PlainPrefill(
                    exec, plain, x + first * k, y + first * n,
                    std::min(chunk, rows - first), &error),
                error);
      Check(hipStreamSynchronize(exec.stream()));
      const auto cancelled = gpu::ExecutorTestAccess::Read<float>(y, rows * n);
      Require(std::ranges::all_of(
                  cancelled,
                  [](float v) { return std::fabs(v) <= std::ldexp(2.0, -23); }),
              "prefill vs FP16 cancellation oracle within the WMMA residue");
    }
    auto rounded = input;
    for (auto& v : rounded)
      v = float(ex::HalfToDouble(ex::HalfFromDouble(v)));
    auto* hx = buffers.Copy(rounded);
    gpu::Exl3Projection(plain, hx, y, rows, {}, nullptr, false);
    const auto narrowed = gpu::ExecutorTestAccess::Read<float>(y, rows * n);
    Require(std::ranges::all_of(narrowed, [](float v) { return v == 0; }),
            "witness must expose FP16 input's loss of the nonzero dot product");
  }
  // F32 weights are omitted from the uploader's half-weight width bound.
  // A valid wide F32 HC input still needs narrowing scratch from the model
  // geometry, rather than rejecting it against that narrower metadata.
  const unsigned wide_k = fixture.config.HcDim();
  gpu::DeviceTensor wide;
  wide.type = gufo::core::GgmlType::kF32;
  wide.rows = n;
  wide.cols = wide_k;
  wide.data = buffers.Copy(std::vector<float>(n * wide_k, 0.25F));
  auto* wide_x = buffers.Copy(std::vector<float>(rows * wide_k, 0.25F));
  Require(wide_k > fixture.model->max_half_cols(), "F32 HC capacity witness");
  Require(gpu::ExecutorTestAccess::PlainPrefill(exec, wide, wide_x, y, rows,
                                                &error),
          error);
  Check(hipStreamSynchronize(exec.stream()));
  Near(gpu::ExecutorTestAccess::Read<float>(y, rows * n),
       std::vector<float>(rows * n, wide_k * 0.0625F),
       std::ldexp(double(wide_k) / 16, -23),
       "wide F32 HC prefill scratch and CPU oracle");
}

void PlainPrefillHalf() {
  BeginCase("plain FP16 WMMA chunks against rounded CPU products");
  using gufo::core::GgmlType;
  using Access = gpu::ExecutorTestAccess;
  constexpr unsigned rows = 129;
  std::mt19937 rng(0xF316A11U);
  std::uniform_real_distribution<float> random(-0.125F, 0.125F);
  for (const auto [k, n] :
       {std::pair{128U, 33U}, std::pair{320U, 128U}, std::pair{10240U, 320U},
        std::pair{320U, 10240U}, std::pair{67U, 33U}})
    for (auto type : {GgmlType::kF16, GgmlType::kBF16, GgmlType::kF32}) {
      if (type != GgmlType::kF16 && (k == 10240 || n == 10240))
        continue;
      BeginCase("plain FP16 WMMA k=" + std::to_string(k) +
                " n=" + std::to_string(n) +
                " type=" + std::to_string(static_cast<unsigned>(type)));
      Buffers buffers;
      std::vector<float> input(rows * k), weights(n * k);
      for (auto& v : input)
        v = random(rng);
      for (auto& v : weights)
        v = random(rng);
      const void* w = nullptr;
      const auto wt = type == GgmlType::kF16    ? gpu::WeightType::kF16
                      : type == GgmlType::kBF16 ? gpu::WeightType::kBF16
                                                : gpu::WeightType::kF32;
      if (type == GgmlType::kF32) {
        w = buffers.Copy(weights);
      } else {
        std::vector<std::uint16_t> bits(weights.size());
        for (std::size_t i = 0; i < bits.size(); ++i) {
          bits[i] = type == GgmlType::kF16
                        ? ex::HalfFromDouble(weights[i])
                        : std::bit_cast<std::uint32_t>(weights[i]) >> 16;
          weights[i] = type == GgmlType::kF16
                           ? float(ex::HalfToDouble(bits[i]))
                           : std::bit_cast<float>(std::uint32_t{bits[i]} << 16);
        }
        w = buffers.Copy(bits);
      }
      // WMMA consumes these rounded operands. The F64 oracle includes both
      // FP16 boundaries; its 1e-5 bar measures accumulation, not input loss.
      for (auto& v : weights)
        v = float(ex::HalfToDouble(ex::HalfFromDouble(v)));
      auto rounded = input;
      for (auto& v : rounded)
        v = float(ex::HalfToDouble(ex::HalfFromDouble(v)));
      auto* x = buffers.Copy(input);
      auto* half = buffers.Make<std::uint16_t>(input.size());
      gpu::NarrowActivations(x, half, false, input.size(), nullptr);
      auto* y = buffers.Make<float>(rows * n + 8);
      const auto gemm = gpu::ResolvePlainPrefill(wt);
      const auto project = [&](unsigned chunk) {
        Check(hipMemset(y, 0xA5, (rows * n + 8) * sizeof(float)));
        for (unsigned first = 0; first < rows; first += chunk)
          Require(gemm(w, reinterpret_cast<const __half*>(half + first * k),
                       y + first * n, std::min(chunk, rows - first), n, k,
                       nullptr, nullptr),
                  "plain FP16 WMMA shape supported");
        const auto guard = Access::Read<std::uint32_t>(y + rows * n, 8);
        Require(
            std::ranges::all_of(guard, [](auto v) { return v == 0xA5A5A5A5U; }),
            "plain FP16 WMMA preserves ragged output guard");
        return Access::Read<float>(y, rows * n);
      };
      const auto bulk = project(rows);
      std::vector<std::vector<float>> cpu(rows);
      const double bound = std::max(1e-5, std::ldexp(double(k) / 16, -23));
      for (unsigned chunk : {1U, 8U, 9U, 32U, 33U, 64U, 65U, 128U}) {
        const auto got = project(chunk);
        for (unsigned r = 0; r < rows; ++r) {
          const auto a = std::span(bulk).subspan(r * n, n),
                     b = std::span(got).subspan(r * n, n);
          if (r && r + 1 != rows &&
              std::equal(a.begin(), a.end(), b.begin(), [](float x, float y) {
                return std::isfinite(x) && x == y;
              }))
            continue;
          if (cpu[r].empty()) {
            cpu[r].resize(n);
            for (unsigned j = 0; j < n; ++j) {
              double dot = 0;
              for (unsigned i = 0; i < k; ++i)
                dot += double(weights[j * k + i]) * rounded[r * k + i];
              cpu[r][j] = float(dot);
            }
          }
          Near(a, cpu[r], bound, "bulk FP16 WMMA vs CPU");
          Near(b, cpu[r], bound, "chunked FP16 WMMA vs CPU");
        }
      }
    }
}

void PlainPrefillStable() {
  BeginCase("tiled plain prefill and SmallGemm vs CPU");
  using gufo::core::GgmlType;
  using Access = gpu::ExecutorTestAccess;
  constexpr unsigned rows = 65, n = 33;
  std::mt19937 rng(0xF3316U);
  std::uniform_real_distribution<float> random(-0.125F, 0.125F);
  // k=512 selects the reference's vector-load specialization for <=8 rows;
  // ragged k exercises the masked-step break and partial four-element step.
  for (unsigned k : {1U, 127U, 128U, 129U, 132U, 512U})
    for (auto type : {GgmlType::kF16, GgmlType::kBF16, GgmlType::kF32}) {
      Buffers buffers;
      std::vector<float> input(rows * k), weights(n * k);
      for (auto& v : input)
        v = random(rng);
      for (auto& v : weights)
        v = random(rng);
      const void* w = nullptr;
      gpu::WeightType wt = gpu::WeightType::kF32;
      if (type == GgmlType::kF32) {
        w = buffers.Copy(weights);
      } else {
        wt = type == GgmlType::kF16 ? gpu::WeightType::kF16
                                    : gpu::WeightType::kBF16;
        std::vector<std::uint16_t> bits(weights.size());
        for (std::size_t i = 0; i < bits.size(); ++i) {
          bits[i] = type == GgmlType::kF16
                        ? ex::HalfFromDouble(weights[i])
                        : std::bit_cast<std::uint32_t>(weights[i]) >> 16;
          weights[i] = type == GgmlType::kF16
                           ? float(ex::HalfToDouble(bits[i]))
                           : std::bit_cast<float>(std::uint32_t{bits[i]} << 16);
        }
        w = buffers.Copy(bits);
      }
      auto* x = buffers.Copy(input);
      auto* baseline = buffers.Make<float>(rows * n);
      auto* y = buffers.Make<float>(rows * n + 8);
      for (unsigned r = 0; r < rows; ++r)
        gpu::SmallGemm(w, wt, x + r * k, baseline + r * n, 1, n, k, nullptr);
      const auto scalar = Access::Read<float>(baseline, rows * n);
      std::vector<float> oracle(rows * n);
      for (unsigned r = 0; r < rows; ++r)
        for (unsigned j = 0; j < n; ++j) {
          double dot = 0;
          for (unsigned i = 0; i < k; ++i)
            dot += double(weights[j * k + i]) * input[r * k + i];
          oracle[r * n + j] = float(dot);
        }
      Near(scalar, oracle, 1e-5, "plain stable vs independent FP64");
      for (unsigned chunk : {1U, 8U, 9U, 15U, 16U, 17U, 32U, 33U, 64U, 65U}) {
        Check(hipMemset(y, 0xA5, (rows * n + 8) * sizeof(float)));
        for (unsigned first = 0; first < rows; first += chunk) {
          const auto count = std::min(chunk, rows - first);
          gpu::SmallGemm(w, wt, x + first * k, baseline + first * n, count, n,
                         k, nullptr);
          gufo::hip::gemm::ProjectFp32(type, w, x + first * k, y + first * n,
                                       count, n, k, nullptr);
        }
        Near(Access::Read<float>(baseline, rows * n), oracle, 1e-5,
             "grouped stable vs CPU");
        Near(Access::Read<float>(y, rows * n), oracle, 1e-5,
             "tiled stable vs CPU");
        const auto guard = Access::Read<std::uint32_t>(y + rows * n, 8);
        Require(
            std::ranges::all_of(guard, [](auto v) { return v == 0xA5A5A5A5U; }),
            "tiled plain ragged output overwrote guard");
      }
    }
  // Padding an entirely invalid step with FMAs can turn an underflowed -0
  // partial into +0. Compare the live reference, including its signed bytes.
  Buffers buffers;
  constexpr unsigned k = 132;
  auto* w = buffers.Copy(std::vector<float>(n * k, -0x1p-100F));
  auto* x = buffers.Copy(std::vector<float>(rows * k, 0x1p-100F));
  auto* baseline = buffers.Make<float>(rows * n);
  auto* y = buffers.Make<float>(rows * n);
  gpu::SmallGemm(w, gpu::WeightType::kF32, x, baseline, rows, n, k, nullptr);
  gufo::hip::gemm::ProjectFp32(GgmlType::kF32, w, x, y, rows, n, k, nullptr);
  for (const auto* device : {baseline, y})
    Require(std::ranges::all_of(Access::Read<float>(device, rows * n),
                                [](float value) { return value == 0; }),
            "underflowed chain must round to zero");

  // Explicit zeros and exactly representable subnormal results.
  constexpr unsigned special_rows = 9, special_n = 8;
  constexpr std::array<float, 4> zero_operands{0.0F, -0.0F, 1.0F, -1.0F};
  for (unsigned special_k : {133U, 320U, 512U})
    for (auto type : {GgmlType::kF16, GgmlType::kBF16, GgmlType::kF32})
      for (unsigned mode = 0; mode < 3; ++mode) {
        Buffers special;
        std::vector<float> weights(special_n * special_k);
        std::vector<float> input(special_rows * special_k);
        std::vector<float> expected(special_rows * special_n);
        for (unsigned j = 0; j < special_n; ++j) {
          if (mode == 0) {
            std::fill_n(weights.data() + j * special_k, special_k,
                        zero_operands[j % zero_operands.size()]);
          } else {
            // Normal * normal = 2^-130, then subnormal * 1 = 2^-130.
            // Only the final K element contributes, so the result stays
            // subnormal even after the wave reduction, with an exact oracle.
            weights[(j + 1) * special_k - 1] =
                (j % 2 ? -1.0F : 1.0F) * (mode == 1 ? 0x1p-12F : 1.0F);
          }
        }
        for (unsigned r = 0; r < special_rows; ++r) {
          const float value = mode == 0
                                  ? zero_operands[r % zero_operands.size()]
                                  : (r % 2 ? -1.0F : 1.0F) *
                                        (mode == 1 ? 0x1p-118F : 0x1p-130F);
          std::fill_n(input.data() + r * special_k, special_k, value);
          for (unsigned j = 0; j < special_n; ++j)
            expected[r * special_n + j] =
                mode == 0 ? float(special_k) * value * zero_operands[j % 4]
                          : (r % 2 == j % 2 ? 1.0F : -1.0F) * 0x1p-130F;
        }
        const void* sw = nullptr;
        const auto wt = type == GgmlType::kF16    ? gpu::WeightType::kF16
                        : type == GgmlType::kBF16 ? gpu::WeightType::kBF16
                                                  : gpu::WeightType::kF32;
        if (type == GgmlType::kF32) {
          sw = special.Copy(weights);
        } else {
          std::vector<std::uint16_t> bits(weights.size());
          for (std::size_t i = 0; i < bits.size(); ++i)
            bits[i] = type == GgmlType::kF16
                          ? ex::HalfFromDouble(weights[i])
                          : std::bit_cast<std::uint32_t>(weights[i]) >> 16;
          sw = special.Copy(bits);
        }
        auto* sx = special.Copy(input);
        auto* reference = special.Make<float>(special_rows * special_n);
        auto* tiled = special.Make<float>(special_rows * special_n);
        for (unsigned width : {8U, 9U}) {
          Check(hipMemset(reference, 0xA5,
                          special_rows * special_n * sizeof(float)));
          Check(
              hipMemset(tiled, 0xA5, special_rows * special_n * sizeof(float)));
          gpu::SmallGemm(sw, wt, sx, reference, width, special_n, special_k,
                         nullptr);
          gufo::hip::gemm::ProjectFp32(type, sw, sx, tiled, width, special_n,
                                       special_k, nullptr);
          const auto actual = Access::Read<float>(tiled, width * special_n);
          const auto label = "plain special mode=" + std::to_string(mode) +
                             " k=" + std::to_string(special_k) +
                             " width=" + std::to_string(width);
          for (const auto& values :
               {actual, Access::Read<float>(reference, width * special_n)})
            Require(std::equal(values.begin(), values.end(), expected.begin()),
                    label + " exact CPU value");
        }
      }
}

void PrefillScratchEstimate() {
  BeginCase("host EXL3 prefill scratch estimate");
  q::Config c;
  c.num_experts = 512;
  c.num_experts_used = 10;
  c.hidden_size = 2560;
  c.expert_ff = 640;
  std::string error;
  const auto chunk =
      gpu::Executor::EstimateExl3PrefillScratchBytes(c, 4096, &error);
  const auto through =
      gpu::Executor::EstimateExl3PrefillScratchBytes(c, 4224, &error);
  // The census includes inverse slots and 1144 / 1164 bucket descriptors.
  // Each active expert consumes one assignment before filling extra tiles.
  Require(chunk == 629652904, "4096-row additional scratch byte count");
  Require(through == 649329304, "4224-row tail-capacity scratch byte count");
  std::cout << "MEMORY EXL3 prefill P4096=" << chunk
            << " bytes P4224=" << through << " bytes\n";
  Require(gpu::Executor::EstimateExl3PrefillScratchBytes(c, 0, &error) == 0 &&
              !error.empty(),
          "zero-row scratch must be rejected");
  Require(
      gpu::Executor::EstimateExl3PrefillScratchBytes(c, 1000000, &error) == 0,
      "device bucket grid limit must be enforced");
  Require(gpu::Executor::EstimateExl3PrefillScratchBytes(c, 0xFFFFFFFFU,
                                                         &error) == 0,
          "assignment counter overflow must be rejected");
  c.num_experts_used = c.num_experts + 1;
  Require(gpu::Executor::EstimateExl3PrefillScratchBytes(c, 1, &error) == 0,
          "invalid used-expert count must be rejected");
}

void ExecutorPrefillExperts() {
  BeginCase("executor X3 prefill dispatch and chunk bits, F=640");
  constexpr unsigned rows = 65;
  MtpExecutorFixture f(rows, 640, 7);
  auto& exec = *f.exec;
  const auto& c = f.config;
  using Access = gpu::ExecutorTestAccess;
  const auto& pp = Access::PrefillScratch(exec);
  const auto assignments = rows * c.num_experts_used;
  // One bucket per nonempty expert, plus one per further full 64-row tile;
  // the maximum puts every extra assignment in one expert.
  const auto active = std::min(assignments, c.num_experts);
  Require(pp.max_assignments == assignments &&
              pp.max_buckets == active + (assignments - active) / 64,
          "executor bucket capacities differ from production 64-row plan");
  Require(exec.exl3_prefill_scratch_bytes() ==
              gpu::Executor::EstimateExl3PrefillScratchBytes(c, rows),
          "allocated prefill bytes differ from host estimate");
  Require(Access::PrefillBorrowsStage(exec, 0) &&
              Access::PrefillBorrowsStage(exec, 1) &&
              Access::PrefillBorrowsStage(exec, rows - 1),
          "prefill gate/up must borrow the current RowScratch stage view");
  // Check all live slabs, including borrowed gate/up and assignment output.
  // An alias can appear to work for a single expert, then fail under scatter.
  const std::vector<std::pair<const void*, std::size_t>> slabs{
      {pp.offsets, (c.num_experts + 1) * sizeof(std::uint32_t)},
      {pp.slots, assignments * sizeof(std::int32_t)},
      {pp.buckets, pp.max_buckets * sizeof(gpu::Exl3ExpertBucket)},
      {pp.bucket_count, sizeof(std::uint32_t)},
      {pp.input, assignments * std::max(c.hidden_size, c.expert_ff) *
                     sizeof(std::uint16_t)},
      {pp.gate, assignments * c.expert_ff * sizeof(float)},
      {pp.up, assignments * c.expert_ff * sizeof(float)},
      {pp.out, assignments * c.hidden_size * sizeof(float)},
      {pp.down_exponents, assignments * sizeof(std::int32_t)},
      {Access::RoutedOutput(exec),
       assignments * c.hidden_size * sizeof(float)}};
  for (std::size_t i = 0; i < slabs.size(); ++i) {
    Require(slabs[i].first != nullptr, "executor omitted a prefill slab");
    const auto a = reinterpret_cast<std::uintptr_t>(slabs[i].first);
    for (std::size_t j = 0; j < i; ++j) {
      const auto b = reinterpret_cast<std::uintptr_t>(slabs[j].first);
      Require(a + slabs[i].second <= b || b + slabs[j].second <= a,
              "executor prefill scratch slabs overlap");
    }
  }
  std::vector<std::int32_t> tokens(rows);
  for (unsigned r = 0; r < rows; ++r)
    tokens[r] = 1 + (r * 17) % (c.vocab_size - 1);
  std::string error;
  const auto prefill = [&](unsigned chunk) {
    auto session = exec.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      128, &error);
    Require(session != nullptr, error);
    std::vector<float> logits(c.vocab_size);
    std::vector<float> hidden(std::size_t{rows} * c.HcDim());
    std::uint64_t dense_rows = 0, rotations = 0, gemms = 0;
    Require(exec.BeginMtpCycleDiagnostics(&error), error);
    for (unsigned first = 0; first < rows; first += chunk) {
      const auto count = std::min(chunk, rows - first);
      const bool sparse = first + count > c.indexer_top_k;
      // Q/K/V rotate together, K/V share one GEMM; shared gate/up share
      // both. Indexer Q runs for every row of a sparse call. This exact
      // count catches reverting either caller grouping to separate Dense.
      dense_rows += (std::uint64_t{8} + sparse) * count;
      rotations += 5 + sparse;
      gemms += 6 + sparse;
      Require(
          exec.Forward(*session, std::span(tokens).subspan(first, count), 0,
                       nullptr, gpu::Executor::ForwardMode::kPrefill, &error),
          error);
      // n_logits=0 disables final-query attention pruning; fewer than 128
      // rows disables the FFN skip. Compare every fully computed residual,
      // then replay the one-row head without changing those residuals.
      const auto residual = Access::PrefillResiduals(exec, count);
      std::copy(residual.begin(), residual.end(),
                hidden.begin() + std::size_t{first} * c.HcDim());
      Require(exec.ReplayOutputHead(count, logits, &error), error);
    }
    gpu::Executor::MtpCycleDiagnostics d;
    Require(exec.EndMtpCycleDiagnostics(0, 0, &d, &error), error);
    Require(d.prefill_expert_rows == rows * c.num_layers &&
                d.prefill_expert_buckets != 0 && d.scaled_down_rows == 0,
            "kPrefill did not dispatch bucketed experts for every row, "
            "including tails");
    Require(d.prefill_dense_rows == dense_rows &&
                d.prefill_dense_rotation_groups == rotations &&
                d.prefill_dense_gemm_groups == gemms &&
                d.prefill_plain_rows != 0,
            "real prefill must group Q/K/V and gate/up, dispatch dense X3, and "
            "dispatch plain operands through FP16 WMMA");
    Require(d.prefill_plain_half_rows == d.prefill_plain_rows &&
                d.prefill_plain_half_rows != 0,
            "every EXL3 plain prefill row must dispatch FP16 WMMA");
    Require(std::ranges::all_of(
                logits, [](float value) { return std::isfinite(value); }),
            "prefill logits are not finite");
    return std::pair{logits, hidden};
  };
  ExecutorOracle oracle(f);
  const auto expected = oracle.Forward(tokens);
  for (unsigned chunk : {rows, 1U, 3U, 8U, 9U, 32U, 33U, 64U}) {
    const auto [logits, hidden] = prefill(chunk);
    oracle.CheckRows(logits, std::span(expected.logits).last(c.vocab_size),
                     c.vocab_size, "prefill logits");
    oracle.CheckRows(hidden, expected.hidden, c.HcDim(), "prefill residual");
  }

  // Exercise the allocated scaled-down path through a real decode forward,
  // including the executor's 64+1 partition and expert_ff > 2 * hidden.
  const auto& routed = Access::RoutedScratch(exec);
  Require(routed.down_exponents != nullptr,
          "executor omitted decode down exponents");
  Check(hipMemset(routed.down_exponents, 0x7F,
                  64 * c.num_experts_used * sizeof(std::int32_t)));
  auto decode =
      exec.CreateSession(gufo::core::SessionMode::kAutoregressive, 128, &error);
  Require(decode != nullptr, error);
  std::vector<float> logits(c.vocab_size);
  Require(exec.BeginMtpCycleDiagnostics(&error), error);
  Require(exec.Forward(*decode, tokens, 1, logits.data(),
                       gpu::Executor::ForwardMode::kDecode, &error),
          error);
  gpu::Executor::MtpCycleDiagnostics d;
  Require(exec.EndMtpCycleDiagnostics(0, 0, &d, &error), error);
  Require(d.scaled_down_rows == assignments && d.prefill_expert_rows == 0,
          "decode did not dispatch scaled routed down across 64+1 rows");
  Require(d.prefill_dense_rows == 0 && d.prefill_plain_rows == 0 &&
              d.prefill_plain_half_rows == 0,
          "decode incorrectly entered prefill dense dispatch");
  const auto exponents = Access::Read<std::int32_t>(routed.down_exponents,
                                                    64 * c.num_experts_used);
  Require(
      std::ranges::all_of(exponents, [](auto e) { return e >= -1 && e <= 10; }),
      "scaled-down dispatch did not overwrite poisoned exponents");

  // Isolate the actual production X3 operator from the other transformer
  // stages, using the very same persistent executor allocations and tile.
  // Model-like expert inputs (normalized rows, |x| up to 1). At Input()'s
  // 1/32 scale most activations are FP16 subnormals, which the FP16 down
  // input stores before its power-of-two renormalization.
  auto input = Input(rows * c.hidden_size);
  for (auto& value : input)
    value *= 32;
  auto* x = f.buffers.Copy(input);
  auto* y = f.buffers.Make<float>(std::size_t{assignments} * c.hidden_size + 8);
  for (bool shared : {false, true}) {
    std::vector<std::int32_t> ids(assignments);
    for (unsigned r = 0; r < rows; ++r)
      for (unsigned j = 0; j < c.num_experts_used; ++j)
        ids[r * c.num_experts_used + j] = shared ? j : (r + j) % c.num_experts;
    auto* id = f.buffers.Copy(ids);
    // Production prefill keeps the raw down dots packed and restores them in
    // the weighted combine (Exl3PrefillExpertsRaw + Exl3PrefillCombine).
    // Distinct slot weights keep each assignment visible in its token row;
    // the shared expert adds zero.
    std::vector<float> weights(assignments);
    for (unsigned slot = 0; slot < assignments; ++slot)
      weights[slot] = float(slot % c.num_experts_used + 1) / c.num_experts_used;
    auto* w = f.buffers.Copy(weights);
    auto* zeros = f.buffers.Copy(std::vector<float>(rows * c.hidden_size));
    auto* gates = f.buffers.Copy(std::vector<float>(rows));
    const auto project = [&](unsigned chunk) {
      // NaN payload poison catches omitted writes; the separate finite
      // bit-pattern guard detects writes past the token rows.
      Check(hipMemset(y, 0xFF,
                      std::size_t{rows} * c.hidden_size * sizeof(float)));
      Check(hipMemset(y + std::size_t{rows} * c.hidden_size, 0x7F,
                      8 * sizeof(float)));
      for (unsigned first = 0; first < rows; first += chunk) {
        const auto count = std::min(chunk, rows - first);
        const auto slot = std::size_t{first} * c.num_experts_used;
        gpu::Exl3PrefillExpertsRaw(f.model->layers()[0],
                                   x + first * c.hidden_size, id + slot, count,
                                   c.num_experts_used, 64, pp, exec.stream());
        gpu::Exl3PrefillCombine(
            f.model->layers()[0], pp, id + slot, count, c.num_experts_used,
            w + slot, zeros + first * c.hidden_size, gates + first, 1,
            y + std::size_t{first} * c.hidden_size, exec.stream());
      }
      Check(hipStreamSynchronize(exec.stream()));
      const auto output =
          Access::Read<float>(y, std::size_t{rows} * c.hidden_size);
      Require(std::ranges::all_of(
                  output, [](float value) { return std::isfinite(value); }),
              "X3 expert output is not finite");
      Require(
          std::ranges::any_of(output, [](float value) { return value != 0; }),
          "X3 expert fixture must produce nonzero output");
      Require(Access::Read<std::uint32_t>(y + std::size_t{rows} * c.hidden_size,
                                          1)[0] == 0x7F7F7F7FU,
              "X3 expert output overwrote its guard");
      return output;
    };
    const auto& l = oracle.weights.layers[0];
    std::vector<float> reference(rows * c.hidden_size), gate(c.expert_ff),
        up(c.expert_ff), down(c.hidden_size);
    for (unsigned slot = 0; slot < assignments; ++slot) {
      const auto token = slot / c.num_experts_used;
      auto row = std::span(input).subspan(token * c.hidden_size, c.hidden_size);
      q::cpu::MatVec(l.ffn_gate_exps, ids[slot], row, gate);
      q::cpu::MatVec(l.ffn_up_exps, ids[slot], row, up);
      for (unsigned j = 0; j < c.expert_ff; ++j)
        gate[j] = q::cpu::Silu(gate[j]) * up[j];
      q::cpu::MatVec(l.ffn_down_exps, ids[slot], gate, down);
      for (unsigned j = 0; j < c.hidden_size; ++j)
        reference[token * c.hidden_size + j] += weights[slot] * down[j];
    }
    oracle.CheckRows(project(rows), reference, c.hidden_size,
                     "full expert prefill");
    if (shared)
      Require(
          Access::Read<std::uint32_t>(pp.bucket_count, 1)[0] ==
              c.num_experts_used,
          "shared history must create one 65-row hot-expert bucket for each "
          "selected expert");
    for (unsigned chunk : {1U, 3U, 8U, 9U, 32U, 33U, 64U})
      oracle.CheckRows(project(chunk), reference, c.hidden_size,
                       "X3 expert operator chunks=" + std::to_string(chunk));
  }
}

void ExecutorPrefillFinalTail() {
  BeginCase("EXL3 final-layer prefill tail routing IDs");
  constexpr unsigned rows = 225;
  MtpExecutorFixture f(rows, 640, 7, false, 0, 256);
  auto& exec = *f.exec;
  std::vector<std::int32_t> tokens(rows);
  for (unsigned r = 0; r < rows; ++r)
    tokens[r] = 1 + (r * 17) % (f.config.vocab_size - 1);
  std::string error;
  const auto prefill = [&](unsigned chunk) {
    auto session = exec.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      256, &error);
    Require(session != nullptr, error);
    std::vector<float> logits(f.config.vocab_size);
    Require(exec.BeginMtpCycleDiagnostics(&error), error);
    for (unsigned first = 0; first < rows; first += chunk) {
      const auto count = std::min(chunk, rows - first);
      Require(exec.Forward(*session, std::span(tokens).subspan(first, count), 1,
                           logits.data(), gpu::Executor::ForwardMode::kPrefill,
                           &error),
              error);
    }
    gpu::Executor::MtpCycleDiagnostics d;
    Require(exec.EndMtpCycleDiagnostics(0, 0, &d, &error), error);
    Require(d.prefill_expert_rows == (chunk == rows ? 97U : rows),
            "prefill tail fixture did not exercise the FFN skip");
    return logits;
  };
  // The 225-row call skips 128 final-layer FFN rows and shifts RowScratch
  // to its 97-row tail. The 64-row chunks compute all FFN rows, with a fresh
  // router/inverse map per chunk. Their final logits must still be exact.
  ExecutorOracle oracle(f);
  const auto expected = oracle.Forward(tokens);
  for (unsigned chunk : {rows, 64U})
    oracle.CheckRows(prefill(chunk),
                     std::span(expected.logits).last(f.config.vocab_size),
                     f.config.vocab_size, "final-layer RowScratch tail");
}

namespace {

void ExecutorGdnPrefillCase(bool linear_only) {
  BeginCase(
      linear_only
          ? "isolated GDN output and state before attention"
          : "executor linear GDN dense X3 wiring and 1/64/65 chunk states");
  constexpr unsigned rows = 65;
  // A genuine linear layer followed by attention keeps the resident model
  // geometry valid and observes the GDN output through its downstream consumer.
  MtpExecutorFixture f(rows, 640, 7, true);
  auto& exec = *f.exec;
  const auto& c = f.config;
  using Access = gpu::ExecutorTestAccess;
  Require(c.IsLinearLayer(0) && f.model->layers()[0].linear &&
              (linear_only || !f.model->layers()[1].linear),
          "GDN fixture must execute its real linear layer");
  std::vector<std::int32_t> tokens(rows);
  for (unsigned r = 0; r < rows; ++r)
    tokens[r] = 1 + (r * 17) % (c.vocab_size - 1);
  std::string error;
  struct Result {
    std::vector<float> hidden, logits, conv, recurrent;
  };
  const auto run = [&](unsigned chunk) {
    auto session = exec.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      128, &error);
    Require(session != nullptr, error);
    Result result{std::vector<float>(std::size_t{rows} * c.HcDim()),
                  std::vector<float>(c.vocab_size),
                  {},
                  {}};
    std::uint64_t dense_rows = 0, rotations = 0, gemms = 0;
    Require(exec.BeginMtpCycleDiagnostics(&error), error);
    for (unsigned first = 0; first < rows; first += chunk) {
      const auto count = std::min(chunk, rows - first);
      const bool sparse = first + count > c.indexer_top_k;
      // GDN: QKV/Z grouped rotation (two unequal-N GEMMs), output,
      // shared gate/up and shared down = 6 projection rows, 4 rotations,
      // 5 GEMMs. Add the existing attention layer's exact totals.
      dense_rows += (linear_only ? 6 : std::uint64_t{14} + sparse) * count;
      rotations += linear_only ? 4 : 9 + sparse;
      gemms += linear_only ? 5 : 11 + sparse;
      Require(linear_only
                  ? Access::PrefillLinearOnly(
                        exec, *session, std::span(tokens).subspan(first, count),
                        &error)
                  : exec.Forward(
                        *session, std::span(tokens).subspan(first, count), 0,
                        nullptr, gpu::Executor::ForwardMode::kPrefill, &error),
              error);
      // Disable final-query pruning (n_logits=0); all65 rows fit below the
      // final FFN skip. Preserve every row before scratch is reused.
      const auto hidden = Access::PrefillResiduals(exec, count);
      std::copy(hidden.begin(), hidden.end(),
                result.hidden.begin() + std::size_t{first} * c.HcDim());
      Require(exec.ReplayOutputHead(count, result.logits, &error), error);
    }
    gpu::Executor::MtpCycleDiagnostics d;
    Require(exec.EndMtpCycleDiagnostics(0, 0, &d, &error), error);
    Require(d.prefill_dense_rows == dense_rows &&
                d.prefill_dense_rotation_groups == rotations &&
                d.prefill_dense_gemm_groups == gemms,
            "GDN QKV/Z grouping or output X3 dispatch was reverted: rows " +
                std::to_string(d.prefill_dense_rows) + "/" +
                std::to_string(dense_rows) + " rotations " +
                std::to_string(d.prefill_dense_rotation_groups) + "/" +
                std::to_string(rotations) + " GEMMs " +
                std::to_string(d.prefill_dense_gemm_groups) + "/" +
                std::to_string(gemms));
    Require(d.prefill_expert_rows == rows * (linear_only ? 1 : c.num_layers) &&
                d.prefill_plain_rows != 0 && d.scaled_down_rows == 0,
            "GDN fixture must retain the prefill phase through both layers");
    Require(d.prefill_plain_half_rows == d.prefill_plain_rows &&
                d.prefill_plain_half_rows != 0,
            "GDN plain prefill rows must all dispatch FP16 WMMA");
    auto state = Access::GdnState(*session, c);
    result.conv = std::move(state.first);
    result.recurrent = std::move(state.second);
    for (const auto* values :
         {&result.hidden, &result.logits, &result.conv, &result.recurrent})
      Require(std::ranges::all_of(*values,
                                  [](float v) { return std::isfinite(v); }),
              "GDN prefill fixture produced nonfinite values");
    Require(
        std::ranges::any_of(result.recurrent, [](float v) { return v != 0; }),
        "GDN recurrent state must actually be updated");
    return result;
  };
  ExecutorOracle oracle(f, linear_only);
  q::ReferenceModel scalar(oracle.weights, nullptr, rows);
  const auto expected = oracle.Forward(scalar, tokens);
  const auto check = [&](const Result& v) {
    oracle.CheckRows(v.conv, scalar.ConvHistory(0), c.SsmConvChannels(),
                     "GDN history");
    oracle.CheckRows(v.recurrent, scalar.DeltaState(0),
                     c.ssm_head_dim * c.ssm_head_dim, "GDN state");
    oracle.CheckRows(v.hidden, expected.hidden, c.HcDim(), "GDN residual");
    oracle.CheckRows(v.logits, std::span(expected.logits).last(c.vocab_size),
                     c.vocab_size, "GDN logits");
  };
  const auto bulk = run(rows);
  check(bulk);
  for (unsigned chunk : {1U, 64U, 65U})
    check(run(chunk));
}

}  // namespace

void ExecutorSharedOverlap() {
  BeginCase("EXL3 shared overlap: two 512-row chunks, serial tail and state");
  constexpr unsigned rows = 1025;
  MtpExecutorFixture f(512, 640, 7, true, 0, 2048, 512);
  auto& exec = *f.exec;
  const auto& c = f.config;
  using Access = gpu::ExecutorTestAccess;
  std::vector<std::int32_t> tokens(rows);
  for (unsigned r = 0; r < rows; ++r)
    tokens[r] = 1 + (r * 17) % (c.vocab_size - 1);
  struct Result {
    std::vector<float> hidden, logits, conv, recurrent;
    /// Per row: relative gap between the last chosen and the best dropped
    /// indexer block score, as the device ranked them (infinity when every
    /// block is visible or the pass kept no scores).
    std::vector<double> gap;
  };
  const unsigned budget_blocks = c.indexer_top_k / c.compress_ratio;
  std::string error;
  const auto run = [&](bool overlap) {
    auto session = exec.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      2048, &error);
    Require(session != nullptr, error);
    Result result{
        std::vector<float>(std::size_t{rows} * c.HcDim()),
        std::vector<float>(c.vocab_size),
        {},
        {},
        std::vector<double>(rows, std::numeric_limits<double>::infinity())};
    Require(exec.BeginMtpCycleDiagnostics(&error), error);
    for (unsigned first : {0U, 512U, 1024U}) {
      const auto count = std::min(512U, rows - first);
      const auto part = std::span(tokens).subspan(first, count);
      Require(overlap
                  ? exec.Forward(*session, part, count, nullptr,
                                 gpu::Executor::ForwardMode::kPrefill, &error)
                  : Access::PrefillWithoutSharedWorkspace(exec, *session, part,
                                                          &error),
              error);
      // A 512-row pass scores in one selection launch (the score scratch
      // holds 512 rows at the full context), rows at stride max_blocks.
      if (count == 512) {
        const unsigned stride =
            ((first + count + c.compress_ratio - 1) / c.compress_ratio + 31) /
            32 * 32;
        const auto scores = Access::PrefillBlockScores(exec, count, stride);
        for (unsigned t = 0; t < count; ++t) {
          const unsigned complete = (first + t + 1) / c.compress_ratio;
          if (complete <= budget_blocks)
            continue;
          std::vector<float> v(
              scores.begin() + std::size_t{t} * stride,
              scores.begin() + std::size_t{t} * stride + complete);
          std::ranges::sort(v, std::greater<>());
          const double kept = v[budget_blocks - 1];
          result.gap[first + t] =
              (kept - v[budget_blocks]) / std::max(std::abs(kept), 1e-30);
        }
      }
      const auto hidden = Access::PrefillResiduals(exec, count);
      std::copy(hidden.begin(), hidden.end(),
                result.hidden.begin() + std::size_t{first} * c.HcDim());
      Require(exec.ReplayOutputHead(count, result.logits, &error), error);
    }
    gpu::Executor::MtpCycleDiagnostics d;
    Require(exec.EndMtpCycleDiagnostics(0, 0, &d, &error), error);
    // Request all head rows to retain both full FFNs. Two chunks exercise
    // shared -> attention -> shared ordering and repeated event generations.
    Require(
        c.num_layers == 2 && d.prefill_shared_overlaps == (overlap ? 4U : 0U),
        "shared overlap eligibility was not exercised at 512 rows");
    auto state = Access::GdnState(*session, c);
    result.conv = std::move(state.first);
    result.recurrent = std::move(state.second);
    for (const auto* values :
         {&result.hidden, &result.logits, &result.conv, &result.recurrent})
      Require(std::ranges::all_of(*values,
                                  [](float v) { return std::isfinite(v); }),
              "nonfinite overlap result");
    return result;
  };
  const auto serial = run(false);
  const auto concurrent = run(true);
  const ExecutorOracle oracle(f);
  q::ReferenceModel scalar(oracle.weights, nullptr, tokens.size());
  const auto expected = oracle.Forward(scalar, tokens);
  // The indexer keeps the top 2 blocks by a ReLU score sum; where the
  // device's gap between the last kept and the best dropped block is below
  // kTie (two FP16 half units: the pooled keys are FP16), FP32 rounding may
  // pick the other block, and that row's attention differs by 0.05-0.15
  // (measured: device gaps 6.8e-5 and 1.1e-4 flipped rows 82 and 1023).
  // Such a row must instead match the definition with another choice: the
  // F32 reference with only indexer_q perturbed (it feeds nothing but the
  // block ranking; up to 2^-7 relative), one of kAlternates seeds. Every
  // other row keeps the F32 bound.
  constexpr double kTie = 0x1p-10;
  constexpr unsigned kAlternates = 8;
  std::vector<std::vector<float>> alternates;
  const auto alternate_rows = [&] {
    std::deque<std::vector<float>> store;
    for (unsigned seed = 1; seed <= kAlternates; ++seed) {
      auto w = oracle.weights;
      for (auto& l : w.layers) {
        if (l.linear)
          continue;
        const auto& t = l.indexer_q;
        Require(t.type == gufo::core::GgmlType::kF32,
                "indexer_q oracle is not dense F32");
        const auto* data = static_cast<const float*>(t.data);
        auto& v = store.emplace_back(data, data + std::size_t(t.rows) * t.cols);
        std::mt19937 rng(seed);
        for (auto& x : v)
          x *= 1.0F + (int(rng() % 2001) - 1000) * 0x1p-17F;
        l.indexer_q.data = v.data();
      }
      q::ReferenceModel ref(w, nullptr, tokens.size());
      alternates.push_back(oracle.Forward(ref, tokens).hidden);
    }
  };
  const double budget = std::ldexp(4 * c.num_layers + 1, -10);
  const auto check_residual = [&](const Result& v) {
    const auto row = [&](const std::vector<float>& h, unsigned r) {
      return std::span(h).subspan(std::size_t{r} * c.HcDim(), c.HcDim());
    };
    double worst = 0;
    for (unsigned r = 0; r < rows; ++r) {
      const double e = RelativeL2(row(v.hidden, r), row(expected.hidden, r));
      if (e <= budget) {
        worst = std::max(worst, e);
        continue;
      }
      std::cout << "overlap residual row " << r << " relative L2 " << e
                << " device block gap " << v.gap[r] << '\n';
      Require(v.gap[r] < kTie, "overlap residual row " + std::to_string(r) +
                                   " exceeds scalar CPU bound off a tie");
      if (alternates.empty())
        alternate_rows();
      double best = std::numeric_limits<double>::infinity();
      for (const auto& a : alternates)
        best = std::min(best, RelativeL2(row(v.hidden, r), row(a, r)));
      std::cout << "  vs the other block choice " << best << '\n';
      Require(best <= budget, "overlap residual tie row " + std::to_string(r) +
                                  " matches neither block choice");
    }
    std::cout << "overlap residual worst non-tie row relative L2 " << worst
              << " budget " << budget << '\n';
  };
  for (const auto* v : {&serial, &concurrent}) {
    oracle.CheckRows(v->conv, scalar.ConvHistory(0), c.SsmConvChannels(),
                     "overlap history");
    oracle.CheckRows(v->recurrent, scalar.DeltaState(0),
                     c.ssm_head_dim * c.ssm_head_dim, "overlap state");
    check_residual(*v);
    oracle.CheckRows(v->logits, std::span(expected.logits).last(c.vocab_size),
                     c.vocab_size, "overlap logits");
  }
}

void ExecutorGdnPrefill() {
  ExecutorGdnPrefillCase(true);
  ExecutorGdnPrefillCase(false);
}
