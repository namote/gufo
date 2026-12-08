#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

#include "src/core/hip/blaslt_cache.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/quant/ggml_gemm.hpp"
#include "src/kernels/rocm/gemm/prefill_fp16.hpp"

#ifndef GUFO_F16_BENCH_REVISION
#define GUFO_F16_BENCH_REVISION "unknown"
#endif
#ifndef GUFO_F16_BENCH_SOURCE_DIGEST
#define GUFO_F16_BENCH_SOURCE_DIGEST "unknown"
#endif

namespace {
// The stream's F16 split-K scratch, as the executor holds one per lane.
float* F16SplitPartials() {
  static float* const partials = [] {
    float* p = nullptr;
    if (hipMalloc(&p, gufo::hip::kF16SplitPartialFloats * sizeof(float)) !=
        hipSuccess)
      throw std::runtime_error("F16 split-K scratch allocation failed");
    return p;
  }();
  return partials;
}

constexpr int kCandidates = 32;
constexpr int kSamples = 20;
constexpr int kWarmup = 3;
constexpr std::size_t kWorkspaceBytes = 256ULL * 1024 * 1024;
constexpr float kRelativeFloor = 1e-6F;

struct Projection {
  const char* op;
  std::size_t m, k;
};

// c03 resident widths. The FP16 HC mode exposes both HC GEMMs.
constexpr Projection kProjections[] = {
    {"hc_down", 320, 10240},
    {"hc_up", 10240, 320},
    {"router_with_shared_gate", 513, 2560},
    {"gdn_alpha_beta", 96, 2560},
    {"ple_key", 10240, 2560},
    {"ple_value", 2560, 2560},
};

template<class T, auto Destroy>
struct Resource {
  T value{};
  Resource() = default;
  Resource(const Resource&) = delete;
  Resource& operator=(const Resource&) = delete;
  ~Resource() {
    if (value)
      gufo::hip::LogCleanupError(Destroy(value));
  }
};

using Allocation = Resource<void*, hipFree>;
using Event = Resource<hipEvent_t, hipEventDestroy>;

void PrintDispatch(hipStream_t stream, auto launch) {
  Resource<hipGraph_t, hipGraphDestroy> graph;
  HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
  const bool launched = launch();
  HIP_CHECK(hipStreamEndCapture(stream, &graph.value));
  if (!launched)
    throw std::runtime_error("could not capture native F16 GEMM");
  std::size_t count = 0;
  HIP_CHECK(hipGraphGetNodes(graph.value, nullptr, &count));
  std::vector<hipGraphNode_t> nodes(count);
  HIP_CHECK(hipGraphGetNodes(graph.value, nodes.data(), &count));
  for (const auto node : nodes) {
    hipGraphNodeType type;
    HIP_CHECK(hipGraphNodeGetType(node, &type));
    if (type == hipGraphNodeTypeKernel) {
      hipKernelNodeParams args{};
      HIP_CHECK(hipGraphKernelNodeGetParams(node, &args));
      std::cout << "captured_kernel grid=" << args.gridDim.x << 'x'
                << args.gridDim.y << 'x' << args.gridDim.z
                << " block=" << args.blockDim.x << 'x' << args.blockDim.y << 'x'
                << args.blockDim.z << '\n';
    } else if (type == hipGraphNodeTypeMemset) {
      hipMemsetParams args{};
      HIP_CHECK(hipGraphMemsetNodeGetParams(node, &args));
      std::cout << "captured_memset bytes="
                << args.width * args.height * args.elementSize
                << " value=" << args.value << '\n';
    } else {
      std::cout << "captured_node_type=" << static_cast<int>(type) << '\n';
    }
  }
}

struct Timer {
  Resource<hipStream_t, hipStreamDestroy> stream;
  std::array<Event, kSamples> starts, stops;

  Timer() {
    HIP_CHECK(hipStreamCreateWithFlags(&stream.value, hipStreamNonBlocking));
    for (int i = 0; i < kSamples; ++i) {
      HIP_CHECK(hipEventCreate(&starts[i].value));
      HIP_CHECK(hipEventCreate(&stops[i].value));
    }
  }

  template<class Launch>
  std::optional<float> MedianUs(void* output, std::size_t output_bytes,
                                Launch launch) const {
    // Expose unwritten logical outputs even when reusing the same allocation.
    HIP_CHECK(hipMemsetAsync(output, 0xff, output_bytes, stream.value));
    for (int i = 0; i < kWarmup; ++i) {
      if (!launch()) {
        HIP_CHECK(hipStreamSynchronize(stream.value));
        return std::nullopt;
      }
    }
    for (int i = 0; i < kSamples; ++i) {
      HIP_CHECK(hipEventRecord(starts[i].value, stream.value));
      if (!launch()) {
        HIP_CHECK(hipStreamSynchronize(stream.value));
        return std::nullopt;
      }
      HIP_CHECK(hipEventRecord(stops[i].value, stream.value));
    }
    HIP_CHECK(hipEventSynchronize(stops.back().value));
    std::array<float, kSamples> times{};
    for (int i = 0; i < kSamples; ++i)
      HIP_CHECK(
          hipEventElapsedTime(&times[i], starts[i].value, stops[i].value));
    std::ranges::sort(times);
    return 500.F * (times[kSamples / 2 - 1] + times[kSamples / 2]);
  }
};

void CpuReference(std::span<const __half> weights,
                  std::span<const __half> input, std::span<float> output,
                  std::size_t rows, const Projection& p) {
  const auto widen = [](__half value) { return __half2float(value); };
  std::vector<float> wf(weights.size()), xf(input.size());
  std::ranges::transform(weights, wf.begin(), widen);
  std::ranges::transform(input, xf.begin(), widen);

  const std::size_t workers = std::min<std::size_t>(rows, 8);
  std::vector<std::jthread> threads;
  for (std::size_t worker = 0; worker < workers; ++worker) {
    threads.emplace_back([&, worker] {
      for (std::size_t t = worker; t < rows; t += workers) {
        const auto x = std::span(xf).subspan(t * p.k, p.k);
        for (std::size_t m = 0; m < p.m; ++m) {
          output[t * p.m + m] = gufo::quant::Dot(gufo::core::GgmlType::kF32,
                                                 wf.data() + m * p.k, x, p.k);
        }
      }
    });
  }
}

float RelativeError(float actual, float reference) {
  if (!std::isfinite(actual) || !std::isfinite(reference))
    return std::numeric_limits<float>::infinity();
  return std::abs(actual - reference) /
         std::max(std::abs(reference), kRelativeFloor);
}

void Bench(const Projection& p, std::size_t rows, const Timer& timer,
           hipblasLtHandle_t handle, void* workspace) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.125F, 0.125F);
  std::vector<__half> w(p.m * p.k), x(rows * p.k);
  const auto random_half = [&] { return __float2half(dist(rng)); };
  std::ranges::generate(w, random_half);
  std::ranges::generate(x, random_half);

  std::vector<float> reference(rows * p.m), gufo_output(rows * p.m),
      lt_output(rows * p.m);
  CpuReference(w, x, reference, rows, p);

  Allocation dw, dx, dy;
  const auto output_bytes = reference.size() * sizeof(float);
  HIP_CHECK(hipMalloc(&dw.value, w.size() * sizeof(__half)));
  HIP_CHECK(hipMalloc(&dx.value, x.size() * sizeof(__half)));
  HIP_CHECK(hipMalloc(&dy.value, output_bytes));
  HIP_CHECK(hipMemcpy(dw.value, w.data(), w.size() * sizeof(__half),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dx.value, x.data(), x.size() * sizeof(__half),
                      hipMemcpyHostToDevice));

  const auto stream = timer.stream.value;
  auto* y = static_cast<float*>(dy.value);
  const auto copy_output = [&](std::span<float> host) {
    HIP_CHECK(hipMemcpy(host.data(), y, output_bytes, hipMemcpyDeviceToHost));
  };
  const auto native = [&] {
    return gufo::hip::UnquantizedF16Gemm(dw.value,
                                         static_cast<const __half*>(dx.value),
                                         y, rows, p.m, p.k, stream,
                                         F16SplitPartials());
  };
  const auto gufo_time = timer.MedianUs(y, output_bytes, native);
  if (!gufo_time)
    throw std::runtime_error("UnquantizedF16Gemm launch failed");
  copy_output(gufo_output);
  float gufo_error = 0;
  double error2 = 0, reference2 = 0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    gufo_error =
        std::max(gufo_error, RelativeError(gufo_output[i], reference[i]));
    const double expected = reference[i], error = gufo_output[i] - expected;
    error2 += error * error;
    reference2 += expected * expected;
  }
  if (!std::isfinite(gufo_error) || error2 > 1e-8 * reference2)
    throw std::runtime_error("native F16 GEMM exceeds F32 reference bound");

  std::cout << "op=" << p.op << " rows=" << rows << " m=" << p.m << " k=" << p.k
            << " stride_w/x/y=" << p.k << '/' << p.k << '/' << p.m
            << " gufo_us=" << *gufo_time << " gufo_cpu_rel=" << gufo_error
            << " gufo_cpu_rel_l2=" << std::sqrt(error2 / reference2);
  if (handle == nullptr) {
    std::cout << std::endl;
    PrintDispatch(stream, native);
    return;
  }

  gufo::core::hip::BlasLtPlan plan;
  HIPBLAS_CHECK(plan.CreateOperation());
  HIPBLAS_CHECK(plan.TransposeWeights());
  HIPBLAS_CHECK(plan.CreateLayouts(HIP_R_16F, HIP_R_32F, rows, p.m, p.k));
  constexpr float alpha = 1, beta = 0;
  hipblaslt_ext::Gemm gemm(handle, plan.operation, &alpha, dw.value,
                           plan.a_layout, dx.value, plan.x_layout, &beta, y,
                           plan.y_layout, y, plan.y_layout);
  gemm.setMaxWorkspaceBytes(kWorkspaceBytes);
  hipblaslt_ext::GemmPreference preference;
  preference.setMaxWorkspaceBytes(kWorkspaceBytes);
  std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
  const auto query = gemm.algoGetHeuristic(kCandidates, preference, candidates);

  std::cout << " rel_floor=" << kRelativeFloor
            << " lt_workspace_cap=" << kWorkspaceBytes
            << " lt_heuristics=" << candidates.size() << '/' << kCandidates
            << " lt_query_status=" << static_cast<int>(query);
  float best_us = std::numeric_limits<float>::infinity();
  int best_rank = -1, best_id = -1, best_split = -1;
  for (std::size_t rank = 0;
       query == HIPBLAS_STATUS_SUCCESS && rank < candidates.size(); ++rank) {
    auto& candidate = candidates[rank];
    if (candidate.state != HIPBLAS_STATUS_SUCCESS) {
      std::cout << " lt[rank=" << rank << ",state=" << candidate.state << ']';
      continue;
    }
    const int id = hipblaslt_ext::getIndexFromAlgo(candidate.algo);
    // Zero lets the solution choose its own split. Also try explicit splits
    // on every heuristic result, subject to the library's support check.
    for (const int split : {0, 2, 4, 8}) {
      auto algo = candidate.algo;
      hipblaslt_ext::GemmTuning tuning;
      tuning.setSplitK(split);
      std::size_t needed = 0;
      const auto support = split == 0
                               ? gemm.isAlgoSupported(algo, needed)
                               : gemm.isAlgoSupported(algo, tuning, needed);
      std::cout << " lt[rank=" << rank << ",id=" << id << ",split=" << split;
      if (support != HIPBLAS_STATUS_SUCCESS || needed > kWorkspaceBytes) {
        std::cout << ",support_status=" << static_cast<int>(support)
                  << ",workspace=" << needed << ']';
        continue;
      }
      const auto init =
          split == 0 ? gemm.initialize(algo, workspace, false, stream)
                     : gemm.initialize(algo, tuning, workspace, false, stream);
      if (init != HIPBLAS_STATUS_SUCCESS) {
        std::cout << ",init_status=" << static_cast<int>(init) << ']';
        continue;
      }
      const auto time = timer.MedianUs(y, output_bytes, [&] {
        return gemm.run(stream) == HIPBLAS_STATUS_SUCCESS;
      });
      if (!time) {
        std::cout << ",run_failed]";
        continue;
      }
      copy_output(lt_output);
      float cpu_rel = 0, gufo_rel = 0;
      for (std::size_t i = 0; i < reference.size(); ++i) {
        cpu_rel = std::max(cpu_rel, RelativeError(lt_output[i], reference[i]));
        gufo_rel =
            std::max(gufo_rel, RelativeError(lt_output[i], gufo_output[i]));
      }
      std::cout << ",workspace=" << needed << ",us=" << *time
                << ",cpu_rel=" << cpu_rel << ",gufo_rel=" << gufo_rel << ']';
      if (*time < best_us && std::isfinite(cpu_rel)) {
        best_us = *time;
        best_rank = static_cast<int>(rank);
        best_id = id;
        best_split = split;
      }
    }
  }
  if (best_rank < 0)
    std::cout << " best=none";
  else
    std::cout << " best[rank=" << best_rank << ",id=" << best_id
              << ",split=" << best_split << ",us=" << best_us << ']';
  std::cout << std::endl;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::cout << "build_revision=" << GUFO_F16_BENCH_REVISION
              << " benchmark_sources_sha256=" << GUFO_F16_BENCH_SOURCE_DIGEST
              << std::endl;
    const std::string_view option = argc > 1 ? argv[1] : "";
    if (argc == 2 && option == "--build-info")
      return EXIT_SUCCESS;
    if (argc == 4 && option == "--diagnose") {
      int rows = 0;
      const std::string_view extent = argv[2], op = argv[3];
      const auto* end = extent.data() + extent.size();
      const auto number = std::from_chars(extent.data(), end, rows);
      const auto projection = std::ranges::find_if(
          kProjections, [&](const Projection& p) { return p.op == op; });
      if (number.ec != std::errc{} || number.ptr != end || rows <= 0 ||
          projection == std::end(kProjections))
        throw std::invalid_argument(
            "expected a positive row count and a benchmark op");
      Bench(*projection, rows, Timer{}, nullptr, nullptr);
      return EXIT_SUCCESS;
    }
    if (argc != 1)
      throw std::invalid_argument(
          "usage: f16_hipblaslt_bench [--build-info | --diagnose ROWS OP]");
    Timer timer;
    gufo::core::hip::BlasLtCache<int> lt;
    HIPBLAS_CHECK(lt.Open());
    lt.ReserveWorkspace(kWorkspaceBytes);
    if (lt.workspace_capacity < kWorkspaceBytes)
      throw std::runtime_error("hipBLASLt workspace allocation failed");
    for (const auto rows : {2048U, 1U, 2U, 7U, 8U, 16U, 17U, 64U, 128U})
      for (const auto& projection : kProjections)
        Bench(projection, rows, timer, lt.handle, lt.workspace);
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "\nf16_hipblaslt_bench: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
