#ifndef GUFO_MODELS_QWEN4EXP_RUNTIME_EXECUTOR_INTERNAL_HPP_
#define GUFO_MODELS_QWEN4EXP_RUNTIME_EXECUTOR_INTERNAL_HPP_

// Private to the executor*.cpp translation units: the helpers, routing
// thresholds and layouts more than one of them uses. Functions are inline so a
// translation unit that does not use one compiles without a warning.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "src/core/hip/kv_block_layout.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include "src/core/hip/snapshot_transfer.hpp"
#include "src/core/platform/pages.hpp"
#include "src/core/quant/exl3/gemv.hpp"
#include "src/core/text/launch_plan.hpp"
#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/models/qwen4exp/draft_vocab.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/route_policy.hpp"
#include "src/models/qwen4exp/runtime/executor.hpp"

namespace gufo::models::qwen4exp::rocm {

// Both target programs bind the same token/control upload, stream, weights
// and current scratch rows. Only the model's arithmetic lives on its backend.
struct Executor::TargetOperands {
  const core::plan::PassFrame& frame;
  const DeviceModel& weights;
  Scratch& scratch;
  hipStream_t stream;
  const std::int32_t* tokens;
  const Session::Control* controls;
  std::string* error_msg;
  hip::embedding::BroadcastLookup embed;
  const Config& c = weights.config();

  bool Embed(std::span<const LaneRequest> requests) const;
};

// The input ticket owns the next n-gram history until the lane publishes.
struct Executor::PleInput {
  Executor& e;
  std::span<NgramHistory> next;

  bool Prepare(std::span<const LaneRequest> requests,
               const core::plan::PassFrame& frame, std::string* error,
               bool allow_prefetch = false);
  void Publish(Session& session, std::size_t lane) const {
    session.ngram_ = next[lane];
  }
};

struct Executor::PrefixCommit {
  Executor& e;
  Session& session;
  unsigned keep, rows;
  bool chained{};
  std::string* error;
  float* logits{};

  bool InvalidPrefix() const;
  bool Prepare();
  void Protect(std::uint32_t end) const;
  bool Finish() const;
  void Invalidate() const;
  bool Recurrent() const;
  bool Ple() const;

  struct Pending {
    Executor& e;
    std::string* error;
    PrefixCommit operator()(Session& session) const {
      const auto rows = session.spec_tokens_;
      return {e, session, rows, rows, false, error};
    }
  };
};

// Failed submissions may still have readers on the main queue or the input
// worker.
struct Executor::TargetWorkspace {
  Executor& e;
  const Scratch* restore{};
  bool wide{}, drain{true};
  Session* dirty_chain{};
  hipError_t* drain_status{};
  ~TargetWorkspace();
};

constexpr std::uint64_t kSnapshotReuseBytes = 8ULL << 20;
// Device memory kept free beyond the executor's own lazy scratch, for the
// runtime and driver. Snapshot storage never grows into it.
constexpr std::uint64_t kSnapshotDeviceSlackBytes = 512ULL << 20;

constexpr std::size_t kSnapshotSpareBlocks = 2;

// Packed scoring and grouped verification use the same HC block order. Each
// pass supplies its own row view and cancellation semantics.
struct PackedTrunk {
  std::function<bool(unsigned, families::decoder::Mixer)> mix;
  std::function<bool(unsigned)> feed;

  template<bool recurrent>
  bool Mix(const core::plan::BoundLaunch& op) {
    return mix(op.reads.front().index, {recurrent});
  }
  bool Feed(const core::plan::BoundLaunch& op) {
    return feed(op.reads.front().index);
  }
};

namespace {

using core::GgmlType;

inline void AssignError(std::string* error_msg, const std::string& message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

inline bool Check(hipError_t err, const char* what, std::string* error_msg) {
  if (err == hipSuccess) {
    return true;
  }
  AssignError(error_msg, std::string(what) + ": " + hipGetErrorString(err));
  return false;
}

/// Allocates `count` elements of T and records the allocation.
template<typename T>
T* Alloc(std::vector<void*>& allocations, std::size_t count,
         std::string* error_msg, std::size_t* allocated_bytes = nullptr) {
  void* p = nullptr;
  const std::size_t bytes = std::max<std::size_t>(1, count) * sizeof(T);
  if (hip::AllocateDevice(&p, bytes) != hipSuccess) {
    AssignError(error_msg,
                "allocation of " + std::to_string(bytes) + " bytes failed");
    allocations.push_back(nullptr);
    return nullptr;
  }
  (void)hipMemset(p, 0, bytes);
  allocations.push_back(p);
  if (allocated_bytes)
    *allocated_bytes += bytes;
  return static_cast<T*>(p);
}

inline WeightType SmallType(GgmlType type) {
  switch (type) {
    case GgmlType::kBF16:
      return WeightType::kBF16;
    case GgmlType::kF16:
      return WeightType::kF16;
    case GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case GgmlType::kF32:
      return WeightType::kF32;
    default:
      throw std::logic_error("unsupported qwen4exp matrix format");
  }
}

// The tier's tiled kernels compute whole column tiles; below this width the
// matrix-vector kernels read each weight once per row and win outright.
constexpr std::uint32_t kVecBatch = 8;

// Decode weight prefetch (Executor::PrefetchWeights), upstream #1433/#1453
// on ROCm 10.1, Flash-Next UD-Q4: 12 MiB of each attention output
// projection during the recurrence or attention (not sparse attention),
// with the FFN mixer's down projection, and the next attention mixer's down
// projection after the MoE (tg128 30.5 -> 31.2 tok/s). 12 blocks were 3.3 %
// slower at d0; 24 or 60 blocks, the input projections, and the mixers' up
// projections with the router measured no better.
constexpr std::size_t kPrefetchOutputBytes = std::size_t{12} << 20;
constexpr std::size_t kPrefetchMixerBytes = std::size_t{4} << 20;
constexpr std::uint32_t kPrefetchBlocks = 16;
/// Head of the next projection that a fused decode mixer's idle blocks load
/// into the cache once its down tiles are done (HcFusedMix::next; upstream
/// #1459: 512 KiB and 2 MiB measured the same, 3 MiB slower).
constexpr std::size_t kMixNextBytes = std::size_t{1} << 20;
/// Most routed slots HcMixQ8Fused sums as the MoE epilogue.
constexpr std::uint32_t kFusedMoeEpilogueSlots = kHcMixFusedMoeSlots;
}  // namespace

/// Keeps prompt arithmetic independent of chunk width. A scoped, per-thread
/// policy also lets the output head retain its existing logits-row
/// arithmetic. Defined in executor.cpp; PrefillPhase sets it.
extern constinit thread_local bool prefill_phase;

namespace {

struct PrefillPhase {
  bool previous;
  explicit PrefillPhase(bool enabled) : previous(prefill_phase) {
    prefill_phase = enabled;
  }
  ~PrefillPhase() { prefill_phase = previous; }
};
inline bool MatrixRows(std::uint32_t rows) {
  return prefill_phase || rows > kVecBatch;
}
inline bool ExpertMatrixRows(std::uint32_t rows) {
  return prefill_phase || rows > 4 * kVecBatch;
}
/// Prefill passes wider than a vector batch take the fused projections and
/// the paired routed expert tiles: they win from 9 rows up to the full chunk.
/// Decode and verification batches keep their single-token arithmetic.
inline bool WidePrefill(std::uint32_t rows) {
  return prefill_phase && rows > kVecBatch;
}

/// A tight serialized row occupies whole Q8_1 blocks.
inline bool UnpaddedQ8(std::uint32_t k) {
  return k % 32 == 0;
}

/// Key-tile splits per row of a narrow attention batch (decode at depth).
constexpr std::uint32_t kAttnSplits = 8;
/// Device memory a wide pass needs beyond its scratch set: its own K/V,
/// indexer and checkpoint pages.
constexpr std::size_t kWidePassSpare = std::size_t{1} << 30;

inline std::uint32_t IndexerCapacity(const Config& c, std::uint32_t batch,
                                     std::uint32_t context) {
  return static_cast<std::uint32_t>(std::bit_ceil(std::min<std::uint64_t>(
      context, std::uint64_t{c.indexer_top_k} + batch)));
}

/// K, V and pooled indexer keys of every attention layer, then the draft
/// block's, as KV block planes (kernels.hpp kKvPooledRatio). The blocks cover
/// `max_context` tokens and max_context / ratio + 1 pooled rows, the pooled
/// capacity the snapshot and continuation guards address.
/// With KVarN the trunk layers' K/V are one record plane of token-major
/// groups at the session's width (two a block) and only the draft block keeps
/// FP16 K/V planes.
struct SessionKvLayout {
  hip::KvBlockGeometry geometry;
  std::size_t keys{0}, values{0}, pooled{0}, records{0};
  bool fp16_trunk{true};
};
inline SessionKvLayout SessionKvPlanes(const Config& c, bool mtp, bool kvarn,
                                       std::uint32_t max_context, int bits) {
  const std::uint32_t attention = c.Decoder().AttentionBefore(c.num_layers);
  const std::size_t kv_row = std::size_t{c.AttentionKvDim()} * sizeof(__half);
  SessionKvLayout out;
  out.fp16_trunk = !kvarn;
  std::vector<hip::KvBlockPlane> planes;
  const auto add = [&](hip::KvBlockPlane plane) {
    planes.push_back(plane);
    return planes.size() - 1;
  };
  if (kvarn)
    out.records = add(hip::KvarnRecordPlane(attention, c.num_kv_heads, bits,
                                            hip::KvarnValueOrder::kTokenMajor,
                                            bits, c.head_dim));
  const std::uint32_t fp16_layers = (kvarn ? 0 : attention) + (mtp ? 1 : 0);
  if (fp16_layers != 0) {
    out.keys = add({fp16_layers, kv_row, hip::kKvBlockTokens});
    out.values = add({fp16_layers, kv_row, hip::kKvBlockTokens});
  }
  out.pooled = add({attention + (mtp ? 1 : 0),
                    std::size_t{c.indexer_head_dim} * sizeof(__half),
                    hip::kKvBlockTokens / kKvPooledRatio});
  out.geometry = hip::KvBlockGeometry(
      std::move(planes), hip::KvBlockGeometry::BlocksFor(
                             std::size_t{max_context} + kKvPooledRatio));
  return out;
}

/// Halves of one KVarN session's FP16 sink and tail rows: K and V of every
/// attention layer.
inline std::size_t KvarnFp16Elements(const Config& c) {
  return std::size_t{2} * (c.Decoder().AttentionBefore(c.num_layers)) *
         kKvarnPlaneTokens * c.AttentionKvDim();
}

}  // namespace

/// Bytes of a weight in its stored layout (0 for an unhandled type): an
/// EXL3 weight's trellis, else its GGML blocks (executor.cpp).
std::size_t WeightBytes(const DeviceTensor& w);

// The attention and recurrent projection families bind the same input
// formats. A loaded kernel fixes both the weight and its destination slot.
struct Executor::MixerProjection {
  Executor& e;
  const DeviceLayer& layer;
  ProjectionLaunch launch;
  const float* x;
  const Q8Input& q8;
  unsigned rows;
  std::string* error;
  template<auto Weight, auto Output, bool Packed>
  bool Run() {
    if constexpr (Packed)
      return e.DenseImpl(launch, layer.*Weight, q8, e.s_.*Output, error);
    else
      return e.DenseImpl(launch, layer.*Weight, x, e.s_.*Output, rows, error);
  }
  template<auto View, auto Weight, auto Output>
  static void Bind(core::plan::KernelTable& kernels, std::string_view plain,
                   std::string_view quantized) {
    kernels.emplace(
        plain,
        core::plan::ViewKernel<View,
                               &MixerProjection::Run<Weight, Output, false>>);
    kernels.emplace(
        quantized,
        core::plan::ViewKernel<View,
                               &MixerProjection::Run<Weight, Output, true>>);
  }
};
namespace {

/// A mixer's F32 inject weights, which its combine can apply (see Combine).
inline const float* InjectWeights(const DeviceMixer& m) {
  return !m.inject.empty() && m.inject.type == GgmlType::kF32 ? m.inject.f32()
                                                              : nullptr;
}

}  // namespace

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_MODELS_QWEN4EXP_RUNTIME_EXECUTOR_INTERNAL_HPP_
