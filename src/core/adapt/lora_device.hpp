#pragma once

#include <functional>

#include "src/core/adapt/lora_registry.hpp"
#include "src/core/hip/device_buffer.hpp"
#include "src/core/text/capacities.hpp"
#include "src/kernels/rocm/adapt/lora.hpp"

namespace gufo::adapt {

struct LoraInput {
  const float* f32;
  const __half* f16;
  [[nodiscard]] LoraInput Offset(std::size_t elements) const noexcept {
    return {f32 ? f32 + elements : nullptr, f16 ? f16 + elements : nullptr};
  }
};

struct LoraColumns {
  float* y;
  std::uint32_t ldy;
  std::uint32_t cols;
  const std::int32_t* map;
  std::uint32_t col_base;
  __half* y_half{nullptr};
};

/// Resident adapter pairs, indexed in schema order. The model supplies only
/// its basis transform and, for a projection executed in two input halves,
/// the role whose two slots share B.
class LoraDevice {
public:
  using Slot = kernels::rocm::adapt::LoraSlot;
  using Word = kernels::rocm::adapt::LoraWord;
  using Span = kernels::rocm::adapt::LoraSpan;
  using Rows = kernels::rocm::adapt::LoraRows;
  using Fold = std::function<bool(const ResolvedTarget&, std::vector<float>&,
                                  std::vector<float>&, std::string*)>;
  using Allocate = hipError_t (*)(void**, std::size_t);
  static std::unique_ptr<const LoraDevice> Upload(
      std::shared_ptr<const LoraRegistry> registry, std::uint32_t layers,
      std::size_t scratch_bytes, std::string* error, const Fold& fold = {},
      MatrixRole split_input = MatrixRole::kCount,
      Allocate allocate = hipMalloc, std::uint32_t experts_per_token = 1,
      std::size_t pass_spans = 1);

  [[nodiscard]] const auto& registry() const noexcept { return registry_; }
  [[nodiscard]] std::size_t MatrixCount() const noexcept {
    return matrices_.size();
  }
  [[nodiscard]] MatrixId Id(std::size_t m) const noexcept {
    return matrices_[m]->id;
  }
  [[nodiscard]] std::uint32_t Out(std::size_t m) const noexcept {
    return matrices_[m]->out;
  }
  [[nodiscard]] int Matrix(MatrixRole role, std::uint32_t layer) const noexcept;
  void DescribeCapacity(core::Capacities& limits) const noexcept {
    limits.lora_rank = capacities_.lora_rank;
    limits.lora_stack = capacities_.lora_stack;
    limits.lora_spans = capacities_.lora_spans;
  }
  [[nodiscard]] std::uint32_t StackStride() const noexcept {
    return capacities_.lora_stack;
  }
  [[nodiscard]] std::size_t ScratchFloats() const noexcept;
  [[nodiscard]] std::vector<Word> Words(const SessionLoras& loras,
                                        std::vector<bool>* mask) const;
  using ProjectionView =
      kernels::rocm::adapt::LoraProjection<std::vector<Span>>;
  static ProjectionView Projection(std::span<const Span> spans,
                                   const LoraColumns& col);
  bool ApplyGroup(hipStream_t stream, float* t, LoraInput x, std::uint32_t ldx,
                  std::uint32_t rows,
                  std::span<const ProjectionView> projections, Rows map,
                  std::string* error) const;
  void Apply(hipStream_t stream, float* t, std::span<const Span> spans,
             const float* x, std::size_t ldx, float* y, std::size_t ldy,
             std::uint32_t cols, std::uint32_t rows, Rows map = {},
             const std::int32_t* colmap = nullptr) const;

private:
  bool ApplyRows(hipStream_t stream, float* t, const ProjectionView& col,
                 kernels::rocm::adapt::LoraSpans part, LoraInput x,
                 std::uint32_t ldx, std::uint32_t rows, Rows map,
                 std::string* error) const;
  std::size_t delta_floats_{};
  core::Capacities capacities_{};
  LoraDevice() = default;
  std::shared_ptr<const LoraRegistry> registry_;
  std::vector<const SchemaMatrix*> matrices_;
  std::vector<int> index_;  // [layer + 1][role], global roles at row zero
  std::vector<std::vector<std::int32_t>> slot_;  // [adapter][matrix]
  std::vector<core::hip::DeviceBuffer<>> allocations_;
  const Slot* slots_{};
  std::uint32_t t_rows_{}, compute_units_{};
};

}  // namespace gufo::adapt
