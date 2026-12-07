#pragma once

#include <cstddef>
#include <limits>

#include "src/core/weights/kernel_registry.hpp"
#include "src/core/weights/tensor_ref.hpp"

namespace gufo::hip::ggml {
constexpr bool PackedSwiGluShape(std::size_t ff, std::size_t k) {
  return ff > 0 && ff <= std::numeric_limits<unsigned>::max() / 2 && k > 0 &&
         k % 256 == 0;
}
constexpr bool PackedSwiGluRows(std::size_t tokens) {
  return tokens >= 9;
}

struct PackedPairShape {
  std::size_t outputs, inputs;
};
struct PackedPairRecipe {
  bool fused_activation;
};

inline constexpr PackedPairRecipe kPackedProjection{false}, kPackedSwiGlu{true};
using PackedPairRegistry =
    core::weights::KernelRegistry<PackedPairShape, const PackedPairRecipe*>;
constexpr bool GateUpShape(PackedPairShape shape) {
  return PackedSwiGluShape(shape.outputs, shape.inputs);
}
constexpr bool ControlPairShape(PackedPairShape shape) {
  return shape.outputs > 0 &&
         shape.outputs <= std::numeric_limits<unsigned>::max() / 2 &&
         shape.inputs > 0 && shape.inputs % 32 == 0;
}
inline constexpr PackedPairRegistry::Entry kPackedPairs[]{
    {{"gate_up", core::GgmlType::kQ4_K, "aligned pair"},
     GateUpShape,
     &kPackedSwiGlu},
    {{"gate_up", core::GgmlType::kQ5_K, "aligned pair"},
     GateUpShape,
     &kPackedSwiGlu},
    {{"gate_up", core::GgmlType::kIQ4_XS, "aligned pair"},
     GateUpShape,
     &kPackedSwiGlu},
    {{"gate_up", core::GgmlType::kQ6_K, "aligned pair"},
     GateUpShape,
     &kPackedProjection},
    {{"gate_up", core::GgmlType::kQ8_0, "aligned pair"},
     GateUpShape,
     &kPackedProjection},
    {{"control", core::GgmlType::kQ8_0, "aligned pair"},
     ControlPairShape,
     &kPackedProjection},
};
inline constexpr PackedPairRegistry kPackedPairRegistry(kPackedPairs);

inline const PackedPairRecipe* BindPackedPair(
    std::string_view op, const core::weights::TensorRef& first,
    const core::weights::TensorRef& second, PackedPairShape shape) {
  const auto* route = kPackedPairRegistry.Resolve(op, first.type, shape);
  const auto elements = shape.outputs * shape.inputs;
  if (!route || !first.data || first.exl3 || second.exl3 ||
      first.type != second.type || first.num_elements != elements ||
      second.num_elements != elements)
    return nullptr;
  const auto bytes = first.EncodedSizeBytes();
  return bytes && bytes <= first.available_bytes / 2 &&
                 static_cast<const std::byte*>(first.data) + bytes ==
                     second.data
             ? route
             : nullptr;
}
}  // namespace gufo::hip::ggml

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
namespace gufo::hip::ggml {
hipError_t PrepareGroupedProjection();
bool TryProjectGrouped(core::GgmlType type, const void* w, const float* x,
                       float* y, std::size_t tokens, std::size_t outputs,
                       std::size_t k, hipStream_t stream);
bool TryPackedSwiGlu(core::GgmlType type, const void* w, const float* x,
                     float* y, std::size_t tokens, std::size_t outputs,
                     std::size_t k, hipStream_t stream);
}  // namespace gufo::hip::ggml
#endif
