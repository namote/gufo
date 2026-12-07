#pragma once

#include <optional>

#include "src/core/weights/kernel_registry.hpp"

namespace gufo::families::decoder {

// The resident head records the arithmetic contract of a checkpoint. The
// per-layer plans still qualify individual fusions against their operands.
struct ExecutionPolicy {
  bool descriptor_workspace{};
  bool stable_projections{};
  bool fused_decode_kernels{true};
  bool fixed_width_prefill{};
  bool decode_prepare_attention{};
  bool dense_attention_prefix{};
  bool decode_mixer_copies{};
  bool batch_q8_rows{true};
  bool stable_conv{};
};

inline constexpr ExecutionPolicy kDefaultExecution{};
inline constexpr ExecutionPolicy kDescriptorExecution{
    .descriptor_workspace = true,
    .stable_projections = true,
    .fused_decode_kernels = false,
    .fixed_width_prefill = true,
    .decode_prepare_attention = true,
    .dense_attention_prefix = true,
    .decode_mixer_copies = true,
    .batch_q8_rows = false,
    .stable_conv = true};
using ExecutionRegistry =
    core::weights::KernelRegistry<unsigned, const ExecutionPolicy*,
                                  std::optional<core::GgmlType>>;
inline constexpr ExecutionRegistry::Entry kExecutionEntries[]{
    {{"decoder_execution", std::nullopt, "descriptor_rows"},
     [](unsigned rows) { return rows != 0; },
     &kDescriptorExecution}};
inline constexpr ExecutionRegistry kExecutionRegistry(kExecutionEntries);

inline constexpr ExecutionPolicy ResolveExecutionPolicy(
    std::optional<core::GgmlType> format, unsigned rows) {
  const auto* policy =
      kExecutionRegistry.Resolve("decoder_execution", format, rows);
  return policy ? *policy : kDefaultExecution;
}

}  // namespace gufo::families::decoder
