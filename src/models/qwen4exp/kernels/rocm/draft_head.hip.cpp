#include <array>
#include <optional>

#include "src/core/weights/kernel_registry.hpp"
#include "src/kernels/rocm/ggml/draft_encoding.hpp"
#include "src/models/qwen4exp/kernels/rocm/draft_prefix.hpp"

namespace gufo::models::qwen4exp::rocm {
using hip::ggml::BuildDraftHeadQ4K;
using hip::ggml::DraftHeadQ4KChunkFloats;
using hip::ggml::QuantizeQ8_0ToQ4K;
namespace {
using core::weights::DeviceTensor;
struct PrefixShape {
  const DeviceTensor& head;
  unsigned rows;
};
bool PackedPrefix(PrefixShape shape) {
  return shape.head.cols % 256 == 0;
}
bool DescriptorPrefix(PrefixShape shape) {
  const auto& head = shape.head;
  return PackedPrefix(shape) && head.output_begin == 0 &&
         head.exl3->k == head.cols && shape.rows % 128 == 0;
}
constexpr DraftPrefixEncoder kPackedPrefix{
    core::GgmlType::kQ4_K, nullptr,
    [](const DeviceTensor& h, unsigned rows, void* out, float*, float*) {
      QuantizeQ8_0ToQ4K(h.data, out, rows, h.cols, nullptr);
    }};
constexpr DraftPrefixEncoder kDescriptorPrefix{
    core::GgmlType::kQ4_K, DraftHeadQ4KChunkFloats,
    [](const DeviceTensor& h, unsigned rows, void* out, float* a, float* b) {
      BuildDraftHeadQ4K(*h.exl3, rows, out, a, b, nullptr);
    }};

using PrefixRegistry =
    core::weights::KernelRegistry<PrefixShape, const DraftPrefixEncoder*,
                                  std::optional<core::GgmlType>>;
constexpr auto kPrefixExtensions = std::array{
    PrefixRegistry::ExtendKernel(
        {"draft_prefix", core::GgmlType::kQ8_0, "whole_blocks"}, PackedPrefix,
        &kPackedPrefix,
        "MTP verifies every draft from the requantized vocabulary prefix"),
    PrefixRegistry::ExtendKernel(
        {"draft_prefix", std::nullopt, "whole_rotations"}, DescriptorPrefix,
        &kDescriptorPrefix,
        "MTP restores dense prefix rows from the native head descriptor"),
};
constexpr PrefixRegistry kPrefixRegistry({}, kPrefixExtensions);
}  // namespace

const DraftPrefixEncoder* ResolveDraftPrefix(const DeviceTensor& head,
                                             std::uint32_t rows) {
  return kPrefixRegistry.Resolve("draft_prefix", head.row_format(),
                                 {head, rows});
}

}  // namespace gufo::models::qwen4exp::rocm
