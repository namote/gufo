#pragma once

#include <span>

#include "src/core/quant/exl3/checkpoint.hpp"

namespace gufo::quant::exl3 {

struct SidecarMatrix {
  std::string name;
  std::uint32_t rows, cols;
};

// The package supplies the wire schema and tensor map. Validate all payloads
// and their checkpoint identity before returning the immutable mapping.
// A wholly absent sidecar returns null; a mismatched one throws.
std::shared_ptr<Checkpoint> OpenPackedSidecar(
    const std::filesystem::path& model, std::string_view stem,
    std::string_view schema, const Checkpoint* original,
    std::span<const SidecarMatrix> matrices, core::GgmlType format,
    std::string_view label);

}  // namespace gufo::quant::exl3
