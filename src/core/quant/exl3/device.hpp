#ifndef GUFO_CORE_QUANT_EXL3_DEVICE_HPP_
#define GUFO_CORE_QUANT_EXL3_DEVICE_HPP_

// One EXL3 projection as the GPU kernels see it:
//
//   y = svh * H_n((H_k(suh * x)) W')     (docs/EXL3-FORMAT.md "Rotations")
//
// with W' the FP16 values the trellis decodes to, H the 128-point
// natural-order Sylvester matrix / sqrt(128), FP32 out and no re-rounding of
// the weights. The rotated activation H_k(suh * x) is FP32 in the X2a
// reference path and rounded to FP16 in the X2b kernels (as upstream does);
// the reference therefore differs from the fast path by FP16 activation
// rounding (relative ~1e-3), which kernel tests allow for.

#include <cstdint>

#include "src/core/quant/exl3/codes.hpp"
#include "src/kernels/rocm/moe/group_types.hpp"

namespace gufo::quant::exl3 {

/// Trellis memory layout. Only the checkpoint layout exists; the value is
/// reserved so a kernel-friendly re-layout can be added without changing the
/// interface.
enum class TrellisLayout : std::uint8_t {
  kCheckpoint,  ///< [k / 16][n / 16][TileWords] uint16, as stored
};

/// Kernel view of one projection computing y = x W, W [k][n]. The pointers
/// are host addresses after loading and device addresses (256-byte aligned)
/// once the model is on the GPU.
struct DeviceLinear {
  /// [k / 16][n / 16][rate.TileWords()] uint16 in checkpoint order.
  const std::uint16_t* trellis = nullptr;
  const std::uint16_t* suh = nullptr;  ///< FP16 [k]
  const std::uint16_t* svh = nullptr;  ///< FP16 [n]
  std::uint32_t k = 0;                 ///< in_features, a multiple of 128
  std::uint32_t n = 0;                 ///< out_features, a multiple of 128
  BitRate rate;
  Codebook codebook = Codebook::k3Inst;
  TrellisLayout layout = TrellisLayout::kCheckpoint;

  hip::exl3::BoundTrellisCode trellis_code;
  void BindFormat() { trellis_code = {codebook, rate}; }
  [[nodiscard]] std::uint8_t LaunchCode() const {
    return trellis_code.Get(codebook, rate);
  }

  [[nodiscard]] std::size_t TrellisBytes() const noexcept {
    return static_cast<std::size_t>(k / 16) * (n / 16) *
           static_cast<std::size_t>(rate.TileWords()) * 2;
  }
};

/// CPU projection of a host trellis view. Block maps are checkpoint-to-model
/// permutations. Decode storage rounds the rotated input to binary16.
void GemvReference(const DeviceLinear& linear,
                   std::span<const std::uint32_t> input_blocks,
                   std::span<const std::uint32_t> output_blocks,
                   std::span<const float> x, std::span<float> y,
                   bool decode_storage);

/// Same-format expert descriptors. The caller owns both descriptor arrays.
struct ExpertFormat;
struct ExpertBank {
  const DeviceLinear* host;
  const DeviceLinear* device;
  std::uint32_t cols, rows, experts;
  const ExpertFormat* format;
};

using Exl3RouteTile = hip::moe::RouteTile;

struct ExpertMlp {
  ExpertBank gate, up, down;
};

}  // namespace gufo::quant::exl3

namespace gufo::hip {
// Measured crossover: larger matrices amortize WMMA at the second 8-row
// decode pass. Smaller ones do so at the third (GFX1151-KNOWHOW.md).
inline constexpr std::size_t kExl3WmmaMinRows = 17;
inline constexpr std::size_t kExl3WmmaMinRowsLarge = 9;
/// Weight elements (k x n) from which a projection counts as large.
inline constexpr std::uint64_t kExl3WmmaLargeElements = std::uint64_t{1} << 26;

/// The prefill row count from which `linear` takes the WMMA GEMM.
[[nodiscard]] inline std::size_t Exl3WmmaMinRows(
    const quant::exl3::DeviceLinear& linear) noexcept {
  return std::uint64_t{linear.k} * linear.n >= kExl3WmmaLargeElements
             ? kExl3WmmaMinRowsLarge
             : kExl3WmmaMinRows;
}

/// Which forward pass calls a projection.
enum class Exl3Pass { kDecodeVerify, kPrefillGemm };

}  // namespace gufo::hip

#endif  // GUFO_CORE_QUANT_EXL3_DEVICE_HPP_
