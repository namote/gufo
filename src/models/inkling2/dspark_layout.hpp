// The tensor-type checks of the DSpark drafter loader (Drafter::Open), host
// only so the plan test covers them without a GPU.
//
// A drafter GGUF holds its 27 layer matrices all as Q8_0 (Unsloth's
// dspark-Inkling-2-Mini-Q8_0) or all as BF16 (our official-precision
// conversion, the checkpoint's own values); the drafter runs the int8 or the
// exact BF16 kernels accordingly (I7A-DESIGN.md section 5). It borrows the
// target's token embedding (the anchor row) and LM head (the proposal head),
// each Q8_0 or BF16, independently of its own matrices.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

#include "src/core/gguf_reader.hpp"
#include "src/models/inkling2/dspark_shape.hpp"

namespace gufo::models::inkling2 {

enum class DraftMatrixType { kQ8_0, kBF16 };

/// One layer matrix of the drafter: `blk.N.<suffix>`, `elements` values.
struct DraftMatrix {
  std::string_view suffix;
  std::uint64_t input_columns, output_rows;
  std::uint64_t elements = input_columns * output_rows;
};
inline constexpr DraftMatrix kDraftMatrices[] = {
    {"attn_q.weight", 2304, 3072},     {"attn_k.weight", 2304, 1024},
    {"attn_v.weight", 2304, 1024},     {"attn_output.weight", 3072, 2304},
    {"ffn_gate.weight", 2304, 9216},   {"ffn_up.weight", 2304, 9216},
    {"ffn_down.weight", 9216, 2304},   {"attn_k_ctx.weight", 2304, 1024},
    {"attn_v_ctx.weight", 2304, 1024},
};

/// What the loader knows about a tensor of the file.
struct DraftTensorMeta {
  core::GgmlType type = core::GgmlType::kF32;
  std::uint64_t columns = 0, rows = 0;
};
/// The tensor named so, or nullopt when the file has none.
using DraftTensorLookup =
    std::function<std::optional<DraftTensorMeta>(std::string_view)>;

/// The common type of the 27 layer matrices, or nullopt (with `*why`) when
/// one is missing, has another size, is neither Q8_0 nor BF16, or differs
/// from the others.
[[nodiscard]] std::optional<DraftMatrixType> ClassifyDraftMatrices(
    const DraftTensorLookup& find, std::string* why);
[[nodiscard]] std::optional<DraftMatrixType> ClassifyDraftMatrices(
    const core::GgufReader& reader, std::string* why);

/// Bytes of `n` values (n % 32 == 0) as Q8_0 blocks (2-byte scale + 32 int8).
[[nodiscard]] constexpr std::uint64_t Q8_0Bytes(std::uint64_t n) {
  return n / 32 * 34;
}
/// `n` BF16 values (n % 32 == 0) to ggml Q8_0 blocks, by llama.cpp's
/// reference rule (quantize_row_q8_0_ref, which llama-quantize applies): per
/// block d = amax / 127, id = d ? 1 / d : 0, q = roundf(x * id) (half away
/// from zero), and d stored as FP16 rounded to nearest even.
void QuantizeBf16ToQ8_0(const std::uint16_t* src, std::uint64_t n,
                        std::uint8_t* dst);
/// QuantizeBf16ToQ8_0 in slices of blocks on up to 16 threads (the same
/// bytes); the calling thread takes the slices no thread could start for.
/// Like QuantizeBf16ToQ8_0, `n` must be whole blocks (n % 32 == 0).
void QuantizeBf16ToQ8_0Parallel(const std::uint16_t* src, std::uint64_t n,
                                std::uint8_t* dst);

/// Whether the drafter can borrow a target token embedding and LM head of
/// these types (each Q8_0 or BF16).
[[nodiscard]] bool DraftTargetSupported(core::GgmlType token_embd,
                                        core::GgmlType output,
                                        std::string* why);

}  // namespace gufo::models::inkling2
