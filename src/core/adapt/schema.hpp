#ifndef GUFO_CORE_ADAPT_SCHEMA_HPP_
#define GUFO_CORE_ADAPT_SCHEMA_HPP_

// The per-session additive layer's model geometry (plan/shared/survey/host.md
// section 3.2.1): which matrices a model has, which of them the runtime can
// adapt, and how a LoRA file's tensor or module names map onto them. Each
// model declares one constexpr role table (MatrixRule) and builds the
// concrete schema from its configuration; nothing here knows a model.

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::adapt {

/// What a matrix computes, independent of the model's tensor names.
enum class MatrixRole : std::uint8_t {
  kOutputHead,  ///< logits = W x (the AR head; MTP heads that share it too)
  kEmbedding,   ///< token embedding rows
  kAttnQ,       ///< query (may carry an output gate: Qwen's 2 x q rows)
  kAttnK,
  kAttnV,
  kAttnQkv,   ///< fused q|k|v (or a linear-attention layer's q|k|v)
  kAttnGate,  ///< a linear-attention layer's output gate (z)
  kAttnOut,   ///< attention output projection (writer)
  kSsmBeta,
  kSsmAlpha,
  kSsmOut,  ///< linear-attention output projection (writer)
  kIndexerQ,
  kIndexerK,
  kRouter,
  kFfnGate,  ///< dense FFN
  kFfnUp,
  kFfnDown,     ///< dense FFN down (writer)
  kExpertGate,  ///< routed experts, [experts][out][in]
  kExpertUp,
  kExpertDown,  ///< routed expert down (writer)
  kSharedGate,  ///< shared expert
  kSharedUp,
  kSharedDown,  ///< shared expert down (writer)
  kMtpProj,     ///< MTP block's input projection (eh_proj)
  /// Routed experts' gate and up rows in one matrix, [experts][2 ff][in] in
  /// the file's row order (Inkling 2's ffn_gate_up_exps).
  kExpertGateUp,
  kCount
};

[[nodiscard]] std::string_view RoleName(MatrixRole role) noexcept;

/// How the model weights a routed expert's output (host.md 3.2.4).
enum class ExpertGate : std::uint8_t {
  kNone,              ///< not a routed expert matrix
  kWeightBeforeDown,  ///< routing weight folded into the down input
  kWeightAfterDown,   ///< each expert's down output times its weight
  kSharedScalarGate,  ///< shared expert scaled by one sigmoid gate
};

/// The basis of the input the route materialises for the matrix.
enum class InputBasis : std::uint8_t {
  kPlain,
  /// EXL3: the kernel consumes a Hadamard-rotated input; a route that
  /// exposes only the rotated input needs A folded (A' x_rot = A x).
  kHadamard,
};

/// One matrix instance: `layer` is kGlobalLayer for model-wide matrices.
inline constexpr std::uint16_t kGlobalLayer = 0xFFFF;
struct MatrixId {
  MatrixRole role{MatrixRole::kCount};
  std::uint16_t layer{kGlobalLayer};
  friend constexpr bool operator==(MatrixId, MatrixId) = default;
};

/// A model's constexpr role table entry. Patterns use "{L}" for the layer
/// and "{E}" (PEFT only) for an expert index. `peft` lists module paths
/// (without the "base_model.model." prefix and the ".lora_A.weight" suffix)
/// that map 1:1 onto the tensor; per-expert modules stack into the expert
/// dimension.
struct MatrixRule {
  std::string_view gguf;
  MatrixRole role;
  ExpertGate gate = ExpertGate::kNone;
  std::array<std::string_view, 3> peft{};
};

/// A concrete matrix of the schema.
struct SchemaMatrix {
  std::string tensor;  ///< GGUF base tensor name
  MatrixId id;
  std::uint32_t in = 0;
  std::uint32_t out = 0;
  std::uint32_t experts = 0;  ///< 0 for a dense matrix
  ExpertGate gate = ExpertGate::kNone;
  InputBasis basis = InputBasis::kPlain;
  /// The runtime adds a LoRA delta after this matrix on every route.
  /// Adapters naming a matrix without a hook are refused at load.
  bool adaptable = false;
  std::vector<std::string> peft;  ///< "{L}" substituted, "{E}" kept
};

/// A PEFT module resolved onto the schema.
struct PeftTarget {
  std::size_t matrix = 0;  ///< index into AdaptationSchema::matrices
  std::optional<std::uint32_t> expert;
};

class AdaptationSchema {
public:
  AdaptationSchema() = default;
  AdaptationSchema(std::string architecture, std::uint32_t hidden,
                   std::uint32_t layers)
      : architecture_(std::move(architecture)),
        hidden_(hidden),
        layers_(layers) {}

  /// Adds `rule` at `layer` (kGlobalLayer for a model-wide tensor). Throws
  /// std::invalid_argument on a duplicate tensor name.
  void Add(const MatrixRule& rule, std::uint16_t layer, std::uint32_t in,
           std::uint32_t out, std::uint32_t experts = 0,
           InputBasis basis = InputBasis::kPlain, bool adaptable = false);

  [[nodiscard]] const std::string& architecture() const noexcept {
    return architecture_;
  }
  [[nodiscard]] std::uint32_t hidden() const noexcept { return hidden_; }
  [[nodiscard]] std::uint32_t layers() const noexcept { return layers_; }
  [[nodiscard]] std::span<const SchemaMatrix> matrices() const noexcept {
    return matrices_;
  }
  [[nodiscard]] const SchemaMatrix* FindTensor(std::string_view tensor) const;
  [[nodiscard]] const SchemaMatrix* Find(MatrixId id) const;
  /// `module` without the PEFT prefix/suffix; nullopt when no rule maps it.
  [[nodiscard]] std::optional<PeftTarget> FindPeftModule(
      std::string_view module) const;
  /// Marks every matrix of `role` adaptable (the runtime has its hook).
  void SetAdaptable(MatrixRole role, bool adaptable = true);

private:
  std::string architecture_;
  std::uint32_t hidden_ = 0;
  std::uint32_t layers_ = 0;
  std::vector<SchemaMatrix> matrices_;
  std::unordered_map<std::string, std::size_t> by_tensor_;
  std::unordered_map<std::string, std::size_t> by_module_;
  /// (pattern with "{E}", matrix) for expert modules.
  std::vector<std::pair<std::string, std::size_t>> expert_modules_;
};

/// `pattern` with every "{L}" replaced by `layer`.
[[nodiscard]] std::string ExpandLayer(std::string_view pattern,
                                      std::uint32_t layer);

/// The index matched by "{E}" when `text` equals `pattern` with "{E}" a
/// decimal integer; nullopt otherwise.
[[nodiscard]] std::optional<std::uint32_t> MatchExpert(std::string_view pattern,
                                                       std::string_view text);

}  // namespace gufo::adapt

#endif  // GUFO_CORE_ADAPT_SCHEMA_HPP_
