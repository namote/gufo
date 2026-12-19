#pragma once

// Mistral 5 chat framing (tekken v15 instruct format), its reasoning effort
// and the text its generated tokens decode to for the serving scanners.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/chat/request.hpp"
#include "src/core/chat/tool_dialect.hpp"
#include "src/core/reasoning.hpp"
#include "src/core/text/tekken.hpp"

namespace gufo::models::mistral5 {

/// The efforts the model's settings accept (tekken.json
/// model_settings_builder.reasoning_effort: low, high, max).
enum class ReasoningEffort : std::uint8_t { kLow, kHigh, kMax };

[[nodiscard]] std::string_view EffortName(ReasoningEffort effort) noexcept;

/// Maps the provider-neutral options onto the model's efforts; an unset
/// effort is the builder's default, high. The model always reasons, so
/// disabled reasoning is std::invalid_argument.
[[nodiscard]] ReasoningEffort ResolveReasoningEffort(
    const ReasoningOptions& reasoning);

/// The tool-call form the model writes: [TOOL_CALLS]name[ARGS]{json}.
inline constexpr tokenization::ToolFormat kToolFormat =
    tokenization::ToolFormat::kNamedJson;

struct ImageRenderer;
struct Vision;

class ChatTemplate {
public:
  /// Resolves the framing tokens by their spellings. Throws
  /// std::invalid_argument when the vocabulary lacks one. The tokenizer must
  /// outlive the template.
  explicit ChatTemplate(const tokenization::TekkenTokenizer& tokenizer);

  void CheckImageTokens(const Vision&) const;

  struct Offsets {
    std::size_t continuation{};  ///< First generated assistant token.
    std::size_t system{};  ///< Shared instructions and tools before settings.
  };

  /// The prompt token IDs for `request`: BOS, then each message in order.
  /// Control tokens are inserted by ID; all message text is ordinary text.
  /// For a continued answer, return its start in the prompt for penalties.
  /// Throws std::invalid_argument for a request the format cannot express.
  [[nodiscard]] std::vector<std::uint32_t> Render(
      const server::ChatRequest& request, Offsets* offsets = nullptr,
      const ImageRenderer* images = nullptr) const;

  /// Appends the text the serving scanners read for generated `ids`: the
  /// reasoning delimiters as this server's <think> and </think>, the
  /// tool-call markers by their spellings (NamedJsonToolSyntax), every other
  /// control token omitted and ordinary tokens as their bytes.
  void DecodeGenerated(std::span<const std::uint32_t> ids,
                       std::string* text) const;

  /// The inverse of DecodeGenerated: the marker spellings in `text` become
  /// their tokens and the rest is ordinary text, appended to `ids`.
  void EncodeGenerated(std::string_view text,
                       std::vector<std::uint32_t>* ids) const;

  /// Count only generated tokens of an opened or resumed thought, up to
  /// the first [/THINK] or tool call. A generated [THINK] counts too.
  [[nodiscard]] std::size_t CountReasoningTokens(
      std::span<const std::uint32_t> ids,
      server::OutputPhase initial = server::OutputPhase::kAuto) const;

  [[nodiscard]] std::uint32_t eos() const noexcept { return ids_.eos; }

private:
  struct Ids {
    std::uint32_t bos;
    std::uint32_t eos;
    std::uint32_t inst;
    std::uint32_t inst_end;
    std::uint32_t tools;
    std::uint32_t tools_end;
    std::uint32_t results;
    std::uint32_t results_end;
    std::uint32_t tool_calls;
    std::uint32_t args;
    std::uint32_t system;
    std::uint32_t system_end;
    std::uint32_t think;
    std::uint32_t think_end;
    std::uint32_t settings;
    std::uint32_t settings_end;
  };

  /// A control token DecodeGenerated spells as text.
  struct Marker {
    std::uint32_t id;
    std::string_view spelling;
  };
  [[nodiscard]] std::array<Marker, 4> Markers() const;

  void Text(std::string_view text, std::vector<std::uint32_t>* ids) const;
  void Content(const tokenization::ChatMessage& message,
               const ImageRenderer* images, std::size_t* picture,
               std::vector<std::uint32_t>* ids) const;
  void Assistant(const tokenization::ChatMessage& message, bool prefix,
                 bool prefix_reasoning, Offsets* offsets,
                 std::vector<std::uint32_t>* ids) const;

  const tokenization::TekkenTokenizer& tokenizer_;
  Ids ids_;
};

}  // namespace gufo::models::mistral5
