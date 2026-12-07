#include "src/models/inkling2/dspark_layout.hpp"

#include <algorithm>
#include <thread>

#include "src/core/gguf_config_schema.hpp"
#include "src/core/weights/encoding.hpp"

namespace gufo::models::inkling2 {
namespace {

bool DraftFormat(core::GgmlType type) {
  return core::weights::UploadAccepts(
      core::weights::UploadRole::kRequantizeBf16, type);
}

bool Fail(std::string* why, std::string message) {
  if (why != nullptr)
    *why = std::move(message);
  return false;
}

}  // namespace

DraftSpec ReadDraftSpec(const core::GgufReader& file, float target_softcap) {
  namespace gg = gufo::config::gguf;
  namespace fields = gufo::config;
  using namespace dsp;
  if (file.GetMetadataString("general.architecture") != "dflash")
    throw std::runtime_error("invalid draft architecture");
  gg::Reader cfg(file, "dflash");
  const auto dimension = [&](gg::Field field, unsigned supported) {
    const unsigned value = cfg.UInt(field);
    if (value != supported)
      throw std::runtime_error("unsupported kernel shape for " +
                               cfg.Key(field));
    return value;
  };
  DraftSpec spec{dimension(fields::num_hidden_layers, kLayers),
                 dimension(fields::hidden_size, kEmbd),
                 dimension(fields::num_attention_heads, kHeads),
                 dimension(fields::num_key_value_heads, kKvHeads),
                 cfg.Optional(fields::head_dim, unsigned(kHead)),
                 dimension(fields::intermediate_size, kFf),
                 dimension(gg::block_size, kBlock)};
  if (spec.head_dim != kHead ||
      cfg.Optional(gg::value_dim, unsigned(kHead)) != kHead ||
      cfg.Optional(gg::rotary_dim, unsigned(kHead)) != kHead)
    throw std::runtime_error("unsupported drafter head shape");
  dimension(fields::sliding_window, kWindow + 1);
  if (cfg.Has(fields::max_position_embeddings))
    cfg.UInt(fields::max_position_embeddings);
  if (!std::ranges::equal(cfg.Array(gg::target_layers), kTargetFeatureVisits))
    throw std::runtime_error("unsupported drafter feature visits");
  const auto pattern = cfg.Array(gg::sliding_pattern, false);
  if (cfg.Has(gg::sliding_pattern)) {
    if (pattern.size() != spec.layers)
      throw std::runtime_error("invalid drafter sliding window pattern");
    for (unsigned layer = 0; layer < spec.layers; ++layer)
      if (pattern[layer] != WindowLayer(layer))
        throw std::runtime_error("unsupported drafter sliding window pattern");
  }
  for (const auto [field, expected] :
       {std::pair<gg::Field, bool>{"sample_from_anchor", false},
        {"has_confidence_head", false},
        {"has_markov_context", true}})
    if (cfg.Has(field) && cfg.Boolean(field) != expected)
      throw std::runtime_error("unsupported drafter " + cfg.Key(field));
  constexpr gg::Field softcap{"final_logit_softcapping", 0};
  if (cfg.Has(softcap))
    cfg.Expect<float>({{softcap, target_softcap}});
  spec.theta = cfg.Optional(fields::rope_theta, 1e6F);
  spec.eps = cfg.Optional(fields::rms_norm_eps, 1e-6F);
  cfg.CheckKeys();
  return spec;
}

std::optional<DraftMatrixType> ClassifyDraftMatrices(
    const DraftSpec& spec, const DraftTensorLookup& find, std::string* why) {
  std::optional<core::GgmlType> common;
  const auto matrices = spec.Matrices();
  for (unsigned l = 0; l < spec.layers; ++l) {
    for (const auto& m : matrices) {
      const std::string name =
          "blk." + std::to_string(l) + "." + std::string(m.suffix);
      const auto t = find(name);
      if (!t) {
        Fail(why, "missing tensor " + name);
        return std::nullopt;
      }
      if (t->columns != m.input_columns || t->rows != m.output_rows) {
        Fail(why, "unexpected tensor " + name + " (expected " +
                      std::to_string(m.output_rows) + " rows of " +
                      std::to_string(m.input_columns) + " values)");
        return std::nullopt;
      }
      if (!DraftFormat(t->type)) {
        Fail(why, name + " is " + std::string(core::ToString(t->type)) +
                      ", expected " +
                      std::string(core::weights::kBfloatRequantizationFormats));
        return std::nullopt;
      }
      if (common && *common != t->type) {
        Fail(why, name + " is " + std::string(core::ToString(t->type)) +
                      ", the other layer matrices " +
                      std::string(core::ToString(*common)));
        return std::nullopt;
      }
      common = t->type;
    }
  }
  return common;
}

std::optional<DraftMatrixType> ClassifyDraftMatrices(
    const DraftSpec& spec, const core::GgufReader& reader, std::string* why) {
  return ClassifyDraftMatrices(
      spec,
      [&](std::string_view name) -> std::optional<DraftTensorMeta> {
        const auto* t = reader.FindTensor(name);
        if (t == nullptr)
          return std::nullopt;
        if (t->dimensions.size() != 2)
          return DraftTensorMeta{t->type};
        return DraftTensorMeta{t->type, t->dimensions[0], t->dimensions[1]};
      },
      why);
}

void QuantizeBf16ToQ8_0(const std::uint16_t* src, std::uint64_t n,
                        std::uint8_t* dst) {
  core::weights::EncodeRowsQ8_0(core::GgmlType::kBF16,
                                reinterpret_cast<const std::uint8_t*>(src), 64,
                                n / 32, 32, dst);
}

void QuantizeBf16ToQ8_0Parallel(const std::uint16_t* src, std::uint64_t n,
                                std::uint8_t* dst) {
  core::weights::EncodeRowsQ8_0Parallel(
      core::GgmlType::kBF16, reinterpret_cast<const std::uint8_t*>(src), 64,
      n / 32, 32, dst,
      std::clamp(std::thread::hardware_concurrency(), 1U, 16U));
}

bool DraftTargetSupported(core::GgmlType token_embd, core::GgmlType output,
                          std::string* why) {
  if (!DraftFormat(token_embd))
    return Fail(why,
                "DSpark needs a " +
                    std::string(core::weights::kBfloatRequantizationFormats) +
                    " token embedding, not " +
                    std::string(core::ToString(token_embd)));
  if (!DraftFormat(output))
    return Fail(why,
                "DSpark needs a " +
                    std::string(core::weights::kBfloatRequantizationFormats) +
                    " LM head, not " + std::string(core::ToString(output)));
  return true;
}

}  // namespace gufo::models::inkling2
