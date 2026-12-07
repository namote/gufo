#pragma once

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <unordered_set>

#include "src/core/config_fields.hpp"
#include "src/core/gguf_reader.hpp"

namespace gufo::config::gguf {

// Both dense and mixture decoders bind the same attention and recurrent
// dimensions. Each model supplies destinations and its presence policy.
struct DecoderDimensions {
  std::uint32_t &hidden_size, &context_length, &query_heads, &key_value_heads,
      &full_interval, &conv_kernel, &state_size, &key_groups, &value_heads,
      &inner_size;
};

class Reader {
public:
  Reader(const core::GgufReader& reader, std::string_view architecture)
      : reader_(reader), prefix_(std::string(architecture) + ".") {}

  std::string Key(Field f) const { return prefix_ + f.wire; }

  bool Has(Field f) {
    known_.insert(f.wire);
    return reader_.FindMetadata(Key(f)) != nullptr;
  }

  std::uint32_t UInt(Field f) {
    const auto value = reader_.GetMetadataUint32(Key(f));
    if (!Has(f))
      throw std::runtime_error(Key(f) + " is missing");
    if (!value || !f.Accepts(*value))
      throw std::runtime_error("invalid GGUF integer " + Key(f));
    return *value;
  }

  float Float(Field f) {
    const auto value = reader_.GetMetadataFloat32(Key(f));
    if (!Has(f) || !value || !std::isfinite(*value) || *value < f.minimum ||
        *value > f.maximum)
      throw std::runtime_error("invalid GGUF float " + Key(f));
    return *value;
  }

  std::string_view String(Field f) {
    const auto value = reader_.GetMetadataString(Key(f));
    if (!Has(f) || !value)
      throw std::runtime_error("invalid GGUF string " + Key(f));
    return *value;
  }

  std::span<const double> Reals(Field f) {
    const auto values = reader_.GetMetadataFloatArray(Key(f));
    if (!Has(f) || values.empty() ||
        !std::ranges::all_of(values, [](double x) { return std::isfinite(x); }))
      throw std::runtime_error("invalid GGUF float array " + Key(f));
    return values;
  }

  bool Boolean(Field f) {
    const auto value = reader_.GetMetadataBool(Key(f));
    if (!Has(f) || !value)
      throw std::runtime_error("invalid GGUF boolean " + Key(f));
    return *value;
  }

  std::uint32_t Optional(Field f, std::uint32_t fallback) {
    return Has(f) ? UInt(f) : fallback;
  }
  float Optional(Field f, float fallback) {
    return Has(f) ? Float(f) : fallback;
  }

  // Requiredness belongs to the consuming schema. An optional row inherits
  // the model's initialized value when the serialized field is absent.
  struct Binding {
    Field field;
    std::variant<std::uint32_t*, float*> output;
  };
  void Read(std::initializer_list<Binding> fields, bool required = true) {
    for (const auto& [f, target] : fields) {
      if (!required && !Has(f))
        continue;
      if (auto u = std::get_if<std::uint32_t*>(&target))
        **u = UInt(f);
      else
        *std::get<float*>(target) = Float(f);
    }
  }

  void Decoder(DecoderDimensions d, bool required) {
    Read({{hidden_size, &d.hidden_size},
          {max_position_embeddings, &d.context_length},
          {num_attention_heads, &d.query_heads},
          {num_key_value_heads, &d.key_value_heads},
          {full_attention_interval, &d.full_interval},
          {linear_conv_kernel_dim, &d.conv_kernel},
          {linear_key_head_dim, &d.state_size},
          {linear_num_key_heads, &d.key_groups},
          {linear_num_value_heads, &d.value_heads},
          {inner, &d.inner_size}},
         required);
  }

  void RecurrentLayers(std::uint32_t total, std::uint32_t trunk,
                       std::uint32_t stride) {
    constexpr Field field{"attention.recurrent_layers"};
    if (!Has(field))
      return;
    const auto flags = Array(field);
    if (!stride || flags.size() != total)
      throw std::runtime_error(Key(field) + " has invalid length");
    for (std::size_t i = 0; i < flags.size(); ++i)
      if (flags[i] != (i < trunk && (i + 1) % stride != 0))
        throw std::runtime_error(Key(field) +
                                 " disagrees with attention interval");
  }

  template<class T>
  void Expect(std::initializer_list<std::pair<Field, T>> fields) {
    for (auto [f, expected] : fields) {
      T actual;
      if constexpr (std::is_floating_point_v<T>) {
        actual = Float(f);
        if (std::abs(actual - expected) <= 1e-5F * std::abs(expected))
          continue;
      } else {
        actual = UInt(f);
        if (actual == expected)
          continue;
      }
      throw std::runtime_error(Key(f) + " is " + std::to_string(actual) +
                               ", expected " + std::to_string(expected));
    }
  }

  std::vector<std::uint64_t> Array(Field f, bool required = true) {
    if (!Has(f) && !required)
      return {};
    const auto* meta = reader_.FindMetadata(Key(f));
    if (meta) {
      if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&meta->value))
        return *u;
      if (const auto* s = std::get_if<std::vector<std::int64_t>>(&meta->value);
          s && std::ranges::none_of(*s, [](auto v) { return v < 0; }))
        return {s->begin(), s->end()};
    }
    throw std::runtime_error("invalid GGUF integer array " + Key(f));
  }

  // Other GGUF namespaces describe the container, tokenizer, or a separate
  // component. This reader owns the selected architecture namespace.
  void CheckKeys(std::initializer_list<std::string_view> other = {},
                 std::initializer_list<std::string_view> children = {}) const {
    for (auto key : reader_.GetMetadataKeys()) {
      if (!key.starts_with(prefix_))
        continue;
      auto suffix = key.substr(prefix_.size());
      if (auto dot = suffix.find('.');
          dot != suffix.npos &&
          std::ranges::find(children, suffix.substr(0, dot)) != children.end())
        continue;
      if (!known_.contains(suffix) &&
          std::ranges::find(other, suffix) == other.end())
        throw std::runtime_error("unknown GGUF configuration field " +
                                 std::string(key));
    }
  }

private:
  const core::GgufReader& reader_;
  std::string prefix_;
  std::unordered_set<std::string_view> known_;
};

}  // namespace gufo::config::gguf
