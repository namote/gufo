#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <variant>
#include <vector>

#include "src/core/config_fields.hpp"
#include "src/core/json_file.hpp"

namespace gufo::config {

inline const json::Value& Member(const json::Value& object,
                                 std::string_view name) {
  if (const auto* value = object.find(name))
    return *value;
  throw std::runtime_error("missing configuration field " + std::string(name));
}

inline double CheckedNumber(const json::Value& value, Field field) {
  const auto number = value.require_number();
  if (!field.Accepts(number))
    throw std::runtime_error(std::string("invalid configuration field ") +
                             field.name);
  return number;
}

inline double Number(const json::Value& object, Field field) {
  return CheckedNumber(Member(object, field.name), field);
}

inline std::uint32_t UInt(const json::Value& object, Field field) {
  return static_cast<std::uint32_t>(Number(object, field));
}

inline bool Boolean(const json::Value& object, std::string_view name) {
  const auto& value = Member(object, name);
  if (!value.is_bool())
    throw std::runtime_error("invalid configuration boolean " +
                             std::string(name));
  return value.as_bool();
}

using Names = std::initializer_list<std::string_view>;

// Serialized PretrainedConfig fields can accompany any transformer component.
inline bool HfMetadata(const std::string& key, const json::Value& v) {
  const auto one_of = [&](Names keys) {
    return std::ranges::find(keys, key) != keys.end();
  };
  const auto uint = [](const json::Value& n) {
    return n.is_number() && Field::Uint("").Accepts(n.as_double());
  };
  bool valid;
  if (one_of({"do_sample", "output_attentions", "output_hidden_states",
              "output_scores", "remove_invalid_values", "return_dict",
              "return_dict_in_generate", "tf_legacy_loss",
              "tie_word_embeddings", "torchscript", "use_bfloat16", "use_cache",
              "is_decoder"}))
    valid = v.is_bool();
  else if (one_of({"is_encoder_decoder", "add_cross_attention",
                   "tie_encoder_decoder"}))
    valid = v.is_bool() && !v.as_bool();
  else if (one_of({"_name_or_path", "dtype", "torch_dtype",
                   "transformers_version", "model_type", "tokenizer_class",
                   "prefix", "finetuning_task", "problem_type"}))
    valid = v.is_null() || v.is_string();
  else if (one_of({"id2label", "label2id", "auto_map", "task_specific_params",
                   "pruned_heads"}))
    valid = v.is_null() || v.is_object();
  else if (key == "architectures")
    valid = v.is_null() ||
            (v.is_array() && std::ranges::all_of(v.items(), [](const auto& x) {
               return x.is_string();
             }));
  else if (one_of({"begin_suppress_tokens", "suppress_tokens"}))
    valid =
        v.is_null() || (v.is_array() && std::ranges::all_of(v.items(), uint));
  else if (one_of({"eos_token_id", "forced_eos_token_id"}))
    valid = v.is_null() || uint(v) ||
            (v.is_array() && std::ranges::all_of(v.items(), uint));
  else if (one_of({"decoder_start_token_id", "bos_token_id",
                   "forced_bos_token_id", "sep_token_id", "pad_token_id",
                   "cross_attention_hidden_size"}))
    valid = v.is_null() || uint(v);
  else if (one_of({"chunk_size_feed_forward", "encoder_no_repeat_ngram_size",
                   "no_repeat_ngram_size", "max_length", "min_length",
                   "top_k"}))
    valid = uint(v);
  else if (one_of({"num_beam_groups", "num_beams", "num_return_sequences"}))
    valid = uint(v) && v.as_double() >= 1;
  else if (one_of({"top_p", "typical_p"}))
    valid = v.is_number() && Field::Real("", 0, 1).Accepts(v.as_double());
  else if (one_of({"diversity_penalty", "initializer_range", "length_penalty",
                   "temperature", "repetition_penalty"}))
    valid = v.is_number() && std::isfinite(v.as_double());
  else if (key == "early_stopping")
    valid = v.is_bool() || (v.is_string() && v.str() == "never");
  else if (key == "bad_words_ids")
    valid = v.is_null() ||
            (v.is_array() && std::ranges::all_of(v.items(), [&](const auto& x) {
               return x.is_array() && std::ranges::all_of(x.items(), uint);
             }));
  else if (key == "exponential_decay_length_penalty")
    valid = v.is_null() || (v.is_array() && v.size() == 2 &&
                            uint(v.items()[0]) && v.items()[1].is_number());
  else
    return false;
  if (!valid)
    throw std::runtime_error("invalid configuration field " + key);
  return true;
}

template<class Matches>
void CheckMembers(const json::Value& object, Matches matches, Names extra,
                  bool hf) {
  for (const auto& [key, value] : object.require_object()) {
    const bool standard = hf && HfMetadata(key, value);
    if (!matches(key) && !standard &&
        std::ranges::find(extra, key) == extra.end())
      throw std::runtime_error("unknown configuration field " + key);
  }
}

inline void CheckKeys(const json::Value& object, Names names, bool hf = false) {
  CheckMembers(
      object,
      [&](auto key) { return std::ranges::find(names, key) != names.end(); },
      {}, hf);
}

// Each schema entry binds a scalar, requires a fixed value, or names a child
// object interpreted by its own schema.
struct Entry {
  Field field;
  std::variant<std::monostate, std::uint32_t*, float*, json::Value> target;
  bool nullable = false;
  Entry(const char* key) : field(Field::Real(key)) {}
  Entry(Field field, std::uint32_t& out) : field(field), target(&out) {}
  Entry(Field field, float& out) : field(field), target(&out) {}
  Entry(Field field, json::Value value)
      : field(field), target(std::move(value)) {}
  Entry(const char* key, json::Value value)
      : Entry(Field::Real(key), std::move(value)) {}

  Entry(const char* key, std::initializer_list<json::Value> elements)
      : Entry(key, json::Value::array()) {
    for (const auto& element : elements)
      std::get<json::Value>(target).push_back(element);
  }
  Entry OrNull() const {
    Entry result = *this;
    result.nullable = true;
    return result;
  }
  bool Equal(const json::Value& input, const json::Value& expected) const {
    if (input.type() != expected.type())
      throw std::runtime_error(std::string("invalid configuration type for ") +
                               field.name);
    if (expected.is_array())
      return std::ranges::equal(
          input.items(), expected.items(),
          [&](const auto& a, const auto& b) { return Equal(a, b); });
    if (expected.is_number())
      return CheckedNumber(input, field) == expected.as_double();
    if (expected.is_string())
      return input.str() == expected.str();
    if (expected.is_bool())
      return input.as_bool() == expected.as_bool();
    return expected.is_null();
  }
  bool Decode(const json::Value& input) const {
    if (nullable && input.is_null())
      return true;
    if (const auto* u = std::get_if<std::uint32_t*>(&target))
      **u = static_cast<std::uint32_t>(CheckedNumber(input, field));
    else if (const auto* f = std::get_if<float*>(&target))
      **f = static_cast<float>(CheckedNumber(input, field));
    else if (const auto* fixed = std::get_if<json::Value>(&target))
      return Equal(input, *fixed);
    return true;
  }
};
using Schema = std::initializer_list<Entry>;

// Visit all fields so a geometry mismatch disabling one optional tower cannot
// hide malformed input. Missing defaulted fields retain their model defaults.
inline bool Matches(const json::Value& object, Schema required,
                    Schema optional = {}, bool hf = false, Schema family = {},
                    Schema extension = {}) {
  bool supported = true;
  CheckMembers(
      object,
      [&](const auto& name) {
        for (auto table : {required, optional, family, extension})
          for (const auto& entry : table)
            if (name == entry.field.name) {
              supported &= entry.Decode(Member(object, name));
              return true;
            }
        return false;
      },
      {}, hf);
  return std::ranges::all_of(required,
                             [&](const auto& entry) {
                               return object.find(entry.field.name);
                             }) &&
         supported;
}

inline void Read(const json::Value& object, Schema fields, Schema extra = {},
                 bool hf = false, Schema extension = {}) {
  if (!Matches(object, {}, extra, hf, fields, extension))
    throw std::runtime_error("unsupported configuration");
}

template<class Decoder>
void ReadDecoder(const json::Value& object, Decoder& out, Schema extension = {},
                 Schema extra = {}) {
  Read(object,
       {{vocab_size, out.vocab_size},
        {hidden_size, out.hidden_size},
        {intermediate_size, out.intermediate_size},
        {num_hidden_layers, out.num_hidden_layers},
        {num_attention_heads, out.num_attention_heads},
        {num_key_value_heads, out.num_key_value_heads},
        {head_dim, out.head_dim},
        {max_position_embeddings, out.max_position_embeddings},
        {rms_norm_eps, out.rms_norm_eps},
        {rope_theta, out.rope_theta}},
       extra, true, extension);
  CheckAttention(out.num_attention_heads, out.num_key_value_heads,
                 out.head_dim);
}

inline std::vector<std::uint32_t> UIntArray(const json::Value& value,
                                            Field element) {
  std::vector<std::uint32_t> result;
  for (const auto& item : value.require_array())
    result.push_back(static_cast<std::uint32_t>(CheckedNumber(item, element)));
  return result;
}

inline void ReadRopeScaling(const json::Value& parent,
                            std::vector<std::uint32_t>& sections,
                            bool& interleaved, std::uint32_t width) {
  if (const auto* rope = parent.find("rope_scaling")) {
    CheckKeys(*rope, {"rope_type", "type", "interleaved", "mrope_interleaved",
                      "mrope_section"});
    for (const auto* key : {"rope_type", "type"})
      if (const auto* value = rope->find(key);
          value && value->require_string() != "default")
        throw std::runtime_error("unsupported mRoPE type");
    if (const auto* value = rope->find("mrope_section")) {
      sections = UIntArray(*value, Field::Uint("mrope_section"));
    }
    if (rope->find("interleaved"))
      interleaved = Boolean(*rope, "interleaved");
    if (rope->find("mrope_interleaved")) {
      const bool axes = Boolean(*rope, "mrope_interleaved");
      if (rope->find("interleaved") && axes != interleaved)
        throw std::runtime_error("conflicting mRoPE interleave flags");
      interleaved = axes;
    }
  }
  if (sections.size() != 3 ||
      std::ranges::find(sections, 0U) != sections.end() ||
      std::uint64_t{sections[0]} + sections[1] + sections[2] != width / 2)
    throw std::runtime_error("invalid mRoPE axis dimensions");
}

inline void ReadLatents(const json::Value& object, std::span<float> mean,
                        std::span<float> deviation) {
  auto read = [&](Field field, std::span<float> result) {
    const auto& values = Member(object, field.name).require_array();
    if (values.size() != result.size())
      throw std::runtime_error("invalid latent normalization dimension");
    std::ranges::transform(values, result.begin(), [&](const auto& v) {
      return static_cast<float>(CheckedNumber(v, field));
    });
  };
  read(Field::Real("latents_mean"), mean);
  read(Field::Real("latents_std", std::numeric_limits<float>::denorm_min()),
       deviation);
}

// The public media config APIs report malformed files and metadata with
// nullopt.
template<class Decode>
auto ParseDocument(const std::string& text, Decode decode)
    -> std::optional<decltype(decode(json::Value{}))> {
  try {
    return decode(json::parse(text));
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

template<class Decode>
auto LoadDocument(const std::filesystem::path& path, Decode decode)
    -> std::optional<decltype(decode(json::Value{}))> {
  try {
    return decode(json::parse_file(path, SIZE_MAX, json::ParseMode::kUtf8));
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

// Format adapters can consume fields across family and model-specific steps.
// At the end, reject any key neither read nor declared as passive metadata.
class Object {
public:
  explicit Object(const json::Value& object) : object_(object) {
    object_.require_object();
  }
  const json::Value* find(std::string_view name) {
    known_.emplace(name);
    return object_.find(name);
  }
  const json::Value& Member(std::string_view name) {
    known_.emplace(name);
    return config::Member(object_, name);
  }
  double Number(Field f) { return CheckedNumber(Member(f.name), f); }
  std::uint32_t UInt(Field f) { return static_cast<std::uint32_t>(Number(f)); }
  double Optional(Field field, double fallback = 0) {
    const auto* value = find(field.name);
    return value ? CheckedNumber(*value, field) : fallback;
  }
  bool Boolean(std::string_view name) {
    known_.emplace(name);
    return config::Boolean(object_, name);
  }
  const std::string& String(std::string_view name) {
    return Member(name).require_string();
  }
  // Accepts only `expected`; another value of that type is a configuration
  // the reader does not implement.
  void Require(std::string_view name, json::Value expected) {
    const std::string key(name);
    const auto& value = Member(name);
    if (value.type() != expected.type() ||
        !Entry(Field::Real(key.c_str()), std::move(expected)).Decode(value))
      throw std::runtime_error("unsupported configuration value " + key);
  }
  void CheckKeys(Names extra = {}, bool hf = false) const {
    CheckMembers(
        object_, [&](const auto& key) { return known_.contains(key); }, extra,
        hf);
  }

private:
  const json::Value& object_;
  std::unordered_set<std::string> known_;
};

}  // namespace gufo::config
