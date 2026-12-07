#pragma once
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace gufo::config {
// A binding supplies the destination's model default when the field is absent.
// Required reads use the same field and range through Number or UInt.
struct Field {
  const char* name;
  const char* wire;
  double minimum, maximum;
  bool integer;
  constexpr Field(const char* key, double low = 1, double high = UINT32_MAX,
                  bool integral = true)
      : name(key), wire(key), minimum(low), maximum(high), integer(integral) {}
  constexpr operator const char*() const { return name; }
  constexpr Field Wire(const char* key) const {
    Field alias = *this;
    alias.wire = key;
    return alias;
  }
  bool Accepts(double number) const {
    return std::isfinite(number) && number >= minimum && number <= maximum &&
           (!integer || std::trunc(number) == number);
  }

  static constexpr Field Uint(const char* name, double min = 0,
                              double max = UINT32_MAX) {
    return {name, min, max, true};
  }
  static constexpr Field Real(const char* name, double min = -FLT_MAX,
                              double max = FLT_MAX) {
    return {name, min, max, false};
  }
};

inline constexpr auto hidden_size =
    Field::Uint("hidden_size", 1).Wire("embedding_length");
inline constexpr auto intermediate_size =
    Field::Uint("intermediate_size", 1).Wire("feed_forward_length");
inline constexpr auto num_hidden_layers =
    Field::Uint("num_hidden_layers", 1).Wire("block_count");
inline constexpr auto num_attention_heads =
    Field::Uint("num_attention_heads", 1).Wire("attention.head_count");
inline constexpr auto num_key_value_heads =
    Field::Uint("num_key_value_heads", 1).Wire("attention.head_count_kv");
inline constexpr auto head_dim =
    Field::Uint("head_dim", 1).Wire("attention.key_length");
inline constexpr auto vocab_size = Field::Uint("vocab_size", 1);
inline constexpr auto max_position_embeddings =
    Field::Uint("max_position_embeddings", 1).Wire("context_length");
inline constexpr auto sliding_window =
    Field::Uint("sliding_window", 1).Wire("attention.sliding_window");
inline constexpr auto full_attention_interval =
    Field::Uint("full_attention_interval", 1);
inline constexpr auto linear_conv_kernel_dim =
    Field::Uint("linear_conv_kernel_dim", 1).Wire("ssm.conv_kernel");
inline constexpr auto linear_key_head_dim =
    Field::Uint("linear_key_head_dim", 1).Wire("ssm.state_size");
inline constexpr auto linear_num_key_heads =
    Field::Uint("linear_num_key_heads", 1).Wire("ssm.group_count");
inline constexpr auto linear_num_value_heads =
    Field::Uint("linear_num_value_heads", 1).Wire("ssm.time_step_rank");
inline constexpr auto linear_value_head_dim =
    Field::Uint("linear_value_head_dim", 1);
inline constexpr auto num_experts =
    Field::Uint("num_experts", 1).Wire("expert_count");
inline constexpr auto num_experts_per_tok =
    Field::Uint("num_experts_per_tok", 1).Wire("expert_used_count");
inline constexpr auto moe_intermediate_size =
    Field::Uint("moe_intermediate_size", 1).Wire("expert_feed_forward_length");
inline constexpr auto shared_expert_intermediate_size =
    Field::Uint("shared_expert_intermediate_size", 1)
        .Wire("expert_shared_feed_forward_length");
inline constexpr auto bos_token_id = Field::Uint("bos_token_id");
inline constexpr auto eos_token_id = Field::Uint("eos_token_id");
inline constexpr auto rope_theta =
    Field::Real("rope_theta", std::numeric_limits<float>::denorm_min())
        .Wire("rope.freq_base");
inline constexpr auto rms_norm_eps =
    Field::Real("rms_norm_eps", std::numeric_limits<float>::denorm_min())
        .Wire("attention.layer_norm_rms_epsilon");
inline constexpr auto partial_rotary_factor =
    Field::Real("partial_rotary_factor", 0, 1);

inline void CheckAttention(std::uint32_t heads, std::uint32_t kv_heads,
                           std::uint32_t width) {
  if (!heads || !kv_heads || heads % kv_heads || !width || width % 2 ||
      heads > UINT32_MAX / width)
    throw std::runtime_error("invalid attention head geometry");
}

namespace gguf {
using config::Field;
inline constexpr auto value_dim = Field{"attention.value_length"};
inline constexpr auto rotary_dim = Field{"rope.dimension_count", 0};
inline constexpr auto rope_sections = Field{"rope.dimension_sections"};
inline constexpr auto inner = Field{"ssm.inner_size"};
inline constexpr auto mtp = Field{"nextn_predict_layers", 0};
inline constexpr Field image_size{"image_size"};
inline constexpr Field patch_size{"patch_size"};
inline constexpr Field spatial_merge_size{"spatial_merge_size"};
inline constexpr Field projection_dim{"projection_dim"};
inline constexpr Field mean{"image_mean"};
inline constexpr Field stddev{"image_std"};
inline constexpr Field block_size{"block_size"};
inline constexpr Field target_layers{"target_layers"};
inline constexpr Field sliding_pattern{"attention.sliding_window_pattern"};
inline constexpr auto norm_eps =
    config::rms_norm_eps.Wire("attention.layer_norm_epsilon");
}  // namespace gguf
}  // namespace gufo::config
