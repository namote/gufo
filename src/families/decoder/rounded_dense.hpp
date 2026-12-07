#pragma once

#include <array>
#include <cstddef>

#include "src/families/decoder/definition.hpp"

namespace gufo::families::decoder {

template<class Norm>
struct RoundedDenseWeights {
  const void* q{nullptr};
  const void* k{nullptr};
  const void* v{nullptr};
  const void* o{nullptr};
  const void* gate{nullptr};
  const void* up{nullptr};
  const void* down{nullptr};
  Norm input_norm;
  Norm q_norm;
  Norm k_norm;
  Norm post_norm;
};

struct RoundedDenseRows {
  void* normalized;
  float* query;
  float* key;
  float* value;
  float* attention_projection;
  float* gate;
  float* up;
  float* feed_forward;
};

// The input is already normalized. Each residual also prepares the norm of
// its consumer, including the final norm after the last layer. The lowering
// binds the resident projection and attention routes and the KV layout.
template<class Projection>
void RunRoundedDenseBlock(const auto& config, const auto& weights,
                          const RoundedDenseRows& x, std::size_t rows,
                          const float* next_norm, auto project_group,
                          auto project, auto attend, auto residual_norm,
                          auto activate) {
  const std::size_t q_width = config.num_attention_heads * config.head_dim;
  const std::size_t kv_width = config.num_key_value_heads * config.head_dim;
  const std::array<Projection, 3> qkv{{
      {weights.q, x.query, q_width},
      {weights.k, x.key, kv_width},
      {weights.v, x.value, kv_width},
  }};
  project_group(qkv, x.normalized, rows, config.hidden_size);
  attend();
  project(weights.o, x.normalized, x.attention_projection, rows,
          config.hidden_size, q_width);
  Normalized(
      [&] {
        residual_norm(x.attention_projection, weights.post_norm.values.get());
      },
      [&] {
        const std::array<Projection, 2> gate_up{{
            {weights.gate, x.gate, config.intermediate_size},
            {weights.up, x.up, config.intermediate_size},
        }};
        project_group(gate_up, x.normalized, rows, config.hidden_size);
        activate(x.gate, x.up, x.normalized, rows * config.intermediate_size);
        project(weights.down, x.normalized, x.feed_forward, rows,
                config.hidden_size, config.intermediate_size);
      },
      [&] { residual_norm(x.feed_forward, next_norm); });
}

}  // namespace gufo::families::decoder
