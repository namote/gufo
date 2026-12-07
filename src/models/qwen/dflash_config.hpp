#pragma once

#include "src/core/config_fields.hpp"
#include "src/models/qwen/dflash_weights.hpp"

namespace gufo::speculative {

// The GGUF and JSON loaders bind the same required dimensions. The nested
// diffusion fields have the same spelling in both formats.
template<class Source>
void ReadDraftDimensions(QwenDFlashWeights& weights, Source& decoder,
                         Source& diffusion) {
  namespace gg = config::gguf;
  auto& c = weights.config;
  auto& d = weights.dflash_config;
  c.architecture = "dflash";
  c.full_attention_interval = 1;
  c.mtp_num_layers = 0;
  c.hidden_size = decoder.UInt(config::hidden_size);
  c.intermediate_size = decoder.UInt(config::intermediate_size);
  c.num_attention_heads = decoder.UInt(config::num_attention_heads);
  c.num_key_value_heads = decoder.UInt(config::num_key_value_heads);
  c.head_dim = decoder.UInt(config::head_dim);
  c.context_length = decoder.UInt(config::max_position_embeddings);
  c.num_layers = decoder.UInt(config::num_hidden_layers);
  d.sliding_window = decoder.UInt(config::sliding_window);
  d.num_layers = c.num_layers;
  d.block_size = diffusion.UInt(config::Field::Uint(gg::block_size.name, 2));
  d.conv_kernel_size =
      diffusion.UInt(config::Field::Uint("conv_kernel_size", 1));
  d.conv_group_size = diffusion.UInt(config::Field::Uint("conv_group_size", 1));
  d.selector_rank = diffusion.UInt(config::Field::Uint("selector_rank", 1));
  d.selector_top_k =
      diffusion.UInt(config::Field::Uint("selector_top_k", 1, 16));
  if (c.hidden_size % d.conv_group_size ||
      c.num_attention_heads % c.num_key_value_heads ||
      d.sliding_window < d.block_size)
    throw std::runtime_error("DFlash-2 config has an invalid topology");
}

inline void ValidateDraftRotary(const models::qwen::ModelConfig& c) {
  if (!c.rotary_dim || c.rotary_dim > c.head_dim || c.rotary_dim % 2)
    throw std::runtime_error("DFlash-2 config has an invalid rotary dimension");
}

}  // namespace gufo::speculative
