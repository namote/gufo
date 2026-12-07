#pragma once

#include <algorithm>
#include <cstdint>
#include <ranges>
#include <span>
#include <type_traits>

#include "src/families/decoder/binding.hpp"

namespace gufo::families::decoder {

// Attention and recurrence have independent dense state planes. Draft layers
// following the trunk always use attention and own separate storage.
struct HybridLayers {
  unsigned layers, interval;
  constexpr unsigned AttentionBefore(unsigned layer) const {
    return interval ? layer / interval : 0;
  }
  constexpr unsigned RecurrentBefore(unsigned layer) const {
    return layer - AttentionBefore(layer);
  }
  constexpr bool FullAttention(unsigned layer) const {
    return interval && layer % interval == interval - 1;
  }
  constexpr bool Recurrent(unsigned layer) const {
    return layer < layers && !FullAttention(layer);
  }
  constexpr auto StateLayers(bool recurrent) const {
    return std::views::iota(0U, layers) |
           std::views::filter([layout = *this, recurrent](unsigned i) {
             return layout.Recurrent(i) == recurrent;
           });
  }
};

struct Repetitions {
  unsigned first{}, end{}, passes{1};
  constexpr unsigned width() const { return end - first; }
  constexpr bool contains(unsigned layer) const {
    return first <= layer && layer < end;
  }
};

enum class Residual { Add, HyperConnection, AttentionMix };
enum class Block { Dense, Experts };

// A lowering binds the normalized mixer and feed-forward operations for its
// residual representation. Repeated visits can join a controller message
// before each norm. The bound kernels may fuse the norm or residual update.
template<class Normalize, class Compute, class Combine>
auto Normalized(Normalize norm, Compute operation, Combine residual) {
  if constexpr (std::is_void_v<decltype(norm())>) {
    norm();
    operation();
    residual();
  } else {
    return norm() && operation() && residual();
  }
}

struct Mixer {
  bool recurrent;
  template<class Attention, class Recurrence>
  decltype(auto) Select(Attention attention, Recurrence recurrence) const {
    return recurrent ? recurrence() : attention();
  }
};
template<Block operation, Residual residual>
struct NormalizedBlock {
  bool message;
};
using DenseResidual = NormalizedBlock<Block::Dense, Residual::Add>;
using HyperExperts = NormalizedBlock<Block::Experts, Residual::HyperConnection>;
using AttentionMixExperts =
    NormalizedBlock<Block::Experts, Residual::AttentionMix>;

template<Residual residual, Block feed_forward>
struct Layer {
  unsigned ordinal;
  binding::LayerVisit position;
  Mixer mixer;
  bool global_attention;
  bool starts_residual_group;
  bool starts_repeat_span;
  bool next_message;
  using Feed = NormalizedBlock<feed_forward, residual>;

  template<class Mix, class Ffn>
  auto Lower(Mix mix, Ffn ffn) const {
    const Feed feed{position.repeated()};
    if constexpr (std::is_void_v<decltype(mix(mixer))>) {
      mix(mixer);
      ffn(feed);
    } else {
      return mix(mixer) && ffn(feed);
    }
  }
};

template<Residual residual, Block feed_forward>
struct Definition : HybridLayers {
  Repetitions repeat{};
  std::span<const std::uint8_t> global_attention{};
  unsigned residual_group{};

  constexpr unsigned Visits() const {
    return layers + (repeat.passes - 1) * repeat.width();
  }
  constexpr unsigned PhysicalSlot(unsigned slot) const {
    return slot < layers ? slot
                         : repeat.first + (slot - layers) % repeat.width();
  }
  constexpr auto Slots() const {
    return std::views::iota(0U, Visits()) |
           std::views::transform([layout = *this](unsigned slot) {
             return binding::LayerVisit{layout.PhysicalSlot(slot), slot};
           });
  }
  constexpr binding::LayerVisit Visit(unsigned ordinal) const {
    const unsigned extra = Visits() - layers;
    if (ordinal < repeat.end || !extra)
      return {ordinal, ordinal};
    if (ordinal < repeat.end + extra) {
      const auto slot = layers + (ordinal - repeat.end);
      return {PhysicalSlot(slot), slot};
    }
    const auto layer = ordinal - extra;
    return {layer, layer};
  }

  constexpr auto At(unsigned ordinal) const {
    const auto position = Visit(ordinal);
    return Layer<residual, feed_forward>{
        ordinal,
        position,
        {Recurrent(position.layer)},
        global_attention.empty() || global_attention[position.layer],
        residual_group && position.layer % residual_group == 0,
        repeat.width() && position.layer == repeat.first,
        position.repeated() && position.layer + 1 < repeat.end};
  }
  constexpr auto Layers(unsigned first, unsigned end) const {
    return std::views::iota(std::min(first, end), end) |
           std::views::transform(
               [layout = *this](unsigned i) { return layout.At(i); });
  }
  constexpr auto Layers() const { return Layers(0, Visits()); }
};
}  // namespace gufo::families::decoder
