#pragma once

#include <algorithm>
#include <ranges>
#include <type_traits>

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

enum class Residual { Add, HyperConnection };
enum class Block { Dense, Experts };

// A lowering binds the normalized mixer and feed-forward operations for its
// residual representation. The bound kernels may fuse the norm or residual
// update.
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
struct NormalizedBlock {};
using DenseResidual = NormalizedBlock<Block::Dense, Residual::Add>;
using HyperExperts = NormalizedBlock<Block::Experts, Residual::HyperConnection>;
template<Residual residual, Block feed_forward>
struct Layer {
  unsigned ordinal;
  Mixer mixer;
  using Feed = NormalizedBlock<feed_forward, residual>;

  template<class Mix, class Ffn>
  auto Lower(Mix mix, Ffn ffn) const {
    const Feed feed{};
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
  constexpr auto At(unsigned ordinal) const {
    return Layer<residual, feed_forward>{ordinal, {Recurrent(ordinal)}};
  }
  constexpr auto Layers(unsigned first, unsigned end) const {
    return std::views::iota(std::min(first, end), end) |
           std::views::transform(
               [layout = *this](unsigned i) { return layout.At(i); });
  }
  constexpr auto Layers() const { return Layers(0, layers); }
};
}  // namespace gufo::families::decoder
