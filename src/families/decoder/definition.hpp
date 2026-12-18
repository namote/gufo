#pragma once

#include <algorithm>
#include <cstdint>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace gufo::families::decoder {

// How each sublayer's output returns to the residual: one added stream,
// hyper-connection lanes, or wide gated streams (sigmoid-weighted read,
// decaying write).
enum class Residual { Add, HyperConnection, Wide };
// The feed-forward block that follows a layer's mixer; a layer may have none.
enum class FeedForward : std::uint8_t { None, Dense, Experts };

struct Mixer {
  bool recurrent;
  template<class Attention, class Recurrence>
  decltype(auto) Select(Attention attention, Recurrence recurrence) const {
    return recurrent ? recurrence() : attention();
  }
};

struct LayerKind {
  Mixer mixer;
  FeedForward feed;
  constexpr bool operator==(const LayerKind& o) const {
    return mixer.recurrent == o.mixer.recurrent && feed == o.feed;
  }
};

// The trunk's layer topology, one kind per layer in visit order. Attention
// and recurrence have independent dense state planes. Draft layers following
// the trunk always use attention and own separate storage.
struct LayerKinds {
  std::vector<LayerKind> kinds;

  constexpr unsigned Count() const {
    return static_cast<unsigned>(kinds.size());
  }
  constexpr unsigned AttentionBefore(unsigned layer) const {
    const auto end = std::min<std::size_t>(layer, kinds.size());
    return static_cast<unsigned>(
        std::count_if(kinds.begin(), kinds.begin() + end,
                      [](LayerKind k) { return !k.mixer.recurrent; }));
  }
  constexpr unsigned RecurrentBefore(unsigned layer) const {
    return std::min<unsigned>(layer, Count()) - AttentionBefore(layer);
  }
  constexpr bool FullAttention(unsigned layer) const {
    return layer < kinds.size() && !kinds[layer].mixer.recurrent;
  }
  constexpr bool Recurrent(unsigned layer) const {
    return layer < kinds.size() && kinds[layer].mixer.recurrent;
  }
  constexpr auto StateLayers(bool recurrent) const {
    std::vector<unsigned> out;
    for (unsigned i = 0; i < Count(); ++i)
      if (kinds[i].mixer.recurrent == recurrent)
        out.push_back(i);
    return out;
  }
};

// The interval rule: layer i is full attention iff i % interval == interval - 1
// (no attention when interval is 0), every layer with the same feed-forward
// block.
constexpr LayerKinds IntervalLayers(unsigned layers, unsigned interval,
                                    FeedForward feed) {
  LayerKinds out;
  out.kinds.reserve(layers);
  for (unsigned i = 0; i < layers; ++i)
    out.kinds.push_back({{!(interval && i % interval == interval - 1)}, feed});
  return out;
}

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

// The feed-forward block a layer lowers after its mixer.
struct Feed {
  FeedForward operation;
  Residual residual;
};

struct Layer {
  unsigned ordinal;
  Mixer mixer;
  Feed feed;

  // A layer without a feed-forward block lowers its mixer only.
  template<class Mix, class Ffn>
  auto Lower(Mix mix, Ffn ffn) const {
    const bool has_feed = feed.operation != FeedForward::None;
    if constexpr (std::is_void_v<decltype(mix(mixer))>) {
      mix(mixer);
      if (has_feed)
        ffn(feed);
    } else {
      return mix(mixer) && (!has_feed || ffn(feed));
    }
  }
};

// The decoder derives its layer order from the loaded config: a kind per
// layer and one residual representation shared by every sublayer.
struct Definition : LayerKinds {
  Residual residual;

  constexpr Definition(Residual residual, LayerKinds layers)
      : LayerKinds(std::move(layers)), residual(residual) {}

  constexpr Layer At(unsigned ordinal) const {
    const auto kind = kinds.at(ordinal);
    return {ordinal, kind.mixer, {kind.feed, residual}};
  }
  constexpr auto Layers(unsigned first, unsigned end) const {
    return std::views::iota(std::min(first, end), end) |
           std::views::transform(
               [layout = *this](unsigned i) { return layout.At(i); });
  }
  constexpr auto Layers() const { return Layers(0, Count()); }
};
}  // namespace gufo::families::decoder
