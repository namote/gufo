#pragma once

#include <array>
#include <cstddef>
#include <utility>

namespace gufo::families::decoder::binding {

enum TextMatrix : unsigned {
  Wq,
  Wk,
  Wv,
  Wqkv,
  Wgate,
  Wa,
  Wb,
  Wo,
  Ws,
  Wg,
  Wu,
  Wd,
  Head,
  WdPacked
};
enum Row : unsigned {
  Hidden,
  Norm,
  Qkv,
  Q,
  K,
  V,
  Gate,
  Alpha,
  Beta,
  Context,
  Writer,
  FfnGate,
  Up,
  Activation,
  FfnOut,
  Packed,
  Logits,
  Tokens,
  RowCount
};

struct MatrixRows {
  Row input, output;
};

constexpr MatrixRows RowsFor(TextMatrix role) {
  constexpr MatrixRows rows[]{
      {Norm, Qkv},     {Norm, K},           {Norm, V},
      {Norm, Qkv},     {Norm, Gate},        {Norm, Alpha},
      {Norm, Beta},    {Context, Writer},   {Context, Writer},
      {Norm, FfnGate}, {Norm, Up},          {Activation, FfnOut},
      {Norm, Logits},  {Activation, FfnOut}};
  return rows[role];
}

using RowBuffers = std::array<float*, RowCount>;

template<class Views>
RowBuffers ProjectionRows(const Views& s, float* logits = nullptr) {
  return {s.decode.hidden.data(),
          s.decode.normed.data(),
          s.ssm.qkv.data(),
          s.attention.q.data(),
          s.attention.k.data(),
          s.attention.v.data(),
          s.ssm.gate.data(),
          s.ssm.alpha.data(),
          s.ssm.beta.data(),
          s.ssm.out.data(),
          s.attention.output.data(),
          s.ffn.gate.data(),
          s.ffn.up.data(),
          s.ffn.activation.data(),
          s.ffn.out.data(),
          reinterpret_cast<float*>(s.decode.weight_bf16.data()),
          logits,
          nullptr};
}

inline auto BindRows(const RowBuffers& buffers, TextMatrix role,
                     std::size_t context_offset = 0) {
  const auto [input, output] = RowsFor(role);
  float* x = buffers[input];
  if (context_offset && input == Context)
    x += context_offset;
  return std::pair{x, buffers[output]};
}

// A repeated layer reuses its weights, but each visit owns its KV and
// convolution history. A decode table and a session use the same indices.
struct LayerVisit {
  unsigned layer, slot;
  constexpr bool repeated() const { return layer != slot; }

  template<class Layers, class History>
  auto Bind(const Layers& layers, History* history) const {
    return std::pair<decltype((layers[layer])), History*>{layers[layer],
                                                          history + slot};
  }
};
// Messages are row-major [batch][layer][stream][channel]. Prompt jobs
// operate on a single layer; the stream offset is identical for both passes.
struct MessageRows {
  unsigned first_layer, layers, streams, width;
  constexpr unsigned stride() const { return layers * streams * width; }

  template<class T>
  T* Layer(T* base, unsigned layer) const {
    return base + std::size_t{layer - first_layer} * streams * width;
  }
  template<class T>
  T* Stream(T* layer, unsigned stream) const {
    return layer + std::size_t{stream} * width;
  }
};
}  // namespace gufo::families::decoder::binding
