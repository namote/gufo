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

}  // namespace gufo::families::decoder::binding
