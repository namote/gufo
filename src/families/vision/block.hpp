#pragma once

namespace gufo::families::vision {

enum class Sublayer { Attention, Mlp };

// Attention reads every chunk's Q/K/V. The output projection and MLP can
// share one chunk's workspace after attention has consumed those inputs.
void RunPreNormBlock(auto chunks, auto normalize, auto qkv, auto attention,
                     auto project, auto mlp) {
  chunks([&](auto first, auto rows) {
    normalize(Sublayer::Attention, first, rows);
    qkv(first, rows);
  });
  attention();
  chunks([&](auto first, auto rows) {
    project(first, rows);
    normalize(Sublayer::Mlp, first, rows);
    mlp(first, rows);
  });
}

}  // namespace gufo::families::vision
