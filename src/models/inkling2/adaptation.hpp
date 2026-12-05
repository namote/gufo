#pragma once

// The Inkling 2 Mini AdaptationSchema: every matrix a LoRA can name, in the
// GGUF tensor names tools/inkling2/convert.py writes and the Hugging Face
// PEFT module paths it reads them from, with the matrices the engine hooks
// (engine.cpp, the Lora* members of Engine::Impl) marked adaptable.

#include <memory>

#include "src/core/adapt/schema.hpp"
#include "src/models/inkling2/config.hpp"

namespace gufo::models::inkling2 {

/// The architecture a llama.cpp LoRA's general.architecture names.
inline constexpr const char* kLoraArchitecture = "inkling2_loop";

/// Roles the engine adds a LoRA delta after, on every route: the LM head
/// (also the DSpark proposal head, which reads its rows), attention q, k,
/// v, the output gate and the output projection, and the routed experts'
/// fused gate|up and down matrices. The relative, sink and dynamic
/// convolution-tap projections, the router and the embedding have no hook
/// and are refused at load.
[[nodiscard]] bool LoraHooked(adapt::MatrixRole role) noexcept;

/// The schema of a configuration: matrices of the 24 physical layers (a
/// core layer's matrices serve all of its visits).
[[nodiscard]] std::shared_ptr<const adapt::AdaptationSchema>
AdaptationSchemaFor(const Inkling2Config& config);

}  // namespace gufo::models::inkling2
