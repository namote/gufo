#ifndef GUFO_CORE_ADAPT_LORA_REGISTRY_HPP_
#define GUFO_CORE_ADAPT_LORA_REGISTRY_HPP_

// The LoRA adapters a server loaded (`--lora name=path[:scale]`, repeatable),
// resolved onto one model's AdaptationSchema, and the per-request selection
// of them (SessionLoras). Model-agnostic: device residency belongs to each
// model's runtime, which uploads every loaded adapter once.

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/adapt/lora_adapter.hpp"
#include "src/core/adapt/schema.hpp"
#include "src/core/adapt/session_adaptation.hpp"

namespace gufo::adapt {

struct LoadedLora {
  std::string name;
  float default_scale = 1.0f;
  std::shared_ptr<const LoraAdapter> adapter;
  std::vector<ResolvedTarget> targets;  ///< point into *adapter and the schema
};

/// A session's stacked adapters, resolved: registry indices and effective
/// scales, in request order, plus the identity that salts its cache keys
/// (SessionAdaptationIdentity with no directions).
struct SessionLoras {
  struct Entry {
    std::size_t adapter = 0;  ///< index into LoraRegistry::adapters()
    float scale = 1.0f;
  };
  std::vector<Entry> entries;
  std::string identity;
  [[nodiscard]] bool empty() const noexcept { return entries.empty(); }
};

class LoraRegistry {
public:
  LoraRegistry() = default;
  /// Loads and resolves every spec onto `schema` (which must outlive the
  /// registry). Throws std::invalid_argument naming the adapter on any
  /// failure or a repeated name.
  LoraRegistry(std::span<const LoraSpec> specs,
               std::shared_ptr<const AdaptationSchema> schema);

  [[nodiscard]] std::span<const LoadedLora> adapters() const noexcept {
    return adapters_;
  }
  [[nodiscard]] bool empty() const noexcept { return adapters_.empty(); }
  [[nodiscard]] const AdaptationSchema* schema() const noexcept {
    return schema_.get();
  }
  /// Index of `name`, or adapters().size().
  [[nodiscard]] std::size_t Find(std::string_view name) const noexcept;

  /// Resolves a request's choices (each name loaded; the request's scale or
  /// the adapter's default). An empty choice list resolves to an empty
  /// selection. Throws std::invalid_argument for an unknown name.
  [[nodiscard]] SessionLoras Select(std::span<const LoraChoice> choices) const;

  /// The matrices any loaded adapter adapts (deduplicated, schema order).
  [[nodiscard]] std::vector<const SchemaMatrix*> AdaptedMatrices() const;

private:
  std::shared_ptr<const AdaptationSchema> schema_;
  std::vector<LoadedLora> adapters_;
};

}  // namespace gufo::adapt

#endif  // GUFO_CORE_ADAPT_LORA_REGISTRY_HPP_
