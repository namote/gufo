#include "src/core/adapt/lora_registry.hpp"

#include <algorithm>
#include <stdexcept>

namespace gufo::adapt {

LoraRegistry::LoraRegistry(std::span<const LoraSpec> specs,
                           std::shared_ptr<const AdaptationSchema> schema)
    : schema_(std::move(schema)) {
  if (!specs.empty() && !schema_)
    throw std::invalid_argument("this model does not support LoRA adapters");
  for (const auto& spec : specs) {
    if (Find(spec.name) != adapters_.size())
      throw std::invalid_argument("--lora name '" + spec.name +
                                  "' is given twice");
    std::string error;
    auto adapter = LoadLora(spec.path, *schema_, &error);
    if (!adapter)
      throw std::invalid_argument("--lora " + spec.name + ": " + error);
    LoadedLora loaded;
    loaded.name = spec.name;
    loaded.default_scale = spec.scale;
    loaded.adapter = std::make_shared<const LoraAdapter>(std::move(*adapter));
    auto targets = ResolveLora(*loaded.adapter, *schema_, &error);
    if (!targets)
      throw std::invalid_argument("--lora " + spec.name + ": " + error);
    loaded.targets = std::move(*targets);
    adapters_.push_back(std::move(loaded));
  }
}

std::size_t LoraRegistry::Find(std::string_view name) const noexcept {
  for (std::size_t i = 0; i < adapters_.size(); ++i)
    if (adapters_[i].name == name)
      return i;
  return adapters_.size();
}

SessionLoras LoraRegistry::Select(std::span<const LoraChoice> choices) const {
  if (choices.size() > kMaxSessionLoras)
    throw std::invalid_argument("a request stacks at most " +
                                std::to_string(kMaxSessionLoras) +
                                " LoRA adapters");
  SessionLoras out;
  std::vector<LoraIdentity> ids;
  for (const auto& choice : choices) {
    const auto index = Find(choice.name);
    if (index == adapters_.size()) {
      std::string loaded;
      for (const auto& a : adapters_)
        loaded += (loaded.empty() ? "'" : ", '") + a.name + "'";
      throw std::invalid_argument(
          "unknown lora adapter '" + choice.name + "'" +
          (loaded.empty() ? std::string("; none is loaded (--lora)")
                          : "; loaded: " + loaded));
    }
    for (const auto& e : out.entries)
      if (e.adapter == index)
        throw std::invalid_argument("lora adapter '" + choice.name +
                                    "' is named twice");
    const float scale = choice.scale.value_or(adapters_[index].default_scale);
    out.entries.push_back({index, scale});
    ids.push_back({adapters_[index].adapter->identity, scale});
  }
  out.identity = SessionAdaptationIdentity({}, ids);
  return out;
}

std::vector<const SchemaMatrix*> LoraRegistry::AdaptedMatrices() const {
  std::vector<const SchemaMatrix*> out;
  if (!schema_)
    return out;
  for (const auto& m : schema_->matrices())
    for (const auto& a : adapters_)
      if (std::ranges::any_of(a.targets, [&](const ResolvedTarget& t) {
            return t.matrix == &m;
          })) {
        out.push_back(&m);
        break;
      }
  return out;
}

}  // namespace gufo::adapt
