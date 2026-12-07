#pragma once

#include <algorithm>
#include <span>
#include <stdexcept>
#include <string_view>

#include "src/core/gguf_reader.hpp"

namespace gufo::core::weights {

// Views over the shared table and one package's declarations. The caller
// resolves at load and keeps the resulting kernel in its execution plan.
template<class Shape, class Kernel>
class KernelRegistry {
public:
  struct Key {
    std::string_view operation;
    GgmlType format;
    std::string_view shape_rule;
    constexpr bool operator==(const Key&) const = default;
  };

  struct Entry {
    Key key;
    bool (*accepts)(Shape);
    Kernel kernel;
  };

  class Override {
    friend class KernelRegistry;
    constexpr Override(Key key, Kernel kernel, std::string_view reason)
        : key_(key), kernel_(kernel), reason_(reason) {}
    Key key_;
    Kernel kernel_;
    std::string_view reason_;
  };

  static constexpr Override OverrideKernel(Key key, Kernel kernel,
                                           std::string_view reason) {
    return Override(key, kernel, reason);
  }

  constexpr explicit KernelRegistry(std::span<const Entry> shared,
                                    std::span<const Entry> extensions = {},
                                    std::span<const Override> overrides = {})
      : shared_(shared), extensions_(extensions), overrides_(overrides) {
    Validate(shared_);
    Validate(extensions_);
    for (const auto& extension : extensions_)
      if (HasKey(shared_, extension.key))
        throw std::invalid_argument("kernel extension needs an override");
    for (const auto& override : overrides_) {
      if (!override.kernel_ ||
          override.reason_.find_first_not_of(" \t") == std::string_view::npos ||
          override.reason_.find_first_of("\r\n") != std::string_view::npos ||
          !HasKey(shared_, override.key_))
        throw std::invalid_argument("invalid kernel override");
      for (const auto& earlier :
           overrides_.first(&override - overrides_.data()))
        if (earlier.key_ == override.key_)
          throw std::invalid_argument("duplicate kernel override");
    }
  }

  constexpr KernelRegistry ForPackage(
      std::span<const Entry> extensions,
      std::span<const Override> overrides) const {
    return KernelRegistry(shared_, extensions, overrides);
  }

  constexpr Kernel Resolve(std::string_view op, GgmlType format,
                           Shape shape) const {
    const auto matches = [&](const Entry& entry) {
      return entry.key.operation == op && entry.key.format == format &&
             entry.accepts(shape);
    };
    if (const auto shared = std::ranges::find_if(shared_, matches);
        shared != shared_.end()) {
      for (const auto& override : overrides_)
        if (override.key_ == shared->key)
          return override.kernel_;
      return shared->kernel;
    }
    const auto extension = std::ranges::find_if(extensions_, matches);
    return extension != extensions_.end() ? extension->kernel : nullptr;
  }

private:
  static constexpr bool HasKey(std::span<const Entry> table, const Key& key) {
    return std::ranges::any_of(
        table, [&](const Entry& entry) { return entry.key == key; });
  }

  static constexpr void Validate(std::span<const Entry> table) {
    for (const auto& entry : table)
      if (entry.key.operation.empty() || entry.key.shape_rule.empty() ||
          !entry.accepts || !entry.kernel ||
          HasKey(table.first(&entry - table.data()), entry.key))
        throw std::invalid_argument("invalid or duplicate kernel registration");
  }

  std::span<const Entry> shared_, extensions_;
  std::span<const Override> overrides_;
};

}  // namespace gufo::core::weights
