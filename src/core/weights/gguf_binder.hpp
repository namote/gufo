#pragma once

#include <algorithm>
#include <span>
#include <string>

#include "src/core/weights/encoding.hpp"

namespace gufo::core::weights {

inline std::string ShapeText(std::span<const std::uint64_t> dims) {
  std::string text = "[";
  for (const auto dimension : dims) {
    if (text.size() > 1)
      text += ", ";
    text += std::to_string(dimension);
  }
  return text + "]";
}

inline bool MatchesGgufShape(std::span<const std::uint64_t> actual,
                             std::span<const std::uint64_t> expected,
                             bool implicit_ones = false) {
  return actual.size() <= expected.size() &&
         std::equal(actual.begin(), actual.end(), expected.begin()) &&
         (actual.size() == expected.size() ||
          (implicit_ones &&
           std::ranges::all_of(expected.subspan(actual.size()),
                               [](auto n) { return n == 1; })));
}

class GgufBinder {
public:
  GgufBinder(const GgufReader& reader, std::string* error)
      : reader_(reader), error_(error) {}
  const GgufReader& reader() const { return reader_; }
  bool ok() const { return ok_; }
  bool Fail(std::string message) {
    if (ok_ && error_)
      *error_ = std::move(message);
    ok_ = false;
    return false;
  }

  template<class Accepts>
  const GgufTensorInfo* Find(std::string_view name,
                             std::span<const std::uint64_t> dims,
                             Accepts accepts, bool required = true,
                             bool implicit_ones = false) {
    const auto* tensor = Lookup(name, required, accepts);
    if (tensor && !MatchesGgufShape(tensor->dimensions, dims, implicit_ones)) {
      Fail("tensor " + std::string(name) + " has shape " +
           ShapeText(tensor->dimensions) + ", expected " + ShapeText(dims));
      return nullptr;
    }
    return tensor;
  }

  // Some exported vectors permit an arbitrary rank. Their consumer reads a
  // flat array, but still requires the exact number of elements.
  template<class Accepts>
  const GgufTensorInfo* FindElements(std::string_view name, std::uint64_t count,
                                     Accepts accepts, bool required = true) {
    const auto* tensor = Lookup(name, required, accepts);
    if (tensor && tensor->ElementCount() != count) {
      Fail("tensor " + std::string(name) + " has the wrong element count");
      return nullptr;
    }
    return tensor;
  }

private:
  template<class Accepts>
  const GgufTensorInfo* Lookup(std::string_view name, bool required,
                               Accepts accepts) {
    const auto* tensor = reader_.FindTensor(name);
    if (!tensor) {
      if (required)
        Fail("missing tensor " + std::string(name));
    } else if (!accepts(tensor->type)) {
      Fail("unsupported format: " + std::string(name) + " is " +
           std::string(WeightTypeName(tensor->type)) +
           ", not an allowed weight type");
      return nullptr;
    }
    return tensor;
  }

  const GgufReader& reader_;
  std::string* error_;
  bool ok_{true};
};
}  // namespace gufo::core::weights
