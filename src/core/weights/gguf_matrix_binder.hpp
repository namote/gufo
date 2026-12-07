#pragma once

#include <deque>
#include <limits>
#include <memory>
#include <unordered_set>

#include "src/core/weights/encoding.hpp"
#include "src/core/weights/gguf_binder.hpp"
#include "src/core/weights/matrix.hpp"

namespace gufo::core::weights {

class GgufMatrixBinder : public GgufBinder {
public:
  enum class Payload { Bind, Describe };
  GgufMatrixBinder(const GgufReader& reader, std::string* error,
                   Payload payload = Payload::Bind)
      : GgufBinder(reader, error), payload_(payload) {}
  /// References to widened weights share ownership with the bound model.
  std::shared_ptr<std::deque<std::vector<float>>> converted{
      std::make_shared<std::deque<std::vector<float>>>()};

  struct Field {
    std::string_view name;
    std::span<const std::uint64_t> axes;
    UploadRole role;
    bool required{true};
  };

  struct FieldView {
    const void* data{};
    GgmlType type{};
    std::size_t bytes{};
  };

  // Exact-rank fields can include extended GGUF encodings. The file's
  // reserved range may be larger than the bytes consumed by the kernel.
  FieldView ReadField(Field field) {
    const auto* tensor = Find(
        field.name, field.axes,
        [&](GgmlType type) { return UploadAccepts(field.role, type); },
        field.required);
    if (!tensor)
      return {};
    claimed_.insert(tensor->name);
    if (payload_ == Payload::Describe)
      return {nullptr, tensor->type, 0};
    const auto elements = tensor->ElementCount();
    const auto extent = tensor->sized
                            ? tensor->size_bytes
                            : ExtendedTensorBytes(tensor->type, elements);
    const auto location = reader().LocateData(tensor->data);
    if (!extent || !location ||
        extent > std::min(tensor->size_bytes, location->available_bytes)) {
      Fail("tensor " + std::string(field.name) + " has invalid payload size");
      return {};
    }
    if (UploadEncodingFor(field.role, tensor->type) == UploadEncoding::kF32) {
      const auto stored_bytes = UploadedRowBytes(tensor->type, elements);
      if (!stored_bytes || stored_bytes > extent ||
          elements > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        Fail("tensor " + std::string(field.name) + " cannot be widened");
        return {};
      }
      return {Widen(tensor->type, tensor->data, elements), GgmlType::kF32,
              static_cast<std::size_t>(elements) * sizeof(float)};
    }
    return {tensor->data, tensor->type, static_cast<std::size_t>(extent)};
  }

  bool CheckAllFields() {
    for (const auto& tensor : reader().GetTensors())
      if (!claimed_.contains(tensor.name))
        return Fail("unexpected tensor " + std::string(tensor.name));
    return ok();
  }

  /// Binds `name` with the exact shape and one of `types` (tensors the
  /// runtime reads on the host, or as F32 vectors).
  Matrix Get(const std::string& name, std::uint64_t cols, std::uint64_t rows,
             std::uint64_t experts, std::initializer_list<GgmlType> types,
             bool required = true) {
    return Get(
        name, cols, rows, experts,
        [&](GgmlType type) {
          return std::find(types.begin(), types.end(), type) != types.end();
        },
        required);
  }

  /// Binds a device weight read in every one of `roles`, with a format the
  /// upload handles for each (UploadAccepts).
  Matrix Get(const std::string& name, std::uint64_t cols, std::uint64_t rows,
             std::uint64_t experts, std::initializer_list<UploadRole> roles,
             bool required = true) {
    return Get(
        name, cols, rows, experts,
        [&](GgmlType type) {
          return std::all_of(roles.begin(), roles.end(), [&](auto role) {
            return UploadAccepts(role, type);
          });
        },
        required);
  }

  template<typename Accepts>
  Matrix Get(const std::string& name, std::uint64_t cols, std::uint64_t rows,
             std::uint64_t experts, const Accepts& accepts,
             bool required = true) {
    Matrix t;
    if (!cols || !rows || !experts) {
      Fail("invalid weight dimensions for " + name);
      return {};
    }
    const std::uint64_t dims[] = {cols, rows, experts};
    const auto* info = Find(
        name, dims,
        [&](GgmlType type) {
          return accepts(type) && core::weights::UploadedRowBytes(type, cols);
        },
        required, true);
    if (!info)
      return t;
    t.type = info->type;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.name = info->name;
    if (payload_ == Payload::Describe)
      return t;
    t.data = info->data;
    // Locate the shard so disk readers can address the payload directly, and
    // so a payload running past its shard is caught here rather than as a
    // fault later.
    const auto location = reader().LocateData(info->data);
    if (!location || !info->sized ||
        t.RowBytes() > std::min(info->size_bytes, location->available_bytes) /
                           rows / experts) {
      Fail("tensor " + name + " is truncated");
      return {};
    }
    t.shard = location->shard;
    t.file_offset = location->file_offset;
    return t;
  }

  /// Row slice [first, first + rows) of `whole`. Every supported format stores
  /// rows independently, so the slice is a byte-offset view of the same
  /// payload; bounds were checked for the whole tensor.
  static Matrix RowSlice(const Matrix& whole, std::uint64_t first,
                         std::uint64_t rows) {
    Matrix t = whole;
    const std::size_t skip = whole.RowBytes() * first;
    if (whole.data)
      t.data = static_cast<const std::uint8_t*>(whole.data) + skip;
    t.file_offset = whole.file_offset + skip;
    t.rows = rows;
    return t;
  }

  // Keep borrowed references stable while subsequent fields are widened.
  const float* Widen(GgmlType type, const void* data, std::size_t elements) {
    auto& values = converted->emplace_back(elements);
    quant::DecodeRowsF32(type, static_cast<const std::uint8_t*>(data),
                         UploadedRowBytes(type, elements), 1, elements,
                         values.data());
    return values.data();
  }

  /// A float vector stored as F32, F16 or BF16; narrower formats are widened
  /// exactly into memory kept alive by `converted`.
  Matrix FloatVector(const std::string& name, std::uint64_t cols,
                     std::uint64_t rows) {
    Matrix t = Get(name, cols, rows, 1,
                   {GgmlType::kF32, GgmlType::kF16, GgmlType::kBF16});
    if (t.empty() || t.type == GgmlType::kF32) {
      return t;
    }
    t.data = Widen(t.type, t.data, cols * rows);
    t.type = GgmlType::kF32;
    t.memory_owned = true;
    t.file_offset = 0;
    return t;
  }

private:
  Payload payload_;
  std::unordered_set<std::string_view> claimed_;
};

}  // namespace gufo::core::weights
