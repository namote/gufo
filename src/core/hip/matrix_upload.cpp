#include "src/core/hip/matrix_upload.hpp"

#include "src/core/hip/exl3_upload.hpp"
#include "src/core/quant/exl3/experts.hpp"
#include "src/core/weights/tensor_ref.hpp"

namespace gufo::hip {
void MatrixUpload::Fail(std::string message) {
  if (ok && error)
    *error = std::move(message);
  ok = false;
}

hipError_t MatrixUpload::Allocate(void** pointer, std::size_t size) {
  if (size > SIZE_MAX - requested.bytes)
    return hipErrorOutOfMemory;
  requested.Add(size);
  if (measure)
    return hipSuccess;
  allocations.push_back(nullptr);
  const auto status = placement ? placement->Allocate(&allocations.back(), size)
                                : AllocateDevice(&allocations.back(), size);
  if (status == hipSuccess) {
    *pointer = allocations.back();
    bytes += size;
  } else {
    allocations.pop_back();
  }
  return status;
}

WeightUpload::Source MatrixUpload::Source(
    const core::weights::Matrix& t) const {
  return {t.data, t.memory_owned ? nullptr : file,
          (t.safetensors ? checkpoint_base : shard_base) + t.shard,
          t.file_offset};
}

void MatrixUpload::Bind(core::weights::TensorRef& t, std::string_view name,
                        std::size_t columns, core::weights::UploadRole role) {
  if (!columns || !t.num_elements || t.num_elements % columns ||
      !t.FitsAvailableStorage()) {
    Fail("invalid storage for " + std::string(name));
    return;
  }
  const core::weights::Matrix m{.data = t.data,
                                .type = t.type,
                                .cols = columns,
                                .rows = t.num_elements / columns,
                                .name = name};
  using core::weights::UploadEncoding;
  auto resident = t.type;
  switch (core::weights::UploadEncodingFor(role, t.type)) {
    case UploadEncoding::kAsStored:
    case UploadEncoding::kNativeQ6K:
      break;
    case UploadEncoding::kF32:
      resident = core::GgmlType::kF32;
      break;
    case UploadEncoding::kBF16:
      resident = core::GgmlType::kBF16;
      break;
    case UploadEncoding::kQ8_0:
      resident = core::GgmlType::kQ8_0;
      break;
    case UploadEncoding::kUnsupported:
      Fail("unsupported weight encoding for " + std::string(name));
      return;
  }
  const auto packed = Place(m, resident);
  if (ok && !measure) {
    t.data = packed.data;
    t.type = packed.type;
    t.available_bytes =
        m.rows * core::weights::UploadedRowBytes(resident, columns);
  }
}

core::weights::DeviceTensor MatrixUpload::PlaceExl3Bank(
    const core::weights::Matrix& t,
    std::deque<std::vector<quant::exl3::DeviceLinear>>& descriptors) {
  if (t.exl3.empty() ||
      t.exl3.size() > SIZE_MAX / sizeof(quant::exl3::DeviceLinear)) {
    Fail("invalid EXL3 descriptor count");
    return {};
  }
  core::WeightBudget budget;
  for (const auto& h : t.exl3)
    budget.Add(hip::Exl3LinearBytes(h.view));
  const auto descriptor_offset = budget.bytes;
  budget.Add(
      hip::Exl3AlignedBytes(t.exl3.size() * sizeof(quant::exl3::DeviceLinear)));
  const auto size = budget.bytes;
  void* slab = nullptr;
  if (Allocate(&slab, size) != hipSuccess) {
    Fail("EXL3 weight slab allocation failed");
    return {};
  }
  core::weights::DeviceTensor d;
  d.cols = static_cast<std::uint32_t>(t.cols);
  d.rows = static_cast<std::uint32_t>(t.rows);
  d.experts = static_cast<std::uint32_t>(t.experts);
  d.output_begin = t.output_begin;
  if (Measuring())
    return d;
  descriptors.emplace_back();
  auto& linears = descriptors.back();
  linears.reserve(t.exl3.size());
  std::size_t offset = 0;
  for (const auto& h : t.exl3) {
    quant::exl3::DeviceLinear l;
    std::string why;
    if (!hip::PutExl3Linear(h, file, checkpoint_base,
                            static_cast<std::byte*>(slab) + offset, l, &why)) {
      Fail("EXL3 slab upload failed: " + why);
      return {};
    }
    offset += hip::Exl3LinearBytes(l);
    linears.push_back(l);
  }
  d.data = const_cast<std::uint16_t*>(linears[0].trellis);
  d.exl3 = linears.data();
  d.exl3_format = quant::exl3::ResolveExpertFormat(linears.front());
  d.device_exl3 = reinterpret_cast<const quant::exl3::DeviceLinear*>(
      static_cast<std::uint8_t*>(slab) + descriptor_offset);
  if (hip::WeightUpload::CopyHost(
          const_cast<quant::exl3::DeviceLinear*>(d.device_exl3), linears.data(),
          linears.size() * sizeof(linears[0]), hipStream_t{}) != hipSuccess)
    Fail("EXL3 descriptor upload failed");
  return d;
}

core::weights::DeviceTensor MatrixUpload::Place(const core::weights::Matrix& t,
                                                core::GgmlType resident) {
  if (!ok || t.empty())
    return {};
  const auto* part = &t;
  return StackRows({&part, 1}, resident);
}

core::weights::DeviceTensor MatrixUpload::StackRows(
    std::span<const core::weights::Matrix* const> parts,
    core::GgmlType resident) {
  if (!ok || parts.empty())
    return {};
  const auto& first = *parts.front();
  const auto stride = core::weights::UploadedRowBytes(resident, first.cols);
  std::uint32_t rows = 0;
  for (const auto* part : parts) {
    if (part->empty() || !part->exl3.empty() || !stride || !part->rows ||
        !part->experts || part->type != first.type ||
        part->cols != first.cols || (parts.size() > 1 && part->experts != 1) ||
        part->cols > UINT32_MAX || part->rows > UINT32_MAX - rows ||
        part->experts > UINT32_MAX) {
      Fail("invalid weight shape or type for " + std::string(part->name));
      return {};
    }
    rows += static_cast<std::uint32_t>(part->rows);
  }
  if (rows > (SIZE_MAX - padding) / first.experts / stride) {
    Fail("weight size overflow for " + std::string(first.name));
    return {};
  }
  const auto size = rows * first.experts * stride;
  void* ptr = nullptr;
  if (Allocate(&ptr, size + padding) != hipSuccess) {
    Fail("weight allocation failed for " + std::string(first.name));
    return {};
  }
  if (!measure) {
    auto* dst = static_cast<std::byte*>(ptr);
    for (const auto* part : parts) {
      const auto n = part->rows * part->experts;
      std::string why;
      if (!WeightUpload::PutRows(Source(*part), part->type, resident, n,
                                 part->cols, dst, &why)) {
        Fail("upload failed for " + std::string(part->name) + ": " + why);
        return {};
      }
      dst += n * stride;
    }
    if (padding && hipMemsetAsync(dst, 0, padding, nullptr) != hipSuccess) {
      Fail("weight tail clear failed for " + std::string(first.name));
      return {};
    }
  }
  return {ptr, resident, static_cast<std::uint32_t>(first.cols), rows,
          static_cast<std::uint32_t>(first.experts)};
}

}  // namespace gufo::hip
