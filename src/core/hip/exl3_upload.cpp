#include "src/core/hip/exl3_upload.hpp"

#include <stdexcept>

#include "src/core/hip/pinned_upload.hpp"
#include "src/core/quant/exl3/coverage.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/text/capacities.hpp"

namespace gufo::hip {
std::size_t Exl3AlignedBytes(std::size_t bytes) {
  if (bytes > SIZE_MAX - 255)
    throw std::overflow_error("EXL3 slab size");
  return (bytes + 255) & ~std::size_t{255};
}
std::size_t Exl3LinearBytes(const quant::exl3::DeviceLinear& view) {
  const auto scales = Exl3AlignedBytes(std::size_t{view.k} * 2) +
                      Exl3AlignedBytes(std::size_t{view.n} * 2);
  const auto trellis = Exl3AlignedBytes(view.TrellisBytes());
  if (trellis > SIZE_MAX - scales)
    throw std::overflow_error("EXL3 slab size");
  return trellis + scales;
}

bool PutExl3Linear(const core::weights::Exl3HostLinear& h, WeightUpload* file,
                   std::uint32_t shard_base, std::byte* slab,
                   quant::exl3::DeviceLinear& l, std::string* error,
                   PinnedUpload* pinned) {
  l = h.view;
  l.BindFormat();
  const auto put = [&](const std::uint16_t* base, std::uint64_t offset,
                       std::size_t from, std::size_t to, std::size_t bytes) {
    const auto* memory =
        file ? nullptr : reinterpret_cast<const std::byte*>(base) + from;
    if (pinned && !file) {
      try {
        pinned->Copy(slab + to, memory, bytes);
        return true;
      } catch (const std::exception& failure) {
        if (error)
          *error = failure.what();
        return false;
      }
    }
    return WeightUpload::Put(
        {memory, file, shard_base + h.shard, offset + from}, bytes, slab + to,
        error);
  };
  l.trellis = reinterpret_cast<const std::uint16_t*>(slab);
  if (h.input_blocks.empty() && h.output_blocks.empty()) {
    if (!put(h.view.trellis, h.trellis_offset, 0, 0, l.TrellisBytes()))
      return false;
  } else {
    const auto tile_bytes = static_cast<std::size_t>(l.rate.TileWords()) * 2;
    const auto tiles_n = l.n / 16;
    const auto run = h.output_blocks.empty() ? tiles_n : 8U;
    for (std::uint32_t tk = 0; tk < l.k / 16; ++tk) {
      const auto dk =
          h.input_blocks.empty() ? tk : h.input_blocks[tk / 8] * 8 + tk % 8;
      for (std::uint32_t tn = 0; tn < tiles_n; tn += run) {
        const auto dn =
            h.output_blocks.empty() ? tn : h.output_blocks[tn / 8] * 8;
        if (!put(h.view.trellis, h.trellis_offset,
                 (std::size_t{tk} * tiles_n + tn) * tile_bytes,
                 (std::size_t{dk} * tiles_n + dn) * tile_bytes,
                 run * tile_bytes))
          return false;
      }
    }
  }
  slab += Exl3AlignedBytes(l.TrellisBytes());
  const auto scales =
      [&](const std::uint16_t* src, std::uint64_t pos, std::uint32_t width,
          std::span<const std::uint32_t> blocks, const std::uint16_t*& dst) {
        dst = reinterpret_cast<const std::uint16_t*>(slab);
        const auto bytes = std::size_t{width} * 2;
        if (blocks.empty()) {
          if (!put(src, pos, 0, 0, bytes))
            return false;
        } else {
          for (std::size_t i = 0; i < blocks.size(); ++i)
            if (!put(src, pos, i * 256, std::size_t{blocks[i]} * 256, 256))
              return false;
        }
        slab += Exl3AlignedBytes(bytes);
        return true;
      };
  return scales(h.view.suh, h.suh_offset, l.k, h.input_blocks, l.suh) &&
         scales(h.view.svh, h.svh_offset, l.n, h.output_blocks, l.svh);
}
std::shared_ptr<quant::exl3::OwnedWeightStorage> UploadPackedProjections(
    std::span<core::weights::TensorRef* const> refs, std::string_view model,
    std::string* error_msg) {
  auto storage = std::make_shared<quant::exl3::OwnedWeightStorage>();
  core::WeightBudget budget;
  for (const auto* ref : refs) {
    const auto& h = *ref->exl3;
    if (!quant::exl3::FastKernelsSupport(h.codebook, h.rate, h.k, h.n)) {
      if (error_msg)
        *error_msg = "unsupported EXL3 projection dimensions or trellis format";
      return nullptr;
    }
    budget.Add(Exl3LinearBytes(h));
  }
  auto buffer = std::make_shared<core::hip::DeviceBuffer<>>();
  if (!buffer->Allocate(budget.bytes, error_msg, "EXL3 projections"))
    return nullptr;
  auto* base = buffer->get();
  storage->device_bytes = buffer->bytes();
  storage->device_buffer = std::shared_ptr<void>(std::move(buffer), base);
  storage->device.reserve(refs.size());  // views must not move
  std::size_t offset = 0;
  try {
    for (auto* ref : refs) {
      quant::exl3::DeviceLinear view;
      core::weights::Exl3HostLinear host;
      host.view = *ref->exl3;
      if (!PutExl3Linear(host, nullptr, 0, base + offset, view, error_msg))
        return nullptr;
      offset += Exl3LinearBytes(view);
      storage->device.push_back(view);
    }
  } catch (const std::exception& e) {
    if (error_msg != nullptr)
      *error_msg = e.what();
    return nullptr;
  }
  std::vector<const quant::exl3::DeviceLinear*> views;
  views.reserve(storage->device.size());
  for (const auto& view : storage->device)
    views.push_back(&view);
  quant::exl3::LogReferencePath(model, views);
  for (std::size_t i = 0; i < refs.size(); ++i) {
    const auto& view = storage->device[i];
    refs[i]->exl3 = &view;
    refs[i]->data = view.trellis;
    refs[i]->available_bytes = view.TrellisBytes();
  }
  return storage;
}

}  // namespace gufo::hip
