#pragma once

#include <cstring>
#include <limits>
#include <stdexcept>

#include "src/cache/slot_adapter.hpp"

namespace gufo::cache {

class CodecRestoreSlot : public RestoreSlot {
public:
  using RestoreSlot::RestoreSlot;

  std::size_t staged_bytes() const {
    std::lock_guard lock(restore_mutex);
    auto bytes = expected.capacity() * sizeof(ComponentPosition);
    for (const auto& component : staging)
      bytes += component.capacity();
    for (const auto& piece : coverage)
      bytes += piece.capacity() * sizeof(piece.front());
    return bytes;
  }

  void ClearStaging() noexcept {
    std::lock_guard lock(restore_mutex);
    decltype(expected)().swap(expected);
    decltype(coverage)().swap(coverage);
    decltype(staging)().swap(staging);
  }

  void BeforeAppend(Rows first) {
    auto settled = synced_rows.load();
    while (settled > first &&
           !synced_rows.compare_exchange_weak(settled, first)) {
    }
  }

  std::atomic<Rows> synced_rows{};
  std::vector<std::vector<std::byte>> staging;
};

// Model bindings describe each stream's clock and transfer operations. This
// adapter owns byte ranges, restore coverage, and staging of private pieces.
template<class ModelSlot>
class CodecAdapter : public SlotAdapterBase {
public:
  using SlotAdapterBase::SlotAdapterBase;
  struct Codec {
    std::function<Rows(Rows)> clock;
    std::function<void(const ModelSlot&, std::size_t, std::span<std::byte>)>
        capture;
    std::function<void(ModelSlot&, std::size_t, std::span<const std::byte>)>
        load;
    std::function<void(ModelSlot&, Rows, std::span<const std::byte>)> install;
    std::function<void(const ModelSlot&, Rows, Rows, std::span<std::byte>)>
        read;
    std::function<void(ModelSlot&, Rows, Rows, std::span<const std::byte>)>
        write;
    std::function<std::span<const std::byte>(const ModelSlot&, Rows, Rows)>
        borrow;
    std::function<RetainedRows(ModelSlot&, Rows, Rows)> retain;
    std::function<Rows(Rows)> written;
  };

  std::vector<ComponentPosition> Positions(const Slot& slot) const final {
    return PositionsAt(Readable(slot).CapturePosition());
  }

  Completion CapturePrivate(const Slot& slot, ComponentId id,
                            std::span<std::byte> bytes, Stream&) final {
    auto& model = Readable(slot);
    const auto& descriptor = Descriptor(id);
    if (bytes.size() != PrivateStateBytes(descriptor, model.CapturePosition()))
      throw std::invalid_argument(
          "private capture size does not match its slot");
    Capture(model, id, 0, bytes);
    return Completion(TransferResult::kSucceeded);
  }

  Completion CapturePrivatePiece(const Slot& slot, ComponentId id,
                                 std::size_t offset, std::span<std::byte> bytes,
                                 Stream&) final {
    Capture(Readable(slot), id, offset, bytes);
    return Completion(TransferResult::kSucceeded);
  }

  Completion CopyRowsOut(const Slot& slot, ComponentId id, Rows first, Rows end,
                         std::span<std::byte> bytes, Stream&) final {
    auto& model = Readable(slot);
    const auto& codec = Binding(id);
    CheckRows(Descriptor(id), Position(codec, model.CapturePosition()), first,
              end, bytes.size());
    if (first != end) {
      Fence();
      codec.read(model, first, end, bytes);
    }
    return Completion(TransferResult::kSucceeded);
  }

  std::span<const std::byte> BorrowRowsView(const Slot& slot, ComponentId id,
                                            Rows first, Rows end) const final {
    auto& model = Readable(slot);
    const auto& codec = Binding(id);
    if (!codec.borrow)
      return {};
    CheckExtent(Position(codec, model.CapturePosition()), first, end);
    if (first == end)
      throw std::invalid_argument("empty borrowed row range");
    return codec.borrow(model, first, end);
  }

  bool RetainsRows(ComponentId id) const final {
    return bool(Binding(id).retain);
  }

  RetainedRows RetainRows(const Slot& slot, ComponentId id, Rows first,
                          Rows end) const final {
    auto& model = Checked(slot);
    if (!model.IsValid() || first >= end)
      return {};
    const auto& codec = Binding(id);
    if (!codec.retain)
      return {};
    const auto frontier = model.CapturePosition();
    CheckExtent(Position(codec, frontier), first, end);
    if ((codec.written ? codec.written(end) : end) > model.synced_rows) {
      Fence();
      model.synced_rows = frontier;
    }
    return codec.retain(model, first, end);
  }

  Completion CopyRowsIn(Slot& slot, ComponentId id, Rows first, Rows end,
                        std::span<const std::byte> bytes, Stream&) final {
    return Load(
        slot, id, [&](ModelSlot& model, const auto& descriptor, Rows valid) {
          CheckRows(descriptor, valid, first, end, bytes.size());
          if (first == end)
            return;
          Binding(id).write(model, first, end, bytes);
          std::lock_guard lock(model.restore_mutex);
          if (!model.failed)
            model.coverage[id.value - 1].emplace_back(
                first * descriptor.row_bytes, end * descriptor.row_bytes);
        });
  }

  Completion LoadPrivate(Slot& slot, ComponentId id,
                         std::span<const std::byte> bytes, Stream&) final {
    return Private(slot, id, 0, bytes, true);
  }

  Completion LoadPrivatePiece(Slot& slot, ComponentId id, std::size_t offset,
                              std::span<const std::byte> bytes, Stream&) final {
    return Private(slot, id, offset, bytes, false);
  }

protected:
  void Bind(ComponentDescriptor descriptor, Codec codec) {
    if (descriptor.id.value != descriptors_.size() + 1)
      throw std::invalid_argument(
          "cache codecs require consecutive component IDs");
    descriptors_.push_back(descriptor);
    codecs_.push_back(std::move(codec));
  }

  std::vector<ComponentPosition> PositionsAt(Rows frontier) const {
    std::vector<ComponentPosition> result;
    result.reserve(codecs_.size());
    for (std::size_t i = 0; i < codecs_.size(); ++i)
      result.push_back({descriptors_[i].id, Position(codecs_[i], frontier)});
    return result;
  }

  void InstallPrivate(ModelSlot& model, Rows frontier) const {
    for (std::size_t i = 0; i < codecs_.size(); ++i)
      if (codecs_[i].install)
        codecs_[i].install(model, frontier, model.staging[i]);
  }

  virtual ModelSlot& StateOf(Slot&) const override = 0;
  virtual void Fence() const = 0;

private:
  ModelSlot& Checked(const Slot& slot) const {
    return StateOf(const_cast<Slot&>(slot));
  }

  const ModelSlot& Readable(const Slot& slot) const {
    const auto& model = Checked(slot);
    if (!model.IsValid())
      throw std::logic_error("cannot read an invalid cache slot");
    return model;
  }

  const ComponentDescriptor& Descriptor(ComponentId id) const {
    if (!id.value || id.value > descriptors_.size())
      throw std::invalid_argument("invalid cache component");
    return descriptors_[id.value - 1];
  }

  const Codec& Binding(ComponentId id) const {
    (void)Descriptor(id);
    return codecs_[id.value - 1];
  }

  static Rows Position(const Codec& codec, Rows frontier) {
    return codec.clock ? codec.clock(frontier) : frontier;
  }

  static void CheckExtent(Rows valid, Rows first, Rows end) {
    if (first > end || end > valid)
      throw std::invalid_argument("row range exceeds cache frontier");
  }

  static void CheckRows(const ComponentDescriptor& descriptor, Rows valid,
                        Rows first, Rows end, std::size_t bytes) {
    CheckExtent(valid, first, end);
    if (descriptor.kind != ComponentKind::kAppendRows ||
        !descriptor.row_bytes ||
        end > std::numeric_limits<std::size_t>::max() / descriptor.row_bytes ||
        bytes != (end - first) * descriptor.row_bytes)
      throw std::invalid_argument("invalid cache row buffer");
  }

  void Capture(const ModelSlot& model, ComponentId id, std::size_t offset,
               std::span<std::byte> bytes) const {
    const auto& descriptor = Descriptor(id);
    const auto total = PrivateStateBytes(descriptor, model.CapturePosition());
    const auto& codec = Binding(id);
    if (!codec.capture || offset > total || bytes.size() > total - offset)
      throw std::invalid_argument("invalid cache private piece");
    if (!bytes.empty()) {
      Fence();
      codec.capture(model, offset, bytes);
    }
  }

  Completion Load(Slot& slot, ComponentId id, auto&& transfer) {
    auto& model = StateOf(slot);
    if (!model.restoring || model.failed)
      throw std::logic_error("load requires an active cache restore");
    try {
      Rows valid;
      {
        std::lock_guard lock(model.restore_mutex);
        if (model.failed)
          throw std::logic_error("cache restore failed");
        valid = model.expected.at(id.value - 1).valid_rows;
      }
      transfer(model, Descriptor(id), valid);
      return Completion(TransferResult::kSucceeded);
    } catch (...) {
      model.failed = true;
      model.ClearStaging();
      throw;
    }
  }

  Completion Private(Slot& slot, ComponentId id, std::size_t offset,
                     std::span<const std::byte> bytes, bool whole) {
    return Load(
        slot, id, [&](ModelSlot& model, const auto& descriptor, Rows valid) {
          const auto total = PrivateStateBytes(descriptor, valid);
          if (descriptor.kind != ComponentKind::kPrivateState ||
              offset > total || bytes.size() > total - offset ||
              (whole && bytes.size() != total))
            throw std::invalid_argument("invalid private restore buffer");
          if (bytes.empty())
            return;
          const auto& codec = Binding(id);
          if (codec.load)
            codec.load(model, offset, bytes);
          std::lock_guard lock(model.restore_mutex);
          if (model.failed)
            throw std::logic_error("cache restore failed");
          if (!codec.load) {
            auto& staging = model.staging[id.value - 1];
            staging.resize(total);
            std::memcpy(staging.data() + offset, bytes.data(), bytes.size());
          }
          model.coverage[id.value - 1].emplace_back(offset,
                                                    offset + bytes.size());
        });
  }

  std::vector<Codec> codecs_;
};

}  // namespace gufo::cache
