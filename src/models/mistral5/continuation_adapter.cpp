#include "src/models/mistral5/continuation_adapter.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/snapshot_copy.hpp"
#include "src/kernels/rocm/kv/cell.hpp"

namespace gufo::models::mistral5 {
namespace {

using cache::Rows;

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Mistral 5 cache transfer: ") +
                             hipGetErrorString(status));
}

hipStream_t CreateStream() {
  hipStream_t stream{};
  Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  return stream;
}

/// The bytes a private component's capture copies: a host or device span
/// from the component's first byte; the rest of the component is zero.
struct Source {
  const std::byte* data{};
  std::size_t bytes{};
  bool host{};
};

bool IsTail(ContinuationPart part) {
  return part == ContinuationPart::kKvarnKeyTail ||
         part == ContinuationPart::kKvarnValueTail;
}

// A transfer can start or end in a row, including in the sink's padding.
template<class Copy>
void TailPiece(const runtime::Session& session, const ContinuationComponent& c,
               Rows position, std::size_t offset, std::size_t bytes,
               Copy copy) {
  const auto rows = session.Cache(c.layer);
  auto* base =
      c.part == ContinuationPart::kKvarnKeyTail ? rows.key : rows.value;
  hip::attention::VisitKvarnTail(
      static_cast<std::uint32_t>(position), c.descriptor.rows_per_chunk,
      rows.kv_row,
      [&](std::size_t logical, std::size_t physical, std::size_t count) {
        const auto start = std::max(offset, logical);
        const auto end = std::min(offset + bytes, logical + count);
        if (start < end)
          copy(start - offset, base + physical + (start - logical),
               end - start);
      });
}

}  // namespace

ContinuationLayout LayoutOf(const runtime::DeviceModel& model) {
  return ContinuationLayout(runtime::ConfigOf(model), runtime::ContextOf(model),
                            runtime::VerifyRowsOf(model),
                            runtime::KvarnBitsOf(model));
}

ContinuationSlot::ContinuationSlot(
    cache::MutationGuard& guard,
    std::shared_ptr<const runtime::DeviceModel> model,
    std::shared_ptr<const ContinuationLayout> layout,
    std::shared_ptr<hip::SnapshotTransfer> restore)
    : TransferSlot(guard, restore->Native(), restore),
      model_(std::move(model)),
      layout_(std::move(layout)),
      stream_(CreateStream()),
      session_(model_, stream_, this) {}

ContinuationSlot::~ContinuationSlot() {
  // Transfers read and write the session: settle them before it goes.
  Drain();
  ReleaseRows();
  (void)hipStreamSynchronize(stream_);
  hip::LogCleanupError(hipStreamDestroy(stream_));
}

void ContinuationSlot::BeforeRewind(std::uint32_t position,
                                    std::uint32_t mtp_entry) {
  // BeginRestore already protected the entire old prefix before any loads.
  if (restoring)
    return;
  const ContinuationFrontier old{session_.position(), session_.mtp_position()};
  for (const auto& c : layout_->Components()) {
    if (c.descriptor.kind != cache::ComponentKind::kAppendRows)
      continue;
    const auto first =
        ContinuationLayout::RowsOf(c.part, {position, mtp_entry});
    const auto end = ContinuationLayout::RowsOf(c.part, old);
    if (first < end)
      guard.BeforeOverwrite(c.descriptor.id, first, end);
  }
}

void ContinuationSlot::ReleaseRows() noexcept {
  // A failed pass or a cancelled restore may have no readable frontier.
  const auto capacity = layout_->context();
  for (const auto& c : layout_->Components())
    if (c.descriptor.kind == cache::ComponentKind::kAppendRows)
      guard.BeforeRelease(
          c.descriptor.id, 0,
          ContinuationLayout::RowsOf(c.part, {capacity, capacity}));
}

std::size_t ContinuationSlot::ResidentDeviceBytes() const {
  return runtime::Session::DeviceBytes(*model_);
}

runtime::Session& ContinuationSlot::Execute() {
  if (!IsValid() || pending)
    throw std::logic_error(
        "Mistral 5: the cache slot is restoring, failed or transferring");
  return session_;
}

ContinuationAdapter::ContinuationAdapter(
    std::shared_ptr<const runtime::DeviceModel> model, cache::Identity identity)
    : SlotAdapterBase(std::move(identity)),
      model_(std::move(model)),
      layout_(std::make_shared<const ContinuationLayout>(LayoutOf(*model_))),
      chunk_(runtime::ChunkRowsOf(*model_)) {
  for (const auto& component : layout_->Components())
    descriptors_.push_back(component.descriptor);
}

ContinuationSlot& ContinuationAdapter::SlotOf(
    cache::Slot& slot, const runtime::DeviceModel* owner) const {
  auto& state = dynamic_cast<ContinuationSlot&>(slot);
  if (state.model_ != model_ || (owner && owner != model_.get()))
    throw std::invalid_argument(
        "Mistral 5: cache slot belongs to another model");
  return state;
}

std::unique_ptr<cache::Slot> ContinuationAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  return std::make_unique<ContinuationSlot>(
      guard, model_, layout_, std::make_shared<hip::SnapshotTransfer>());
}

ContinuationFrontier ContinuationAdapter::Readable(
    const ContinuationSlot& slot) const {
  if (!slot.IsValid() || slot.session_.verifying())
    throw std::logic_error(
        "Mistral 5: the cache slot holds no coherent frontier");
  const ContinuationFrontier f{slot.session_.position(),
                               slot.session_.mtp_position()};
  if (!layout_->Valid(f))
    throw std::logic_error("Mistral 5: the session's frontier is not held");
  return f;
}

std::vector<cache::ComponentPosition> ContinuationAdapter::Positions(
    const cache::Slot& slot) const {
  return layout_->Positions(Readable(SlotOf(const_cast<cache::Slot&>(slot))));
}

std::vector<Rows> ContinuationAdapter::PlanPrefill(const cache::Slot&,
                                                   Rows first, Rows end) const {
  if (first > end || end > layout_->context())
    throw std::invalid_argument("invalid Mistral 5 prefill plan");
  return cache::PrefillChunks(first, end, chunk_);
}

std::byte* ContinuationAdapter::RowBase(const ContinuationSlot& slot,
                                        const ContinuationComponent& c) const {
  const auto rows = IsMtpRows(c.part) ? slot.session_.MtpCache()
                                      : slot.session_.Cache(c.layer);
  switch (c.part) {
    case ContinuationPart::kKvarnRecords:
      return rows.records + c.descriptor.row_bytes;
    case ContinuationPart::kKey:
    case ContinuationPart::kMtpKey:
      return rows.key;
    case ContinuationPart::kValue:
    case ContinuationPart::kMtpValue:
      return rows.value;
    case ContinuationPart::kIndexKeys:
    case ContinuationPart::kMtpIndexKeys:
      return rows.index;
    default:
      throw std::invalid_argument("Mistral 5: not an append component");
  }
}

cache::Completion ContinuationAdapter::CapturePrivate(
    const cache::Slot& slot, cache::ComponentId id, std::span<std::byte> bytes,
    cache::Stream& stream) {
  const auto f = Readable(SlotOf(const_cast<cache::Slot&>(slot)));
  if (bytes.size() !=
      cache::PrivateStateBytes(layout_->Component(id).descriptor, f.position))
    throw std::invalid_argument("incorrect Mistral 5 private buffer size");
  return CapturePrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion ContinuationAdapter::CapturePrivatePiece(
    const cache::Slot& slot_base, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> out, cache::Stream& stream) {
  auto& slot = SlotOf(const_cast<cache::Slot&>(slot_base));
  const auto f = Readable(slot);
  const auto& c = layout_->Component(id);
  const auto total = cache::PrivateStateBytes(c.descriptor, f.position);
  if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
      offset > total || out.size() > total - offset)
    throw std::invalid_argument("invalid Mistral 5 private piece");
  const auto& session = slot.session_;
  if (IsTail(c.part)) {
    return slot.Transfer(false, stream, [&](hip::TransferStream& transfer) {
      std::ranges::fill(out, std::byte{});
      TailPiece(session, c, f.position, offset, out.size(),
                [&](std::size_t at, std::byte* src, std::size_t n) {
                  Check(hip::CopySnapshotToHost(out.data() + at, src, n,
                                                transfer.Native()));
                });
    });
  }
  std::vector<std::byte> metadata;
  Source source;
  switch (c.part) {
    case ContinuationPart::kLogits:
      source = {reinterpret_cast<const std::byte*>(slot.logits.data()),
                slot.logits.size() * sizeof(float), true};
      break;
    case ContinuationPart::kMetadata: {
      const auto owed = session.Owed();
      ContinuationMetadata m{
          f, !slot.logits.empty(), {owed.tokens.begin(), owed.tokens.end()}};
      metadata.resize(total);
      layout_->EncodeMetadata(m, metadata);
      source = {metadata.data(), metadata.size(), true};
      break;
    }
    case ContinuationPart::kRecurrent: {
      // A verification's commit may still be writing the state and history
      // on the session's stream (Session::Commit).
      Check(hipStreamSynchronize(session.stream()));
      const auto span = session.RecurrentState(c.layer);
      source = {span.data, span.bytes, false};
      break;
    }
    case ContinuationPart::kConvolution: {
      Check(hipStreamSynchronize(session.stream()));
      const auto span = session.ConvolutionHistory(c.layer);
      source = {span.data, span.bytes, false};
      break;
    }
    case ContinuationPart::kOwedHidden: {
      const auto owed = session.Owed();
      source = {owed.hidden,
                std::size_t{owed.rows} * runtime::ConfigOf(*model_).hidden *
                    sizeof(float),
                false};
      break;
    }
    default:
      throw std::invalid_argument("Mistral 5: not a private component");
  }
  if (source.bytes > total)
    throw std::logic_error("Mistral 5: private state exceeds its component");
  return slot.Transfer(false, stream, [&](hip::TransferStream& transfer) {
    // [offset, offset + size) of the component: the source's bytes, then
    // zeros.
    const auto end = offset + out.size();
    const auto copied_end = std::min(end, source.bytes);
    const auto copied = copied_end > offset ? copied_end - offset : 0;
    std::fill(out.begin() + copied, out.end(), std::byte{});
    if (!copied)
      return;
    if (source.host)
      std::memcpy(out.data(), source.data + offset, copied);
    else
      Check(hip::CopySnapshotToHost(out.data(), source.data + offset, copied,
                                    transfer.Native()));
  });
}

cache::Completion ContinuationAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  auto& state = SlotOf(slot);
  if (!state.restoring || state.failed)
    throw std::logic_error("Mistral 5 load requires an unfailed restore");
  try {
    const auto& d = layout_->Component(id).descriptor;
    if (bytes.size() !=
        cache::PrivateStateBytes(d, state.expected.at(id.value - 1).valid_rows))
      throw std::invalid_argument("incorrect Mistral 5 private buffer size");
  } catch (...) {
    state.failed = true;
    throw;
  }
  return LoadPrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion ContinuationAdapter::LoadPrivatePiece(
    cache::Slot& slot_base, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> in, cache::Stream& stream) {
  auto& slot = SlotOf(slot_base);
  if (!slot.restoring || slot.failed)
    throw std::logic_error("Mistral 5 load requires an unfailed restore");
  try {
    const auto& c = layout_->Component(id);
    const auto position = slot.expected.at(id.value - 1).valid_rows;
    const auto total = cache::PrivateStateBytes(c.descriptor, position);
    if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
        offset > total || in.size() > total - offset)
      throw std::invalid_argument("invalid Mistral 5 private piece");
    auto& session = slot.session_;
    std::byte* destination{};
    bool host = false;
    switch (c.part) {
      case ContinuationPart::kLogits:
        destination =
            reinterpret_cast<std::byte*>(slot.restored_logits_.data());
        host = true;
        break;
      case ContinuationPart::kMetadata:
        destination = slot.metadata_.data();
        host = true;
        break;
      case ContinuationPart::kRecurrent:
        destination = session.RecurrentState(c.layer).data;
        break;
      case ContinuationPart::kConvolution:
        destination = session.ConvolutionHistory(c.layer).data;
        break;
      case ContinuationPart::kKvarnKeyTail:
      case ContinuationPart::kKvarnValueTail:
        break;
      case ContinuationPart::kOwedHidden:
        destination = session.OwedHiddenRows(layout_->owed_rows());
        break;
      default:
        throw std::invalid_argument("Mistral 5: not a private component");
    }
    {
      const std::lock_guard lock(slot.restore_mutex);
      slot.coverage[id.value - 1].emplace_back(offset, offset + in.size());
    }
    return slot.Transfer(true, stream, [&](hip::TransferStream& transfer) {
      if (in.empty())
        return;
      if (IsTail(c.part))
        TailPiece(session, c, position, offset, in.size(),
                  [&](std::size_t at, std::byte* dst, std::size_t n) {
                    Check(hip::CopySnapshotToDevice(dst, in.data() + at, n,
                                                    transfer.Native()));
                  });
      else if (host)
        std::memcpy(destination + offset, in.data(), in.size());
      else
        Check(hip::CopySnapshotToDevice(destination + offset, in.data(),
                                        in.size(), transfer.Native()));
    });
  } catch (...) {
    slot.failed = true;
    throw;
  }
}

std::span<const std::byte> ContinuationAdapter::BorrowRowsView(
    const cache::Slot& base, cache::ComponentId id, Rows first,
    Rows end) const {
  const auto& slot = SlotOf(const_cast<cache::Slot&>(base));
  const auto& c = layout_->Component(id);
  const auto frontier = ContinuationLayout::RowsOf(c.part, Readable(slot));
  if (c.descriptor.kind != cache::ComponentKind::kAppendRows || first >= end ||
      end > frontier)
    throw std::invalid_argument("invalid Mistral 5 borrowed rows");
  // Target, batch and draft passes have fenced their row stores. A commit
  // can still have recurrent work queued, but never rewrites a lent row.
  const auto row = c.descriptor.row_bytes;
  return {RowBase(slot, c) + first * row, (end - first) * row};
}

cache::Completion ContinuationAdapter::CopyRowsOut(const cache::Slot& slot_base,
                                                   cache::ComponentId id,
                                                   Rows first, Rows end,
                                                   std::span<std::byte> out,
                                                   cache::Stream& stream) {
  auto& slot = SlotOf(const_cast<cache::Slot&>(slot_base));
  const auto f = Readable(slot);
  const auto& c = layout_->Component(id);
  const auto row = c.descriptor.row_bytes;
  const Rows frontier = ContinuationLayout::RowsOf(c.part, f);
  if (c.descriptor.kind != cache::ComponentKind::kAppendRows || first > end ||
      end > frontier || out.size() != (end - first) * row)
    throw std::invalid_argument("invalid Mistral 5 row capture");
  const auto* source = RowBase(slot, c) + first * row;
  return slot.Transfer(false, stream, [&](hip::TransferStream& transfer) {
    if (!out.empty())
      Check(hip::CopySnapshotToHost(out.data(), source, out.size(),
                                    transfer.Native()));
  });
}

cache::Completion ContinuationAdapter::CopyRowsIn(cache::Slot& slot_base,
                                                  cache::ComponentId id,
                                                  Rows first, Rows end,
                                                  std::span<const std::byte> in,
                                                  cache::Stream& stream) {
  auto& slot = SlotOf(slot_base);
  if (!slot.restoring || slot.failed)
    throw std::logic_error("Mistral 5 load requires an unfailed restore");
  try {
    const auto& c = layout_->Component(id);
    const auto row = c.descriptor.row_bytes;
    if (c.descriptor.kind != cache::ComponentKind::kAppendRows || first > end ||
        end > slot.expected.at(id.value - 1).valid_rows ||
        in.size() != (end - first) * row)
      throw std::invalid_argument("invalid Mistral 5 row restore");
    auto* destination = RowBase(slot, c) + first * row;
    {
      const std::lock_guard lock(slot.restore_mutex);
      slot.coverage[id.value - 1].emplace_back(first * row, end * row);
    }
    return slot.Transfer(true, stream, [&](hip::TransferStream& transfer) {
      if (!in.empty())
        Check(hip::CopySnapshotToDevice(destination, in.data(), in.size(),
                                        transfer.Native()));
    });
  } catch (...) {
    slot.failed = true;
    throw;
  }
}

void ContinuationAdapter::PrepareRestore(
    cache::RestoreSlot& base,
    const std::vector<cache::ComponentPosition>& ordered) {
  auto& slot = static_cast<ContinuationSlot&>(base);
  (void)layout_->FrontierOf(ordered);
  if (slot.session_.verifying())
    throw std::logic_error("Mistral 5: a verification awaits its commit");
  // Staging first: a refusal here leaves the slot as it was. The session's
  // stream is idle after this wait (a commit's restore may still be queued
  // on it), so loads on the restore stream race nothing.
  slot.metadata_.assign(layout_->MetadataBytes(), std::byte{});
  slot.restored_logits_.assign(runtime::ConfigOf(*model_).vocab, 0.F);
  Check(hipStreamSynchronize(slot.session_.stream()));
  slot.BeforeRewind(0, 0);
}

bool ContinuationAdapter::CommitRestore(cache::RestoreSlot& base) {
  auto& slot = static_cast<ContinuationSlot&>(base);
  ContinuationMetadata m;
  if (!layout_->DecodeMetadata(slot.metadata_, &m) ||
      m.frontier != layout_->FrontierOf(slot.expected))
    return false;
  slot.session_.RestoreFrontier(m.frontier.position, m.frontier.mtp_entry,
                                m.owed_tokens);
  if (m.logits)
    slot.logits = std::move(slot.restored_logits_);
  else
    slot.logits.clear();
  slot.restored_logits_ = {};
  slot.metadata_ = {};
  return true;
}

bool ContinuationAdapter::ResetSlot(cache::RestoreSlot& base) {
  auto& slot = static_cast<ContinuationSlot&>(base);
  slot.session_.Reset();
  slot.logits.clear();
  slot.restored_logits_ = {};
  slot.metadata_ = {};
  return true;
}

}  // namespace gufo::models::mistral5
