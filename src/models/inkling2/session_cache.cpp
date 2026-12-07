#include "src/models/inkling2/session_cache.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "src/ext/session_state.hpp"

namespace gufo::models::inkling2 {
namespace {

using cache::Rows;

void CopyBytes(std::span<const std::byte> source, std::size_t offset,
               std::span<std::byte> destination) {
  std::ranges::copy(source.subspan(offset, destination.size()),
                    destination.begin());
}

// The persistent convolution component has a visit-major byte layout.
void HistoryPieces(std::size_t offset, auto bytes, auto transfer) {
  while (!bytes.empty()) {
    const auto [visit, inner] =
        std::pair{offset / kConvBytesPerVisit, offset % kConvBytesPerVisit};
    const auto count = std::min(bytes.size(), kConvBytesPerVisit - inner);
    transfer(static_cast<unsigned>(visit), inner, bytes.first(count));
    bytes = bytes.subspan(count);
    offset += count;
  }
}

}  // namespace

Inkling2Slot::Inkling2Slot(SessionCache& adapter, cache::MutationGuard& guard,
                           std::unique_ptr<Session> session)
    : CodecRestoreSlot(guard), adapter_(adapter), session_(std::move(session)) {
  session_->SetHooks(this);
}

Inkling2Slot::~Inkling2Slot() {
  NotifyRows(false);
  session_->SetHooks(nullptr);
}

void Inkling2Slot::BeforeWrite(std::size_t first, std::size_t end) {
  if (!IsValid())
    throw std::logic_error("cache slot cannot execute during restore");
  BeforeAppend(first);
  const auto records = KvarnWrittenRecords(session_->kvarn_tail(),
                                           static_cast<std::uint32_t>(first),
                                           static_cast<std::uint32_t>(end));
  for (const auto& c : adapter_.layout().components()) {
    if (c.descriptor.kind != cache::ComponentKind::kAppendRows)
      continue;
    if (!IsKvarnRecords(c)) {
      guard.BeforeOverwrite(c.descriptor.id, first, end);
    } else if (records.first_record < records.end_record) {
      guard.BeforeOverwrite(c.descriptor.id, records.first_record,
                            records.end_record);
    }
  }
}

Rows Inkling2Slot::CapturePosition() const {
  return boundary ? boundary->cp->position : session_->position();
}

void Inkling2Slot::NotifyRows(bool overwrite) {
  for (const auto& component : adapter_.Components()) {
    if (component.kind != cache::ComponentKind::kAppendRows)
      continue;
    const auto end = adapter_.engine_->max_context();
    if (overwrite)
      guard.BeforeOverwrite(component.id, 0, end);
    else
      guard.BeforeRelease(component.id, 0, end);
  }
}

SessionCache::SessionCache(std::shared_ptr<Engine> engine,
                           cache::Identity identity, bool durable,
                           std::size_t plan_step)
    : CodecAdapter(std::move(identity)),
      engine_(std::move(engine)),
      layout_(engine_->config(), engine_->ring_rows(), engine_->has_drafter(),
              engine_->kv_type()),
      durable_(durable),
      plan_step_(plan_step) {
  if (!plan_step_)
    throw std::invalid_argument("cache prefill step must be positive");
  for (const auto& c : layout_.components())
    Bind(c.descriptor, CodecFor(c));
}

SessionCache::Codec SessionCache::CodecFor(const StateComponent& c) const {
  using S = Inkling2Slot;
  Codec codec;
  const auto visit = c.visit;
  const bool retain = engine_->demand_mapped();
  switch (c.part) {
    case Part::kMeta:
      codec.capture = [this](const S& slot, auto offset, auto out) {
        const auto metadata = Metadata(slot);
        CopyBytes(std::as_bytes(std::span{&metadata, 1}), offset, out);
      };
      break;
    case Part::kLogits:
      codec.capture = [](const S& slot, auto offset, auto out) {
        const auto* cp = slot.boundary ? slot.boundary->cp : nullptr;
        const auto logits =
            cp && !cp->logits.empty()
                ? cp->logits
                : std::span<const float>{slot.session().logits()};
        if (logits.empty())
          std::ranges::fill(out, std::byte{});
        else
          CopyBytes(std::as_bytes(logits), offset, out);
      };
      break;
    case Part::kConv:
      codec.capture = [](const S& slot, auto offset, auto out) {
        const auto* cp = slot.boundary ? slot.boundary->cp : nullptr;
        if (cp && cp->conv) {
          Session::DeviceBytesOut(
              reinterpret_cast<const std::byte*>(cp->conv) + offset, out.size(),
              out.data());
          return;
        }
        HistoryPieces(offset, out, [&](auto v, auto inner, auto bytes) {
          slot.session().ConvVisitOut(v, inner, bytes.size(), bytes.data());
        });
      };
      codec.load = [](S& slot, auto offset, auto in) {
        HistoryPieces(offset, in, [&](auto v, auto inner, auto bytes) {
          slot.session().ConvVisitIn(v, inner, bytes.size(), bytes.data());
        });
      };
      break;
    case Part::kDraftF:
      codec.capture = [](const S& slot, auto offset, auto out) {
        const auto* cp = slot.boundary ? slot.boundary->cp : nullptr;
        if (cp && cp->draft_f)
          Session::DeviceBytesOut(
              reinterpret_cast<const std::byte*>(cp->draft_f) + offset,
              out.size(), out.data());
        else
          slot.session().DraftFOut(offset, out.size(), out.data());
      };
      codec.load = [](S& slot, auto offset, auto in) {
        slot.session().DraftFIn(offset, in.size(), in.data());
      };
      break;
    case Part::kKvarnPlane:
      codec.capture = [visit](const S& slot, auto offset, auto out) {
        if (slot.CapturePosition() != slot.session().position())
          throw std::logic_error("cannot export an interior KVarN plane");
        slot.session().KvarnPlaneOut(visit, offset, out.size(), out.data());
      };
      codec.install = [visit](S& slot, Rows, auto bytes) {
        slot.session().KvarnPlaneIn(visit, bytes.data());
      };
      break;
    case Part::kKvarnRecords:
      codec.clock = [](Rows frontier) { return KvarnRecordRows(frontier); };
      codec.written = [](Rows rows) {
        return (rows + 1) * hip::kKvarnGroupTokens;
      };
      codec.read = [visit](const S& slot, Rows first, Rows end, auto bytes) {
        slot.session().KvarnRecordsOut(visit, first, end, bytes.data());
      };
      codec.write = [visit](S& slot, Rows first, Rows end, auto bytes) {
        slot.session().KvarnRecordsIn(visit, first, end, bytes.data());
      };
      if (retain)
        codec.retain = [visit](S& slot, Rows first, Rows end) {
          return slot.session().KvarnRetainRecords(visit, first, end);
        };
      break;
    case Part::kKey:
    case Part::kValue: {
      const bool value = c.part == Part::kValue;
      if (c.global) {
        codec.read = [visit, value](const S& slot, Rows first, Rows end,
                                    auto bytes) {
          slot.session().RowsOut(visit, value, first, end, bytes.data());
        };
        codec.write = [visit, value](S& slot, Rows first, Rows end,
                                     auto bytes) {
          slot.session().RowsIn(visit, value, first, end, bytes.data());
        };
        codec.borrow = [visit, value](const S& slot, Rows first, Rows end) {
          return slot.session().RowsView(visit, value, first, end);
        };
        if (retain)
          codec.retain = [visit, value](S& slot, Rows first, Rows end) {
            return slot.session().RetainRows(visit, value, first, end);
          };
      } else {
        codec.capture = [visit, value](const S& slot, auto offset, auto out) {
          const auto end = slot.CapturePosition();
          const auto start = WindowFirstRow(end);
          const auto written =
              slot.boundary ? slot.boundary->cp->valid_end : end;
          if (!core::plan::RingRetains(start, written,
                                       slot.adapter_.layout().ring_rows()))
            throw std::logic_error("checkpoint window has been overwritten");
          const auto first_row = offset / kKvRowBytes;
          const auto last_row =
              (offset + out.size() + kKvRowBytes - 1) / kKvRowBytes;
          std::vector<std::byte> bytes((last_row - first_row) * kKvRowBytes);
          const auto first = start + first_row;
          const auto last = std::min<Rows>(end, start + last_row);
          if (first < last)
            slot.session().RowsOut(visit, value, first, last, bytes.data());
          CopyBytes(bytes, offset % kKvRowBytes, out);
        };
        codec.install = [visit, value](S& slot, Rows end, auto bytes) {
          const auto start = WindowFirstRow(end);
          if (start < end)
            slot.session().RowsIn(visit, value, start, end, bytes.data());
        };
      }
      break;
    }
  }
  return codec;
}

StateMeta SessionCache::Metadata(const Inkling2Slot& slot) const {
  StateMeta metadata;
  metadata.position = slot.CapturePosition();
  metadata.ring_rows = layout_.ring_rows();
  metadata.kv_type = static_cast<std::uint8_t>(layout_.kv_type());
  metadata.block = static_cast<std::uint32_t>(
      slot.boundary ? slot.boundary->block : slot.block);
  metadata.logits_valid = slot.boundary || slot.session().has_logits();
  if (!layout_.drafter())
    return metadata;
  if (const auto* view = slot.boundary) {
    metadata.draft_first = view->cp->draft_first;
    metadata.draft_valid = view->cp->draft_valid;
    metadata.draft_f_pos = view->cp->draft_f_pos;
  } else {
    slot.session().DraftOut(metadata);
  }
  return metadata;
}

Inkling2Slot& SessionCache::AsSlot(cache::Slot& slot) const {
  auto* model = dynamic_cast<Inkling2Slot*>(&slot);
  if (!model || &model->adapter_ != this)
    throw std::invalid_argument("cache slot belongs to another engine");
  return *model;
}

Session& SessionCache::GetSession(cache::Slot& slot) const {
  auto& model = AsSlot(slot);
  if (!model.IsValid())
    throw std::logic_error("cache slot is not ready for execution");
  return model.session();
}

std::unique_ptr<cache::Slot> SessionCache::CreateSlot(
    cache::MutationGuard& guard) {
  return std::make_unique<Inkling2Slot>(*this, guard, engine_->NewSession());
}

std::vector<cache::ComponentPosition> SessionCache::PrefillCheckpointPositions(
    const cache::Slot& slot, Rows boundary) const {
  const auto& model = AsSlot(const_cast<cache::Slot&>(slot));
  if (!model.IsValid() || model.boundary ||
      boundary <= model.session().position() ||
      boundary > engine_->max_context())
    throw std::invalid_argument("invalid in-pass cache frontier");
  return PositionsAt(boundary);
}

void SessionCache::PrefillThrough(
    cache::Slot& slot, std::span<const std::int32_t> tokens,
    std::span<const std::size_t> boundaries, std::span<const Block> blocks,
    const std::function<void(std::size_t)>& consume, const PrefillYield* yield,
    std::span<const InputRows> rows) const {
  auto& model = AsSlot(slot);
  if (!model.IsValid() || model.boundary || !consume || boundaries.empty() ||
      blocks.size() != boundaries.size())
    throw std::invalid_argument("invalid in-pass cache capture");
  engine_->Forward(model.session(), tokens, {}, yield, rows, boundaries,
                   [&](std::size_t i, const Engine::PrefillCheckpoint& cp) {
                     const Inkling2Slot::BoundaryView boundary{&cp, blocks[i]};
                     struct ResetView {
                       const Inkling2Slot::BoundaryView*& view;
                       ~ResetView() { view = nullptr; }
                     } reset{model.boundary};
                     model.boundary = &boundary;
                     consume(i);
                   });
}

std::vector<Rows> SessionCache::PlanPrefill(const cache::Slot& slot, Rows first,
                                            Rows end) const {
  const auto& model = AsSlot(const_cast<cache::Slot&>(slot));
  if (!model.IsValid() || first > end || end > engine_->max_context())
    throw std::invalid_argument("invalid cache prefill range");
  return cache::PrefillChunks(first, end, plan_step_);
}

bool SessionCache::OnlyRetained(const void* rows) const {
  const auto& pages = engine_->state_pages();
  if (!pages)
    return false;
  const auto found = pages->FindPark(rows);
  return found.page && found.page->maps() == 0;
}

void SessionCache::PrepareRestore(
    cache::RestoreSlot& slot,
    const std::vector<cache::ComponentPosition>& ordered) {
  auto& model = static_cast<Inkling2Slot&>(slot);
  const auto target = ordered.front().valid_rows;
  if (target > engine_->max_context() || ordered != PositionsAt(target))
    throw std::invalid_argument("invalid cache restore frontier");
  model.NotifyRows(true);
  Fence();
  model.failed = true;
  try {
    model.session().PrepareRestore(target);
    model.staging.resize(ordered.size());
  } catch (...) {
    model.session().AbortRestore();
    model.ClearStaging();
    throw;
  }
  model.synced_rows = 0;
}

bool SessionCache::CommitRestore(cache::RestoreSlot& slot) {
  auto& model = static_cast<Inkling2Slot&>(slot);
  const auto target = model.expected.front().valid_rows;
  StateMeta metadata;
  std::memcpy(&metadata, model.staging[0].data(), sizeof(metadata));
  if (metadata.version != StateMeta::kVersion || metadata.position != target ||
      metadata.ring_rows != layout_.ring_rows() ||
      metadata.kv_type != static_cast<std::uint8_t>(layout_.kv_type()) ||
      metadata.block > static_cast<unsigned>(Block::kToolBody) ||
      metadata.logits_valid > 1 || (!metadata.logits_valid && target))
    return false;
  Fence();
  std::string error;
  if (!model.session().FinishRestore(&error))
    return false;
  InstallPrivate(model, target);
  std::vector<float> logits;
  if (metadata.logits_valid) {
    logits.resize(layout_.vocab());
    std::memcpy(logits.data(), model.staging[1].data(),
                model.staging[1].size());
  }
  model.session().SetKvarnTail(IsKvarn(layout_.kv_type())
                                   ? KvarnRestoredTailAt(target)
                                   : KvarnResetTail());
  model.session().SetFrontier(target, std::move(logits));
  if (layout_.drafter())
    model.session().DraftIn(metadata);
  model.block = static_cast<Block>(metadata.block);
  model.ClearStaging();
  return true;
}

void SessionCache::RestoreRefused(cache::RestoreSlot& slot) {
  auto& model = static_cast<Inkling2Slot&>(slot);
  model.session().AbortRestore();
  model.ClearStaging();
}

bool SessionCache::ResetSlot(cache::RestoreSlot& slot) {
  auto& model = static_cast<Inkling2Slot&>(slot);
  model.NotifyRows(false);
  model.session().AbortRestore();
  model.session().ReleaseRows();
  model.synced_rows = 0;
  engine_->Reset(model.session());
  model.block = Block::kIdle;
  model.ClearStaging();
  return true;
}
}  // namespace gufo::models::inkling2
