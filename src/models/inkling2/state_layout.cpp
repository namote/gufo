#include "src/models/inkling2/state_layout.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>

#include "src/models/inkling2/engine.hpp"

namespace gufo::models::inkling2 {

StateLayout::StateLayout(const Inkling2Config& c, std::uint32_t ring_rows,
                         bool drafter, KvType kv)
    : ring_rows_(ring_rows),
      logits_bytes_(std::size_t{c.n_vocab_text} * 4),
      vocab_(c.n_vocab_text),
      drafter_(drafter),
      kv_(kv),
      kvarn_(KvarnFormatOf(kv)) {
  if (ring_rows < kWindowRows + kRowsPerChunk - 1)
    throw std::invalid_argument(
        "inkling2: sliding-window ring smaller than a checkpoint keeps");
  const auto add = [&](Part part, cache::ComponentKind kind, std::size_t row,
                       std::size_t state, std::uint32_t visit, bool global,
                       cache::Rows chunk = kRowsPerChunk,
                       std::uint32_t version = 1) {
    const auto id = static_cast<std::uint32_t>(components_.size() + 1);
    // Inkling 2 private state never names rows (cache::PrivateStateBytes is
    // then state_bytes).
    assert(kind == cache::ComponentKind::kAppendRows || !row);
    cache::ComponentDescriptor d;
    d.id = {id};
    d.layout_version = version;
    d.kind = kind;
    d.row_bytes = row;
    d.rows_per_chunk = row ? chunk : 0;
    d.state_bytes = state;
    components_.push_back({d, part, visit, global});
  };
  add(Part::kMeta, cache::ComponentKind::kPrivateState, 0, kMetaBytes, 0,
      false);
  add(Part::kLogits, cache::ComponentKind::kPrivateState, 0, logits_bytes_, 0,
      false);
  add(Part::kConv, cache::ComponentKind::kPrivateState, 0, kConvBytes, 0,
      false);
  // Global visits: append rows. Window visits: private window state.
  const auto stream = [&](Part part, std::uint32_t visit, bool global) {
    if (global)
      add(part, cache::ComponentKind::kAppendRows, kKvRowBytes, 0, visit, true);
    else
      add(part, cache::ComponentKind::kPrivateState, 0, kWindowStateBytes,
          visit, false);
  };
  // KVarN: one group per record row and chunk (a group never crosses a
  // page, so every chunk can be retained); the version names the type.
  const auto kvarn_version = static_cast<std::uint32_t>(kv) + 1;
  for (std::uint32_t v = 0; v < kVisits; ++v) {
    const bool global = c.global_layer[c.PhysOfVisit(v)];
    if (global && IsKvarn(kv)) {
      add(Part::kKvarnRecords, cache::ComponentKind::kAppendRows,
          kvarn_.group_bytes, 0, v, true, 1, kvarn_version);
      add(Part::kKvarnPlane, cache::ComponentKind::kPrivateState, 0,
          kKvarnPlaneStateBytes, v, true, kRowsPerChunk, kvarn_version);
      continue;
    }
    stream(Part::kKey, v, global);
    stream(Part::kValue, v, global);
  }
  if (drafter) {
    add(Part::kDraftF, cache::ComponentKind::kPrivateState, 0, kDraftFBytes, 0,
        false);
    for (std::uint32_t l = 0; l < kDraftLayers; ++l) {
      const bool global = !Drafter::WindowLayer(static_cast<int>(l));
      stream(Part::kKey, kVisits + l, global);
      stream(Part::kValue, kVisits + l, global);
    }
  }
}

const StateComponent& StateLayout::Component(cache::ComponentId id) const {
  if (id.value == 0 || id.value > components_.size())
    throw std::invalid_argument("invalid Inkling 2 component id");
  return components_[id.value - 1];
}

std::vector<cache::ComponentPosition> StateLayout::Positions(
    std::size_t position) const {
  std::vector<cache::ComponentPosition> p;
  p.reserve(components_.size());
  for (const auto& c : components_)
    p.push_back({c.descriptor.id,
                 IsKvarnRecords(c) ? KvarnRecordRows(position) : position});
  return p;
}

std::pair<cache::Rows, cache::Rows> StateLayout::RestoreRange(
    const cache::ComponentDescriptor& d, cache::Rows position) {
  if (d.kind == cache::ComponentKind::kPrivateState)
    return {0, cache::PrivateStateBytes(d, position)};
  return {0, position};
}

std::size_t StateLayout::PrivateBytes() const {
  std::size_t b = 0;
  for (const auto& c : components_)
    if (c.descriptor.kind == cache::ComponentKind::kPrivateState)
      b += cache::PrivateStateMaxBytes(c.descriptor);
  return b;
}

std::size_t StateLayout::SessionBytes(std::uint32_t context) const {
  std::size_t b = kConvBytes + (drafter_ ? kDraftFBytes : 0);
  for (const auto& c : components_) {
    if (c.part == Part::kKey || c.part == Part::kValue)
      b += kKvRowBytes * (c.global ? context : ring_rows_);
    else if (c.part == Part::kKvarnRecords)
      b += KvarnRecordPages(kvarn_, KvarnRecordRows(context)) * kKvarnPageBytes;
    else if (c.part == Part::kKvarnPlane)
      b += kKvarnPlaneStateBytes;
  }
  return b;
}

std::size_t StateLayout::GrowingBytesPerToken() const {
  std::size_t b = 0;
  for (const auto& c : components_) {
    if ((c.part == Part::kKey || c.part == Part::kValue) && c.global)
      b += kKvRowBytes;
    else if (c.part == Part::kKvarnRecords)
      b += KvarnBytesPerToken(kvarn_, 1);
  }
  return b;
}

void MaskKvarnPlane(std::uint64_t position, std::size_t offset,
                    std::span<std::byte> bytes) {
  std::size_t at = 0;
  while (at < bytes.size()) {
    const std::size_t byte = offset + at;
    const std::size_t row = (byte % kKvarnPlaneBytes) / kKvarnPlaneRowBytes;
    const std::size_t row_end =
        (byte / kKvarnPlaneRowBytes + 1) * kKvarnPlaneRowBytes;
    const std::size_t n = std::min(bytes.size() - at, row_end - byte);
    if (!KvarnPlaneRowValid(position, row))
      std::memset(bytes.data() + at, 0, n);
    at += n;
  }
}

// ---------------------------------------------------------------------------------------------
// SessionStateAccess, host part: the frontier, hooks and stream geometry. The
// copies are in state_access.cpp (HIP).

SessionStateAccess::Stream SessionStateAccess::RowStream(const Session& s,
                                                         std::uint32_t visit,
                                                         bool value) {
  if (visit >= kVisits) {
    const std::uint32_t l = visit - kVisits;
    if (l >= kDraftLayers || s.draft_.k[l] == nullptr)
      throw std::invalid_argument("inkling2: no drafter layer for the visit");
    return {value ? s.draft_.v[l] : s.draft_.k[l], s.draft_.cap[l],
            !Drafter::WindowLayer(static_cast<int>(l))};
  }
  const auto& sl = s.slots_.at(visit);
  return {value ? sl.v : sl.k, sl.rows, sl.global};
}

std::size_t SessionStateAccess::Position(const Session& s) {
  return s.pos_;
}

bool SessionStateAccess::Global(const Session& s, std::uint32_t v) {
  return RowStream(s, v, false).global;
}

bool SessionStateAccess::HasLogits(const Session& s) {
  return s.logits_stale_ || !s.logits_.empty();
}

std::span<const std::byte> SessionStateAccess::RowsView(const Session& s,
                                                        std::uint32_t visit,
                                                        bool value,
                                                        cache::Rows first,
                                                        cache::Rows end) {
  const auto sl = RowStream(s, visit, value);
  // A demand-mapped session address can take another page under
  // copy-on-write: the cache retains pages instead (RetainRows).
  if (!sl.global || first > end || end > sl.rows || DemandMapped(s))
    return {};
  const auto* base = static_cast<const std::byte*>(sl.base);
  return {base + first * kKvRowBytes, (end - first) * kKvRowBytes};
}

void SessionStateAccess::SetFrontier(Session& s, std::size_t position,
                                     const float* logits, std::size_t n) {
  s.pos_ = position;
  // The DSpark context of a shorter prefix stays valid; a restore (RowsIn /
  // ConvVisitIn) already dropped it.
  s.draft_.valid = std::min(s.draft_.valid, position);
  if (s.draft_.first > s.draft_.valid)
    s.draft_.first = s.draft_.valid = 0;
  if (logits != nullptr)
    s.logits_.assign(logits, logits + n);
  else
    s.logits_.clear();
  s.logits_stale_ = false;
}

void SessionStateAccess::SetHooks(Session& s, SessionHooks* h) {
  s.hooks_ = h;
}

void SessionStateAccess::DraftOut(const Session& s, StateMeta& m) {
  if (s.draft_.f == nullptr)
    return;
  m.draft_first = s.draft_.first;
  m.draft_valid = s.draft_.valid;
  m.draft_f_pos = s.draft_.f_pos;
}

void SessionStateAccess::DraftIn(Session& s, const StateMeta& m) {
  // Only a context that reaches the frontier: rows a window still holds and
  // the Markov vector of the last token. Anything else restarts at the
  // frontier, as before.
  s.draft_.first = s.draft_.valid = 0;
  s.draft_.f_pos = static_cast<std::size_t>(-1);
  if (s.draft_.f == nullptr || m.draft_valid != s.pos_ ||
      m.draft_first > m.draft_valid || s.pos_ == 0 ||
      m.draft_f_pos != s.pos_ - 1)
    return;
  s.draft_.first = static_cast<std::size_t>(m.draft_first);
  s.draft_.valid = static_cast<std::size_t>(m.draft_valid);
  s.draft_.f_pos = static_cast<std::size_t>(m.draft_f_pos);
}

}  // namespace gufo::models::inkling2
