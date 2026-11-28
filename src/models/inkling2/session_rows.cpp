// The global K/V rows of a Session: backing them before writes, restoring
// them, retaining them for checkpoints and copying them for the cache, all
// through mem::Region (src/ext/session_state.hpp). Host code, shared by the
// engine and the CPU fake of the cache tests (tests/cache/fake_engine.cpp);
// the device calls are the regions' backend. See plan/inkling2/I6A-DESIGN.md.
#include <stdexcept>
#include <string>

#include "src/ext/session_state.hpp"
#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/state_layout.hpp"

namespace gufo::models::inkling2 {
namespace {

[[noreturn]] void Fail(const char* what, const std::string& error) {
  throw std::runtime_error(std::string("inkling2: state memory: ") + what +
                           ": " + error);
}

}  // namespace

std::shared_ptr<mem::StateAccount> Session::account() const {
  return state_ ? state_->account() : nullptr;
}

void Session::EnsureRows(std::size_t end) {
  std::string error;
  for (const auto& region : regions_)
    if (!region->Ensure(end + kKvMarginRows, &error))
      Fail("cannot back K/V rows", error);
  if (state_ && !state_->pages()->SettleIfPending(&error))
    Fail("cannot settle K/V pages", error);
}

void Session::BackRows(std::size_t first, std::size_t end) {
  if (regions_.empty())
    return;
  auto& pages = *state_->pages();
  // Pages whose last checkpoint dropped are unmapped here, between launches.
  pages.Reap();
  std::string error;
  for (const auto& region : regions_)
    if (!region->Ensure(end + kKvMarginRows, &error))
      Fail("cannot back K/V rows", error);
  // Appends keep the rows before `first`; a page a checkpoint keeps rows of
  // is copied only where the write lands in those rows. One barrier for
  // every region.
  for (const auto& region : regions_)
    if (!region->PrepareWrite(first, end, first, &error))
      Fail("cannot prepare K/V rows", error);
  if (!pages.SettleIfPending(&error))
    Fail("cannot settle K/V pages", error);
}

void Session::PrepareRestore(std::size_t rows) {
  for (const auto& region : regions_)
    region->BeginLoad(rows);
}

bool Session::FinishRestore(std::string* error) {
  for (const auto& region : regions_) {
    if (!region->FinishLoad(error)) {
      AbortRestore();
      return false;
    }
  }
  return !state_ || state_->pages()->SettleIfPending(error);
}

void Session::AbortRestore() noexcept {
  for (const auto& region : regions_)
    region->AbortLoad();
}

void Session::ReleaseRows() noexcept {
  for (const auto& region : regions_)
    region->Release();
  if (state_)
    state_->pages()->Reap();
}

std::size_t Session::mapped_pages() const {
  return state_ ? state_->mapped_pages() : 0;
}

// ---- SessionStateAccess: global rows ---------------------------------------

mem::Region* SessionStateAccess::GlobalRegion(const Session& s,
                                              std::uint32_t visit, bool value) {
  const std::size_t i = std::size_t{visit} * 2 + (value ? 1 : 0);
  return i < s.stream_regions_.size() ? s.stream_regions_[i].get() : nullptr;
}

bool SessionStateAccess::DemandMapped(const Session& s) {
  return !s.regions_.empty() && s.regions_.front()->demand_mapped();
}

void SessionStateAccess::GlobalRowsOut(const Session& s, std::uint32_t visit,
                                       bool value, cache::Rows first,
                                       cache::Rows end, std::byte* dst) {
  const auto* region = GlobalRegion(s, visit, value);
  if (region == nullptr)
    throw std::invalid_argument("inkling2: no global rows for the visit");
  std::string error;
  if (!region->ReadRows(first, end, dst, &error))
    Fail("rows out", error);
}

void SessionStateAccess::GlobalRowsIn(Session& s, std::uint32_t visit,
                                      bool value, cache::Rows first,
                                      cache::Rows end, const std::byte* src) {
  auto* region = GlobalRegion(s, visit, value);
  if (region == nullptr)
    throw std::invalid_argument("inkling2: no global rows for the visit");
  std::string error;
  if (!region->Load(first, end, src, &error))
    Fail("rows in", error);
}

cache::Adapter::RetainedRows SessionStateAccess::RetainRows(Session& s,
                                                            std::uint32_t visit,
                                                            bool value,
                                                            cache::Rows first,
                                                            cache::Rows end) {
  auto* region = GlobalRegion(s, visit, value);
  if (region == nullptr || end > s.pos_)
    return {};
  auto retained = region->Retain(first, end);
  return {std::move(retained.owner), retained.bytes};
}

bool SessionStateAccess::FinishRestore(Session& s, std::string* error) {
  return s.FinishRestore(error);
}

void SessionStateAccess::AbortRestore(Session& s) noexcept {
  s.AbortRestore();
}

void SessionStateAccess::ReleaseRows(Session& s) noexcept {
  s.ReleaseRows();
}

}  // namespace gufo::models::inkling2
