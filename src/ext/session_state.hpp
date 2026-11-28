// Session state memory for extensions: the memory of one session's declared
// state (state_declaration.hpp).
//
// Upstream Gufo (#1251, #1258, #1333) maps kContext regions in 2 MiB pages as
// rows are written, shares pages with checkpoints and charges a shared
// account. This fork allocates every buffer whole instead, which is upstream's
// own behaviour without demand mapping (mem::DemandMapped() false): kContext
// and kWhole buffers are one allocation at full size, the region methods have
// nothing to map, and sessions have no account. Only extensions allocate
// through it; Flash-Next and Qwen3.8-27B keep their own state. See
// plan/inkling2/I2-DESIGN.md §3.3.
#ifndef GUFO_EXT_SESSION_STATE_HPP_
#define GUFO_EXT_SESSION_STATE_HPP_

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/ext/state_declaration.hpp"

namespace gufo::mem {

/// Never constructed here: sessions of this fork have no state account.
class StateAccount;
/// Never constructed here: regions share no pages.
class SharedPage;

/// Whether session state is demand-mapped. Never, in this fork.
[[nodiscard]] constexpr bool DemandMapped() noexcept {
  return false;
}

/// The rows of one kContext or kWhole buffer at a fixed address, backed
/// whole. The calls a demand-mapped region needs before a write or a restore
/// succeed at once.
class Region {
public:
  Region(void* base, std::size_t bytes, const RegionShape& shape) noexcept
      : base_(base), bytes_(bytes), shape_(shape) {}
  Region(const Region&) = delete;
  Region& operator=(const Region&) = delete;

  [[nodiscard]] void* data() const noexcept { return base_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }
  [[nodiscard]] const RegionShape& shape() const noexcept { return shape_; }
  [[nodiscard]] static constexpr bool demand_mapped() noexcept { return false; }
  [[nodiscard]] std::size_t backed_rows() const noexcept { return shape_.rows; }

  /// Rows [0, rows) are backed: always true, every row is.
  [[nodiscard]] bool Ensure(std::size_t rows,
                            std::string* error = nullptr) const;
  /// Nothing is shared, so nothing is replaced.
  [[nodiscard]] bool PrepareWrite(std::size_t first_row, std::size_t end_row,
                                  std::size_t kept_rows,
                                  std::string* error = nullptr) const;
  /// No page is planned or shared: returns one false per planned page.
  [[nodiscard]] std::vector<bool> Restore(
      std::span<const std::shared_ptr<SharedPage>> plan,
      std::size_t rows) const;
  /// No remap is pending.
  [[nodiscard]] bool SettleRemaps(std::string* error = nullptr) const;

private:
  void* base_;
  std::size_t bytes_;
  RegionShape shape_;
};

/// The memory of one session's declared state: every buffer one zeroed
/// device allocation (hip::AllocateDevice, placed like other session state).
/// Creation clears on the null stream and waits for it. Destruction frees
/// every buffer; call it where no work that uses them is in flight.
class SessionState {
public:
  /// Every buffer of `declaration`, or null with `error` set. `charged` is
  /// accepted for upstream's signature; no account exists either way.
  [[nodiscard]] static std::unique_ptr<SessionState> Create(
      const StateDeclaration& declaration, std::string* error,
      bool charged = true);
  ~SessionState();
  SessionState(const SessionState&) = delete;
  SessionState& operator=(const SessionState&) = delete;

  [[nodiscard]] void* data(StateBufferId id) const { return data_.at(id); }
  template<typename T>
  [[nodiscard]] T* data(StateBufferId id) const {
    return static_cast<T*>(data(id));
  }
  /// The region of a kContext or kWhole buffer; null for a kFixed one.
  [[nodiscard]] const std::shared_ptr<Region>& region(StateBufferId id) const {
    return regions_.at(id);
  }
  /// Always null: no demand-mapped state to charge.
  [[nodiscard]] const std::shared_ptr<StateAccount>& account() const noexcept {
    return account_;
  }
  /// Bytes allocated, as StateDeclaration::Bytes(StateBytes::kSize) counts.
  [[nodiscard]] std::size_t allocated_bytes() const noexcept {
    return allocated_bytes_;
  }

private:
  SessionState() = default;

  std::shared_ptr<StateAccount> account_;
  std::vector<void*> data_;
  std::vector<std::shared_ptr<Region>> regions_;
  std::vector<void*> allocations_;
  std::size_t allocated_bytes_{0};
};

}  // namespace gufo::mem

#endif  // GUFO_EXT_SESSION_STATE_HPP_
