#include <array>
#include <stdexcept>

#include "src/core/hip/deferred_snapshot.hpp"

namespace {
using Rows = std::array<std::uint32_t, 2>;
using Frontier = gufo::hip::SnapshotFrontier<Rows>;

struct Snapshot : gufo::hip::DeferredSnapshot {
  explicit Snapshot(const Frontier& f)
      : DeferredSnapshot(f.registry, {}, {}, 0, 0, 0), lineage(f.lineage) {}
  std::shared_ptr<const Frontier::Lineage> lineage;
};
}  // namespace

int main() {
  // Empty payloads exercise the registry transaction without a device.
  Frontier target, source;
  const auto no_storage = [] { return nullptr; };
  target.Open(no_storage, 0);
  source.Open(no_storage, 0);
  auto saved = std::make_shared<Snapshot>(source);
  const Rows rows{8, 3};
  source.Publish(saved, rows);
  const auto clamp = [](Rows&) {};
  const auto unexpected = [] { throw std::logic_error("unexpected reset"); };
  if (!target.Restore(
          saved.get(), rows, rows, clamp,
          [](bool borrowed, Rows keep) { return !borrowed && keep == Rows{}; },
          unexpected))
    throw std::runtime_error("unrelated sessions shared rows");
  auto fork = std::make_shared<Snapshot>(target);
  const Rows live{5, 2};
  if (!source.Restore(
          fork.get(), live, rows, clamp,
          [&](bool borrowed, Rows keep) { return !borrowed && keep == live; },
          unexpected))
    throw std::runtime_error("fork lost its common prefix");
  if (!target.Restore(
          fork.get(), live, rows, clamp,
          [&](bool borrowed, Rows keep) { return borrowed && keep == rows; },
          unexpected))
    throw std::runtime_error("same-slot restore lost its live rows");

  for (bool throws : {false, true}) {
    bool reset = false;
    const auto reset_slot = [&] {
      std::unique_lock source_lock(source.registry->mutex, std::try_to_lock);
      std::unique_lock target_lock(target.registry->mutex, std::try_to_lock);
      if (target.lineage || !source_lock.owns_lock() ||
          !target_lock.owns_lock())
        throw std::logic_error("failed restore retained provenance or locks");
      reset = true;
    };
    try {
      if (target.Restore(
              saved.get(), live, rows, clamp,
              [&](bool, Rows) {
                if (throws)
                  throw std::domain_error("copy failed");
                return false;
              },
              reset_slot) ||
          throws)
        throw std::runtime_error("failed write was published");
    } catch (const std::domain_error&) {
      if (!throws)
        throw;
    }
    if (!reset)
      throw std::runtime_error("partial write escaped reset");
  }
}
