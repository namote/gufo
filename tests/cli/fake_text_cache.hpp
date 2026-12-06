#ifndef GUFO_TESTS_CLI_FAKE_TEXT_CACHE_HPP_
#define GUFO_TESTS_CLI_FAKE_TEXT_CACHE_HPP_

#include <array>
#include <cstring>
#include <stdexcept>

#include "src/cli/serve/component_text_cache.hpp"
#include "tests/cache/fake_adapter.hpp"

namespace gufo::server::testing {
// One private component contains the fake runner's entire execution state.
struct FakeFrontier {
  cache::Token label{};
  std::size_t position{}, decode_count{};
  std::optional<cache::Token> frontier;
};

struct FakeTextSlot final : cache::Slot {
  explicit FakeTextSlot(cache::MutationGuard& guard) : guard(guard) {}
  bool IsValid() const noexcept override { return !restoring; }
  cache::MutationGuard& guard;
  FakeFrontier state;
  bool restoring{};
};

struct FakeTextAdapter final : cache::Adapter {
  std::function<void()> created, invalidated, captured, restored;
  cache::Capabilities GetCapabilities() const override { return {true, true}; }
  std::span<const cache::ComponentDescriptor> Components() const override {
    static constexpr cache::ComponentDescriptor component{
        {1}, 1, cache::ComponentKind::kPrivateState,
        0,   0, sizeof(FakeFrontier)};
    return {&component, 1};
  }
  cache::Identity CompatibilityIdentity() const override { return {1}; }
  std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard& guard) override {
    if (created)
      created();
    return std::make_unique<FakeTextSlot>(guard);
  }
  std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override {
    return {{{1}, static_cast<const FakeTextSlot&>(slot).state.position}};
  }
  std::vector<cache::Rows> PlanPrefill(const cache::Slot&, cache::Rows,
                                       cache::Rows end) const override {
    return {end};
  }
  void BeginRestore(cache::Slot& slot,
                    std::span<const cache::ComponentPosition>) override {
    static_cast<FakeTextSlot&>(slot).restoring = true;
  }
  cache::Completion CapturePrivate(const cache::Slot& slot, cache::ComponentId,
                                   std::span<std::byte> out,
                                   cache::Stream& stream) override {
    if (captured)
      captured();
    const auto& state = static_cast<const FakeTextSlot&>(slot).state;
    if (out.size() != sizeof(state))
      throw std::logic_error("invalid fake capture size");
    static_assert(std::is_trivially_copyable_v<FakeFrontier>);
    std::memcpy(out.data(), &state, out.size());
    return static_cast<cache::testing::FakeStream&>(stream).Submit(
        [] { return cache::TransferResult::kSucceeded; });
  }
  cache::Completion LoadPrivate(cache::Slot& slot, cache::ComponentId,
                                std::span<const std::byte> in,
                                cache::Stream& stream) override {
    auto& state = static_cast<FakeTextSlot&>(slot).state;
    if (in.size() != sizeof(state))
      throw std::logic_error("invalid fake restore size");
    std::memcpy(&state, in.data(), in.size());
    if (restored)
      restored();
    return static_cast<cache::testing::FakeStream&>(stream).Submit(
        [] { return cache::TransferResult::kSucceeded; });
  }
  cache::Completion CopyRowsOut(const cache::Slot&, cache::ComponentId,
                                cache::Rows, cache::Rows, std::span<std::byte>,
                                cache::Stream&) override {
    throw std::logic_error("fake runner has no row component");
  }
  cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId, cache::Rows,
                               cache::Rows, std::span<const std::byte>,
                               cache::Stream&) override {
    throw std::logic_error("fake runner has no row component");
  }
  bool Validate(cache::Slot& slot,
                std::span<const cache::ComponentPosition> positions) override {
    auto& fake = static_cast<FakeTextSlot&>(slot);
    if (!fake.restoring || positions.size() != 1 ||
        positions.front() != Positions(fake).front())
      return false;
    fake.restoring = false;
    return true;
  }
  bool Invalidate(cache::Slot& slot) noexcept override {
    auto& fake = static_cast<FakeTextSlot&>(slot);
    if (fake.state.position)
      invalidated();
    fake.state = {};
    fake.restoring = false;
    fake.guard.AfterReset();
    return true;
  }
};

inline std::unique_ptr<ComponentCacheResources> FakeTextResources(
    std::unique_ptr<FakeTextAdapter> adapter) {
  auto resources = std::make_unique<ComponentCacheResources>();
  resources->adapter = std::move(adapter);
  resources->stream = [] {
    return std::make_unique<cache::testing::FakeStream>(true);
  };
  resources->staging = [](std::size_t n) {
    auto bytes = std::make_shared<std::vector<std::uint8_t>>(n);
    return cache::StagingAllocation{bytes, *bytes};
  };
  resources->copy_observed_rows = [](auto, auto, auto&) -> cache::Completion {
    throw std::logic_error("fake runner has no observed rows");
  };
  resources->warm_snapshot_arenas = false;
  resources->reassignment_snapshot_arena_bytes = 4096;
  return resources;
}
}  // namespace gufo::server::testing
#endif
