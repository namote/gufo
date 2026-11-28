// The server accepts the Inkling 2 Mini runner's descriptor: with a disk
// cache (persistence), the pool validates it (snapshot and fork through the
// component cache), and a request prefills, decodes and publishes a disk
// checkpoint through a component-cache fake shaped by that descriptor.
#include "src/models/inkling2/descriptor.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/cli/serve/component_text_cache.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "tests/cache/fake_adapter.hpp"
#include "tests/support/temporary_directory.hpp"

using namespace gufo;
using namespace gufo::server;
using gufo::cache::testing::FakeAdapter;
using gufo::cache::testing::FakeStream;

namespace {

int g_failed = 0;
#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failed;                                                          \
    }                                                                      \
  } while (0)

struct State final : TextRunnerState {
  FakeAdapter& adapter;
  cache::Slot& slot;
  State(FakeAdapter& a, cache::Slot& s) : adapter(a), slot(s) {}
  void Invalidate() noexcept override { (void)adapter.Invalidate(slot); }
};

/// A component runner whose descriptor is Inkling's, with persistence.
class Runner final : public TextModelRunner {
public:
  mutable FakeAdapter* adapter{};
  TextRunnerDescriptor Descriptor() const override {
    auto d = models::inkling2::Inkling2Descriptor(4096, false, 8, {'i', 'd'});
    // The fake has no in-pass captures.
    d.capabilities.in_pass_checkpoint = false;
    return d;
  }
  TextRunnerResourceClaim ResourceClaim() const override {
    return {.state_capacity_bytes = 1ULL << 30,
            .per_request_state_bytes = 256,
            .retained_snapshot_capacity_bytes = 1ULL << 22};
  }
  std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{TextExecutionPlanKind::kSerial, 1}};
  }
  std::vector<TextRunnerToken> Tokenize(std::string_view) const override {
    return {1};
  }
  std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest&) const override {
    return std::vector<TextRunnerToken>{1};
  }
  std::string Decode(std::span<const TextRunnerToken>) const override {
    return "";
  }
  std::unique_ptr<TextRunnerState> CreateState() const override {
    throw std::logic_error("component runner");
  }
  bool UsesComponentCache() const override { return true; }
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger&) const override {
    auto r = std::make_unique<ComponentCacheResources>();
    r->adapter = std::make_unique<FakeAdapter>(4);
    adapter = dynamic_cast<FakeAdapter*>(r->adapter.get());
    adapter->SetStableAppends(true);
    r->stream = []() -> std::unique_ptr<cache::Stream> {
      return std::make_unique<FakeStream>(true);
    };
    r->transfer_batch_size = 4;
    r->staging = [](std::size_t size) {
      auto data = std::make_shared<std::vector<std::uint8_t>>(size);
      return cache::StagingAllocation{data, *data};
    };
    r->reassignment_snapshot_arena_bytes = 64 << 10;
    r->copy_observed_rows = [](auto source, auto destination,
                               cache::Stream& stream) {
      return dynamic_cast<FakeStream&>(stream).Submit([source, destination] {
        std::memcpy(destination.data(), source.data(), destination.size());
        return cache::TransferResult::kSucceeded;
      });
    };
    return r;
  }
  std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& a, cache::Slot& slot) const override {
    return std::make_unique<State>(dynamic_cast<FakeAdapter&>(a), slot);
  }
  void ReconcileComponentState(TextRunnerState&, std::size_t) const override {}
  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset,
                          std::size_t budget) const override {
    auto& s = dynamic_cast<State&>(state);
    const auto count = std::min(budget, prompt.size() - offset);
    s.adapter.Append(s.slot, prompt.subspan(offset, count),
                     prompt.subspan(offset, count));
    return {count, offset + count == prompt.size()};
  }
  TextDecodeSelection SelectNext(TextRunnerState& state,
                                 sampling::SamplerState&) const override {
    auto& s = dynamic_cast<State&>(state);
    return {.token = static_cast<TextRunnerToken>(
                s.adapter.RecurrentHash(s.slot) % 1000),
            .piece = "x"};
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = dynamic_cast<State&>(state);
    s.adapter.Append(s.slot, {&token, 1}, {&token, 1});
  }
  std::size_t CheckpointPosition(const TextRunnerState& state) const override {
    const auto& s = dynamic_cast<const State&>(state);
    return s.adapter.Positions(s.slot).front().valid_rows;
  }
};

void DescriptorShape() {
  const auto d = models::inkling2::Inkling2Descriptor(262144, false, 8, {});
  CHECK(d.capabilities.snapshot && d.capabilities.fork);
  CHECK(d.capabilities.partial_prefill_retention);
  CHECK(d.capabilities.in_pass_checkpoint);
  CHECK(!d.persistence.has_value());
  const auto p = models::inkling2::Inkling2Descriptor(262144, true, 8, {1});
  CHECK(p.persistence.has_value() && p.persistence->payload_version == 1);
  CHECK(p.capabilities.multi_token_decode);
}

void PoolValidatesWithPersistence() {
  const TemporaryDirectory temp("gufo-inkling2-descriptor");
  auto runner = std::make_shared<Runner>();
  try {
    TextRunnerPool pool(
        runner, 2,
        TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                   .capacity_bytes = 1 << 22,
                                   .min_checkpoint_step_tokens = 1});
    std::vector<TextRunnerToken> prompt(40);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto request =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true);
    while (!request.prefill_complete())
      (void)request.Prefill(8);
    (void)request.SelectNext();
    request.Advance();
    request.Invalidate();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: pool refused the descriptor: %s\n", e.what());
    ++g_failed;
  }
}

}  // namespace

int main() {
  DescriptorShape();
  PoolValidatesWithPersistence();
  std::puts(g_failed == 0 ? "inkling2 descriptor test: OK"
                          : "inkling2 descriptor test: FAILED");
  return g_failed == 0 ? 0 : 1;
}
