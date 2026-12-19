// Mistral 5 continuation through the cache adapter on the device: a prompt
// of two passes (a chunk and a remainder, so the checkpoint boundary is not
// chunk-aligned) is captured, restored into fresh slots and continued; the
// restored slots produce exactly the logits and tokens of straight runs of
// the same tokens. Forks: one checkpoint restored into two slots continues
// two different suffixes, each equal to its own straight run. A checkpoint
// taken after decoding (MTP: after a cycle's commit, owing entries) restores
// and decodes on identically. With and without the MTP module. Reads the
// checkpoint named by GUFO_MISTRAL5_MODEL and skips (77) without it. Runs
// on the GPU.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/mistral5/continuation_adapter.hpp"
#include "src/models/mistral5/mtp_cycle.hpp"

namespace m5 = gufo::models::mistral5;
namespace rt = gufo::models::mistral5::runtime;
namespace cache = gufo::cache;
namespace sampling = gufo::sampling;

namespace {

constexpr std::uint32_t kChunk = 512;
constexpr std::size_t kDecode = 24;

void Require(bool ok, const std::string& message) {
  if (!ok)
    throw std::runtime_error(message);
}

struct Guard final : cache::MutationGuard {
  cache::ComponentId watched{};
  cache::Rows first{}, end{};
  bool refuse{}, released{};

  void BeforeOverwrite(cache::ComponentId id, cache::Rows begin,
                       cache::Rows limit) override {
    if (id != watched)
      return;
    first = begin;
    end = limit;
    if (refuse)
      throw std::runtime_error("borrower still reading");
  }
  void BeforeRelease(cache::ComponentId id, cache::Rows begin,
                     cache::Rows limit) noexcept override {
    if (id == watched)
      released = begin == 0 && limit >= end;
  }
};

struct Checkpoint {
  std::vector<cache::ComponentPosition> positions;
  std::vector<std::vector<std::byte>> bytes;
};

void Wait(cache::Completion done) {
  Require(done.Wait() == cache::TransferResult::kSucceeded, "transfer failed");
}

std::unique_ptr<gufo::hip::TransferStream> Acquire(
    gufo::hip::TransferPool& pool) {
  auto stream = pool.TryAcquire();
  Require(bool(stream), "transfer streams exhausted");
  return stream;
}

/// Every component, rows in pieces of 97 and private state in two pieces
/// (the second first), so piece offsets are exercised.
Checkpoint Capture(m5::ContinuationAdapter& adapter, cache::Slot& slot,
                   gufo::hip::TransferPool& pool) {
  Checkpoint result{adapter.Positions(slot), {}};
  for (const auto& d : adapter.Components()) {
    const auto rows = result.positions[d.id.value - 1].valid_rows;
    if (d.kind == cache::ComponentKind::kAppendRows) {
      auto& bytes = result.bytes.emplace_back(rows * d.row_bytes);
      for (cache::Rows first = 0; first < rows;) {
        const auto end = std::min<cache::Rows>(rows, first + 97);
        auto stream = Acquire(pool);
        Wait(adapter.CopyRowsOut(
            slot, d.id, first, end,
            std::span(bytes).subspan(first * d.row_bytes,
                                     (end - first) * d.row_bytes),
            *stream));
        first = end;
      }
    } else {
      auto& bytes =
          result.bytes.emplace_back(cache::PrivateStateBytes(d, rows));
      const auto half = bytes.size() / 2 + 3;
      auto second = Acquire(pool);
      Wait(adapter.CapturePrivatePiece(
          slot, d.id, half, std::span(bytes).subspan(half), *second));
      auto first = Acquire(pool);
      Wait(adapter.CapturePrivatePiece(slot, d.id, 0,
                                       std::span(bytes).first(half), *first));
    }
  }
  return result;
}

void Restore(m5::ContinuationAdapter& adapter, cache::Slot& slot,
             const Checkpoint& checkpoint, gufo::hip::TransferPool& pool,
             const cache::Slot* lender = nullptr) {
  adapter.BeginRestore(slot, checkpoint.positions);
  Require(!slot.IsValid(), "a restoring slot reports itself valid");
  for (const auto& d : adapter.Components()) {
    const auto& bytes = checkpoint.bytes[d.id.value - 1];
    if (d.kind == cache::ComponentKind::kAppendRows) {
      const auto rows = checkpoint.positions[d.id.value - 1].valid_rows;
      // Pieces in reverse order.
      for (cache::Rows end = rows; end > 0;) {
        const auto first = end > 97 ? end - 97 : 0;
        auto stream = Acquire(pool);
        const auto data =
            lender ? adapter.BorrowRowsView(*lender, d.id, first, end)
                   : std::span(bytes).subspan(first * d.row_bytes,
                                              (end - first) * d.row_bytes);
        Require(data.size() == (end - first) * d.row_bytes,
                "missing append range");
        Wait(adapter.CopyRowsIn(slot, d.id, first, end, data, *stream));
        end = first;
      }
    } else {
      const auto half = bytes.size() / 3;
      auto first = Acquire(pool);
      Wait(adapter.LoadPrivatePiece(slot, d.id, half,
                                    std::span(bytes).subspan(half), *first));
      auto second = Acquire(pool);
      Wait(adapter.LoadPrivatePiece(slot, d.id, 0, std::span(bytes).first(half),
                                    *second));
    }
  }
  Require(adapter.Validate(slot, checkpoint.positions), "restore refused");
  Require(adapter.Positions(slot) == checkpoint.positions,
          "restored positions differ from the checkpoint's");
}

// A borrower can refuse an overwrite while the old frontier is intact.
// Release must still retire it, even on a reset inside the session.
void CheckLending(m5::ContinuationAdapter& adapter,
                  m5::ContinuationSlot& source, Guard& guard,
                  const Checkpoint& checkpoint, gufo::hip::TransferPool& pool) {
  const auto watch = [&](m5::ContinuationPart part) {
    for (const auto& c : adapter.layout().Components()) {
      if (c.part != part)
        continue;
      guard.watched = c.descriptor.id;
      guard.first = guard.end = 0;
      guard.released = false;
      return checkpoint.positions.at(guard.watched.value - 1).valid_rows;
    }
    throw std::runtime_error("missing append component");
  };
  const auto blocked = [&](auto action) {
    guard.refuse = true;
    bool denied = false;
    try {
      action();
    } catch (const std::runtime_error&) {
      denied = true;
    }
    guard.refuse = false;
    Require(denied, "overwrote borrowed rows");
  };
  if (adapter.layout().owed_rows()) {
    const auto n = watch(m5::ContinuationPart::kMtpKey);
    (void)adapter.BorrowRowsView(source, guard.watched, n - 1, n);
    blocked([&] { source.Execute().MtpRewind(n - 1); });
    Require(guard.first == n - 1 && guard.end == n &&
                source.Execute().mtp_position() == n,
            "unguarded MTP rewind");
  }
  const auto n =
      watch(adapter.layout().kvarn_bits() ? m5::ContinuationPart::kKvarnRecords
                                          : m5::ContinuationPart::kKey);
  bool refused = false;
  try {
    (void)adapter.BorrowRowsView(source, guard.watched, n, n + 1);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Require(refused, "lent an uncommitted row");
  auto peer = adapter.CreateSlot(guard);
  Restore(adapter, *peer, checkpoint, pool, &source);
  const auto copy = Capture(adapter, *peer, pool);
  for (const auto& d : adapter.Components())
    if (d.kind == cache::ComponentKind::kAppendRows)
      Require(copy.bytes[d.id.value - 1] == checkpoint.bytes[d.id.value - 1],
              "borrowed rows changed in device transfer");
  (void)adapter.BorrowRowsView(*peer, guard.watched, 0, n);
  blocked([&] { adapter.BeginRestore(*peer, checkpoint.positions); });
  Require(guard.first == 0 && guard.end == n &&
              adapter.Positions(*peer) == checkpoint.positions,
          "restore changed the guarded frontier");
  adapter.SlotOf(*peer).Execute().Reset();
  Require(guard.released, "direct reset bypassed guard");
  Restore(adapter, *peer, checkpoint, pool);
  (void)adapter.BorrowRowsView(*peer, guard.watched, 0, n);
  guard.released = false;
  peer.reset();
  Require(guard.released, "slot destruction bypassed guard");
  guard.watched = {};
}

/// Prompt passes of at most kChunk rows; the last one's logits in `logits`
/// unless `end` is false (a boundary between prompt passes: no logits).
void Prefill(m5::ContinuationSlot& slot, std::span<const std::int32_t> tokens,
             bool end = true) {
  auto& session = slot.Execute();
  const auto vocab = session.vocab();
  for (std::size_t first = 0; first < tokens.size(); first += kChunk) {
    const auto n = std::min<std::size_t>(kChunk, tokens.size() - first);
    const bool last = end && first + n == tokens.size();
    slot.logits.assign(last ? vocab : 0, 0.F);
    session.Forward(tokens.subspan(first, n),
                    {.logits = last ? slot.logits.data() : nullptr});
  }
}

/// What a continuation produced: its tokens and the logits after each step.
struct Run {
  std::vector<std::int32_t> tokens;
  std::vector<std::vector<float>> logits;
};

/// Greedy decoding of `count` tokens: one row per pass, or MTP cycles.
Run Decode(m5::ContinuationSlot& slot, std::size_t count,
           std::uint32_t drafts) {
  auto& session = slot.Execute();
  Run run;
  sampling::SamplerState sampler;
  m5::MtpMeasures measures;
  std::optional<m5::MtpChainState> chain;
  if (drafts)
    chain.emplace(drafts, gufo::core::speculative::WidthMode::kFixed, measures);
  while (run.tokens.size() < count) {
    if (!drafts) {
      const auto t = static_cast<std::int32_t>(sampler.Sample(slot.logits));
      sampler.Accept(static_cast<sampling::TokenId>(t));
      run.tokens.push_back(t);
      session.Advance(t, slot.logits);
    } else {
      auto working = sampler;
      const auto result =
          m5::RunMtpCycle(session, *chain, slot.logits, working,
                          {.max_tokens = count - run.tokens.size(), .eos = -1});
      sampler.CopyDrawStateFrom(working);
      for (const auto t : result.tokens) {
        sampler.Accept(static_cast<sampling::TokenId>(t));
        run.tokens.push_back(t);
      }
    }
    run.logits.push_back(slot.logits);
  }
  return run;
}

/// Exact equality, with the first difference named.
bool Same(const Run& got, const Run& want, const std::string& tag) {
  if (got.tokens != want.tokens) {
    std::cerr << tag << ": tokens differ\n";
    return false;
  }
  if (got.logits.size() != want.logits.size()) {
    std::cerr << tag << ": step counts differ\n";
    return false;
  }
  for (std::size_t s = 0; s < got.logits.size(); ++s)
    if (got.logits[s] != want.logits[s]) {
      float diff = 0;
      for (std::size_t i = 0; i < got.logits[s].size(); ++i)
        diff = std::max(diff, std::fabs(got.logits[s][i] - want.logits[s][i]));
      std::cerr << tag << ": logits of step " << s << " differ (max |diff| "
                << diff << ")\n";
      return false;
    }
  return true;
}

std::vector<std::int32_t> Tokens(std::size_t count, std::int32_t seed) {
  // BOS, then a fixed sentence repeated: ordinary text ids.
  static const std::int32_t kText[]{1091, 1268, 6106, 1307, 1278, 18779,
                                    1044, 1321, 1636, 2425, 1278, 9478,
                                    1307, 1278, 9106, 1046, 1785, 1349};
  std::vector<std::int32_t> out{1};
  for (std::size_t i = 0; out.size() < count; ++i)
    out.push_back(
        kText[(i + static_cast<std::size_t>(seed)) % std::size(kText)]);
  return out;
}

bool RunMode(const std::string& path, std::uint32_t drafts, int bits = 0) {
  rt::LoadOptions options;
  options.chunk_rows = kChunk;
  options.context = 4096;
  options.draft_tokens = drafts;
  options.kvarn_bits = bits;
  options.batch_sessions = 2;
  const auto model = rt::LoadDeviceModel(path, options);
  const auto layout = m5::LayoutOf(*model);
  m5::ContinuationAdapter adapter(
      model, m5::ContinuationIdentity(layout, {.artifact_fingerprint = {},
                                               .process_instance = model.get(),
                                               .nibbles = rt::NibblesOf(*model),
                                               .draft_tokens = drafts}));
  Require(adapter.GetCapabilities().continuation, "continuation capability");
  Guard guard;
  gufo::hip::TransferPool pool(8);
  const std::string tag =
      "drafts=" + std::to_string(drafts) + " kvarn=" + std::to_string(bits);
  const auto slot = [&] {
    return std::unique_ptr<m5::ContinuationSlot>(
        static_cast<m5::ContinuationSlot*>(
            adapter.CreateSlot(guard).release()));
  };
  // In packed modes the ring has wrapped, the indexer is
  // sparse and the next verification can straddle a group boundary.
  const auto prompt = Tokens(bits ? 2558 : 700, 0);
  {
    auto owner = slot();
    std::vector<float> output(owner->Execute().vocab());
    const std::int32_t token = 1;
    for (const auto& lane :
         {rt::Session::BatchRows{nullptr, {&token, 1}, output},
          rt::Session::BatchRows{&owner->Execute(), {}, output}}) {
      bool refused = false;
      try {
        rt::Session::ForwardBatch({&lane, 1});
      } catch (const std::invalid_argument&) {
        refused = true;
      }
      Require(refused && owner->Execute().position() == 0,
              "invalid single lane accepted");
    }
  }
  const auto suffix_a = Tokens(61, 3), suffix_b = Tokens(45, 7);
  const auto tail = [](const std::vector<std::int32_t>& suffix) {
    return std::span(suffix).subspan(1);
  };
  bool ok = true;

  // Straight runs: the prompt with each suffix as one token stream, cut at
  // the same pass ends the restored runs take.
  const auto straight = [&](const std::vector<std::int32_t>& suffix) {
    auto s = slot();
    Prefill(*s, prompt);
    Prefill(*s, tail(suffix));
    return Decode(*s, kDecode, drafts);
  };
  const auto want_a = straight(suffix_a), want_b = straight(suffix_b);
  // The executor is deterministic: a second straight run is identical.
  ok = Same(straight(suffix_a), want_a, tag + ", repeat") && ok;

  // Capture the prompt and continue the source slot itself.
  auto source = slot();
  Prefill(*source, prompt);
  const auto at_prompt = Capture(adapter, *source, pool);
  CheckLending(adapter, *source, guard, at_prompt, pool);
  const auto prompt_logits = source->logits;
  if (bits && drafts) {
    // The first two inputs would complete a record. Reject the second
    // and replace it with a different token after checkpointing the rewind.
    auto ar = slot(), verify = slot(), resumed = slot();
    Restore(adapter, *ar, at_prompt, pool);
    Restore(adapter, *verify, at_prompt, pool);
    const std::int32_t sample[]{1091, 1268, 6106, 1307};
    auto& v = verify->Execute();
    std::vector<float> rows(std::size(sample) * v.vocab());
    // A dense one-row lane on its own stream leads a sparse four-row
    // verification across the group boundary. Its target and next draft
    // must agree with an isolated session, including after the rejection.
    auto peer = slot(), isolated = slot();
    const auto short_prompt = Tokens(127, 5);
    Prefill(*peer, short_prompt);
    Prefill(*isolated, short_prompt);
    const std::int32_t other[]{9106};
    const rt::Session::BatchRows lanes[]{
        {&peer->Execute(), other, peer->logits}, {&v, sample, rows, true}};
    rt::Session::ForwardBatch(lanes);
    v.Commit(1);
    isolated->Execute().Advance(other[0], isolated->logits);
    const auto greedy = [](const auto& logits) {
      return std::max_element(logits.begin(), logits.end()) - logits.begin();
    };
    Require(greedy(peer->logits) == greedy(isolated->logits),
            "batched peer did not match isolated decode");
    std::vector<float> mixed_draft(v.draft_rows()), solo_draft(v.draft_rows());
    peer->Execute().Draft(1278, mixed_draft);
    isolated->Execute().Draft(1278, solo_draft);
    Require(greedy(mixed_draft) == greedy(solo_draft),
            "batched peer did not match isolated draft");
    verify->logits.assign(rows.begin(), rows.begin() + v.vocab());
    Require(v.position() == 2559, "commit did not rewind the record");
    Restore(adapter, *resumed, Capture(adapter, *verify, pool), pool);
    ar->Execute().Advance(sample[0], ar->logits);
    for (const auto token : {1278, 1044, 1321}) {
      for (auto* lane : {ar.get(), verify.get(), resumed.get()})
        lane->Execute().Advance(token, lane->logits);
      Require(verify->logits == resumed->logits,
              "rejected group affected restored logits");
      Require(greedy(verify->logits) == greedy(ar->logits),
              "rejected group changed greedy output");
    }
    ok = Same(Decode(*verify, kDecode, 0), Decode(*resumed, kDecode, 0),
              tag + ", overwritten record") &&
         ok;
  }
  Prefill(*source, tail(suffix_a));
  ok = Same(Decode(*source, kDecode, drafts), want_a, tag + ", source") && ok;

  // Fork: one checkpoint into two fresh slots, two suffixes.
  auto fork_a = slot(), fork_b = slot();
  Restore(adapter, *fork_a, at_prompt, pool);
  // The lender has since advanced through a different suffix and decoded.
  // Its original complete rows must still describe the prompt.
  Restore(adapter, *fork_b, at_prompt, pool, source.get());
  Require(fork_a->logits == prompt_logits,
          tag + ": restored prompt logits differ");
  Prefill(*fork_b, tail(suffix_b));
  Prefill(*fork_a, tail(suffix_a));
  ok = Same(Decode(*fork_a, kDecode, drafts), want_a, tag + ", fork a") && ok;
  ok = Same(Decode(*fork_b, kDecode, drafts), want_b, tag + ", fork b") && ok;

  // A boundary between prompt passes (512): no logits, one owed entry that
  // the next prompt pass catches up.
  auto partial = slot();
  Prefill(*partial, std::span(prompt).first(kChunk), false);
  const auto at_chunk = Capture(adapter, *partial, pool);
  auto from_chunk = slot();
  Restore(adapter, *from_chunk, at_chunk, pool);
  Require(from_chunk->logits.empty(),
          tag + ": a mid-prompt boundary restored logits");
  Prefill(*from_chunk, std::span(prompt).subspan(kChunk));
  Prefill(*from_chunk, tail(suffix_a));
  ok = Same(Decode(*from_chunk, kDecode, drafts), want_a,
            tag + ", from a mid-prompt boundary") &&
       ok;

  // A whole-prompt hit decodes straight from the restored logits.
  auto whole = slot();
  Restore(adapter, *whole, at_prompt, pool);
  auto direct = slot();
  Prefill(*direct, prompt);
  ok = Same(Decode(*whole, kDecode, drafts), Decode(*direct, kDecode, drafts),
            tag + ", whole prompt") &&
       ok;

  // A checkpoint after decoding (with MTP: after a commit, owing entries).
  auto decoding = slot();
  Prefill(*decoding, prompt);
  Prefill(*decoding, tail(suffix_a));
  (void)Decode(*decoding, 5, drafts);
  // With MTP, decode on until a cycle commits drafts: the checkpoint then
  // owes several entries (their tokens ride in the metadata).
  for (int tries = 0; drafts && tries < 16; ++tries) {
    const auto& s = decoding->Execute();
    if (s.position() - s.mtp_position() > 1)
      break;
    (void)Decode(*decoding, 4, drafts);
  }
  if (drafts) {
    const auto& s = decoding->Execute();
    Require(s.position() - s.mtp_position() > 1,
            tag + ": no cycle committed drafts");
  }
  const auto at_decode = Capture(adapter, *decoding, pool);
  auto resumed = slot();
  Restore(adapter, *resumed, at_decode, pool);
  ok = Same(Decode(*resumed, kDecode, drafts),
            Decode(*decoding, kDecode, drafts), tag + ", after decoding") &&
       ok;

  // A torn checkpoint is refused and leaves the slot to be invalidated.
  auto torn = at_prompt;
  torn.bytes[1][0] = std::byte{0x7f};  // metadata version
  auto refused = slot();
  Restore(adapter, *refused, at_prompt, pool);  // a valid restore first
  try {
    Restore(adapter, *refused, torn, pool);
    std::cerr << tag << ": a torn checkpoint was restored\n";
    ok = false;
  } catch (const std::runtime_error&) {
    Require(adapter.Invalidate(*refused), "invalidate after a refusal");
    Require(refused->Execute().position() == 0, "invalidated slot not empty");
  }
  if (ok)
    std::cout << "mistral5 continuation (" << tag << "): ok\n";
  return ok;
}

}  // namespace

int main() {
  const char* path = std::getenv("GUFO_MISTRAL5_MODEL");
  if (!path || !*path) {
    std::cout << "mistral5 continuation: skip (GUFO_MISTRAL5_MODEL unset)\n";
    return 77;
  }
  try {
    bool ok = RunMode(path, 0);
    ok = RunMode(path, 3) && ok;
    ok = RunMode(path, 3, 4) && ok;
    ok = RunMode(path, 0, 6) && ok;
    ok = RunMode(path, 3, 8) && ok;
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << "mistral5 continuation: " << e.what() << '\n';
    return 1;
  }
}
