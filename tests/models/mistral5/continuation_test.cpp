// The Mistral 5 cache components (continuation.hpp) for the released
// params.json: kinds and sizes of every component with and without the MTP
// module, frontier positions and their validation, the metadata record, the
// prefix index's acceptance of the inventory, and the compatibility identity
// changing with everything that changes a session's state.

#include "src/models/mistral5/continuation.hpp"

#include <cstddef>
#include <vector>

#include "src/cache/ledger.hpp"
#include "src/cache/prefix_index.hpp"
#include "src/kernels/rocm/kv/cell.hpp"
#include "tests/models/mistral5/fixture.hpp"

namespace m5 = gufo::models::mistral5;
namespace cache = gufo::cache;
using m5::ContinuationPart;

namespace {

constexpr std::uint32_t kContext = 8192;

std::size_t Count(const m5::ContinuationLayout& layout, ContinuationPart part) {
  std::size_t n = 0;
  for (const auto& c : layout.Components())
    n += c.part == part;
  return n;
}

const m5::ContinuationComponent& First(const m5::ContinuationLayout& layout,
                                       ContinuationPart part) {
  for (const auto& c : layout.Components())
    if (c.part == part)
      return c;
  throw std::runtime_error("no such component");
}

void Components(const m5::Config& c) {
  std::size_t recurrent = 0, attention = 0;
  for (const auto& b : c.blocks)
    (b.kind.mixer.recurrent ? recurrent : attention) += 1;
  Check(recurrent > 0 && attention > 0, "the fixture has both mixers");

  const m5::ContinuationLayout plain(c, kContext, 0);
  Check(!plain.mtp(), "no MTP without owed rows");
  Check(plain.Components().size() == 2 + 2 * recurrent + 3 * attention,
        "component count without MTP");
  Check(Count(plain, ContinuationPart::kRecurrent) == recurrent &&
            Count(plain, ContinuationPart::kConvolution) == recurrent &&
            Count(plain, ContinuationPart::kKey) == attention &&
            Count(plain, ContinuationPart::kValue) == attention &&
            Count(plain, ContinuationPart::kIndexKeys) == attention &&
            Count(plain, ContinuationPart::kMtpKey) == 0 &&
            Count(plain, ContinuationPart::kOwedHidden) == 0,
        "one component of each kind per block");
  // Geometry of the released checkpoint: 24 GDP heads of 128 x 64 with three
  // Householder steps and kernel 4; one 256-wide K/V head; 128-wide indexer
  // keys; vocabulary 262144.
  const auto& logits = First(plain, ContinuationPart::kLogits).descriptor;
  Check(logits.kind == cache::ComponentKind::kPrivateState &&
            logits.state_bytes == std::size_t{262144} * 4,
        "logits: private F32 vocabulary row");
  Check(First(plain, ContinuationPart::kMetadata).descriptor.state_bytes == 16,
        "metadata header without MTP");
  const auto& state = First(plain, ContinuationPart::kRecurrent).descriptor;
  Check(state.kind == cache::ComponentKind::kPrivateState &&
            state.state_bytes == std::size_t{24} * 64 * 128 * 4 &&
            !state.row_bytes && !state.rows_per_chunk,
        "recurrent state: private FP32 24 x 64 x 128");
  const std::size_t channels = 24 * 128 * 4 + 24 * 3 * 64;
  Check(First(plain, ContinuationPart::kConvolution).descriptor.state_bytes ==
            3 * channels * 4,
        "convolution history: three rows of 16896 FP32 channels");
  for (const auto part : {ContinuationPart::kKey, ContinuationPart::kValue}) {
    const auto& d = First(plain, part).descriptor;
    Check(d.kind == cache::ComponentKind::kAppendRows && d.row_bytes == 512 &&
              d.rows_per_chunk == 256 && !d.state_bytes,
          "K/V: append rows of one FP16 head of 256");
  }
  const auto& index = First(plain, ContinuationPart::kIndexKeys).descriptor;
  Check(index.kind == cache::ComponentKind::kAppendRows &&
            index.row_bytes == 256 && index.rows_per_chunk == 256,
        "indexer keys: append rows of 128 FP16");
  // Per-block components name their block, in decoder order.
  unsigned last = 0;
  bool ordered = true;
  for (const auto& comp : plain.Components()) {
    if (comp.part == ContinuationPart::kLogits ||
        comp.part == ContinuationPart::kMetadata)
      continue;
    ordered = ordered && comp.layer >= last;
    last = comp.layer;
    const bool recurrent_part = comp.part == ContinuationPart::kRecurrent ||
                                comp.part == ContinuationPart::kConvolution;
    ordered =
        ordered && c.blocks[comp.layer].kind.mixer.recurrent == recurrent_part;
  }
  Check(ordered, "per-block components follow the blocks' mixers");

  const m5::ContinuationLayout mtp(c, kContext, 4);
  Check(mtp.mtp() && mtp.owed_rows() == 4, "MTP layout");
  Check(mtp.Components().size() == plain.Components().size() + 4,
        "MTP adds K, V, indexer keys and the owed hidden rows");
  Check(
      First(mtp, ContinuationPart::kMtpKey).descriptor.row_bytes == 512 &&
          First(mtp, ContinuationPart::kMtpValue).descriptor.row_bytes == 512 &&
          First(mtp, ContinuationPart::kMtpIndexKeys).descriptor.row_bytes ==
              256,
      "MTP rows: FP16 K/V head and 128-wide indexer keys");
  const auto& owed = First(mtp, ContinuationPart::kOwedHidden).descriptor;
  Check(owed.kind == cache::ComponentKind::kPrivateState &&
            owed.state_bytes == std::size_t{4} * 3072 * 4,
        "owed hidden rows: four F32 rows of 3072");
  Check(First(mtp, ContinuationPart::kMetadata).descriptor.state_bytes ==
            16 + 3 * 4,
        "metadata holds the owed entries' tokens");
  // Ids follow declaration order from one.
  bool ids = true;
  for (std::size_t i = 0; i < mtp.Components().size(); ++i)
    ids = ids && mtp.Components()[i].descriptor.id.value == i + 1;
  Check(ids, "component ids in declaration order");

  // The serving cache's prefix index accepts both inventories (it refused
  // the empty one).
  const m5::ContinuationLayout packed(c, kContext, 4, 4);
  for (const auto* layout : {&plain, &mtp, &packed}) {
    cache::ResourceLedger ledger({1 << 30, 1 << 30, 1 << 20, 0});
    cache::PrefixIndex index(ledger);
    std::vector<cache::ComponentDescriptor> descriptors;
    for (const auto& comp : layout->Components())
      descriptors.push_back(comp.descriptor);
    try {
      index.Register({1, 2, 3}, descriptors);
    } catch (const std::exception& e) {
      Check(false, std::string("prefix index registration: ") + e.what());
    }
  }

  Rejects([&] { (void)m5::ContinuationLayout(c, 0, 0); }, "geometry",
          "zero context");
  auto no_mtp = c;
  no_mtp.mtp.reset();
  Rejects([&] { (void)m5::ContinuationLayout(no_mtp, kContext, 4); },
          "geometry", "MTP rows without the module");
}

void Packed(const m5::Config& c) {
  Rejects([&] { (void)m5::ContinuationLayout(c, kContext, 0, 5); }, "geometry",
          "unsupported packed precision");
  const std::string sha(64, 'b');
  const auto identity = [&](int bits) {
    return m5::ContinuationIdentity(
        m5::ContinuationLayout(c, kContext, 4, bits),
        {.artifact_fingerprint = sha, .draft_tokens = 3});
  };
  for (const auto bits : {4, 6, 8}) {
    const m5::ContinuationLayout layout(c, kContext, 4, bits);
    for (const auto other : {0, 4, 6, 8})
      if (bits != other)
        Check(identity(bits) != identity(other),
              "KV storage isolates cache keys");
    const auto& groups =
        First(layout, ContinuationPart::kKvarnRecords).descriptor;
    const auto& tail =
        First(layout, ContinuationPart::kKvarnKeyTail).descriptor;
    Check(!Count(layout, ContinuationPart::kKey) &&
              !Count(layout, ContinuationPart::kValue) &&
              Count(layout, ContinuationPart::kKvarnRecords) ==
                  Count(layout, ContinuationPart::kIndexKeys),
          "packed trunk has no full FP16 shadow");
    // Two 128x256 code matrices and 1152 FP16 statistics.
    Check(groups.row_bytes == 2 * 128 * 256 * bits / 8 + 2304 &&
              groups.rows_per_chunk == 1,
          "one record per packed append row");
    for (const auto p : {1U, 127U, 128U, 129U, 255U, 256U, 257U, 2047U, 2048U,
                         2431U, 2432U, 2433U, 8191U, 8192U}) {
      const m5::ContinuationFrontier frontier{p, p - 1};
      auto pos = layout.Positions(frontier);
      auto& records = pos.at(groups.id.value - 1).valid_rows;
      Check(records == (p >= 128 ? p / 128 - 1 : 0),
            "only immutable groups in the prefix");
      Check(cache::PrivateStateBytes(tail, p) == (128 + p % 128) * 512,
            "only sink and partial group in private state");
      Check(layout.FrontierOf(pos) == frontier, "packed frontier round trip");
      ++records;
      Rejects([&] { (void)layout.FrontierOf(pos); }, "inconsistent",
              "torn packed record count");
    }
  }
  // Exercise both window rules, including a cell spanning the end of the
  // ring. No inactive row may enter the checkpoint.
  for (const auto window : {128U, 2048U})
    for (const auto p :
         {0U, 1U, 127U, 128U, 129U, 2247U, 2433U, 4095U, 8001U}) {
      std::vector<unsigned> payload(128 + p % window, ~0U);
      gufo::hip::attention::VisitKvarnTail(
          p, window, 1, [&](std::size_t out, std::size_t in, std::size_t n) {
            for (std::size_t i = 0; i < n; ++i)
              payload.at(out + i) = in + i;
          });
      for (unsigned i = 0; i < payload.size(); ++i) {
        const auto token = i < 128 ? i : p - p % window + i - 128;
        const auto expected = i < 128       ? (i < p ? i : ~0U)
                              : token < 128 ? ~0U
                                            : 128U + (token - 128U) % 2304U;
        Check(payload[i] == expected, "tail spans cover only live FP16 rows");
      }
    }
}

void Frontiers(const m5::Config& c) {
  const m5::ContinuationLayout plain(c, kContext, 0);
  const m5::ContinuationLayout mtp(c, kContext, 4);
  const auto positions = mtp.Positions({100, 97});
  bool rows = true;
  for (std::size_t i = 0; i < positions.size(); ++i) {
    const auto want = m5::IsMtpRows(mtp.Components()[i].part) ? 97 : 100;
    rows = rows && positions[i].valid_rows == cache::Rows(want) &&
           positions[i].id == mtp.Components()[i].descriptor.id;
  }
  Check(rows, "MTP rows stand at the entries done, the rest at the position");
  Check(mtp.FrontierOf(positions) == m5::ContinuationFrontier{100, 97},
        "frontier round trip");
  Check(plain.FrontierOf(plain.Positions({4096, 0})) ==
            m5::ContinuationFrontier{4096, 0},
        "frontier round trip without MTP");
  Check(mtp.Valid({0, 0}) && mtp.Valid({1, 0}) && mtp.Valid({100, 99}) &&
            mtp.Valid({kContext, kContext - 4}),
        "held MTP frontiers");
  Check(!mtp.Valid({100, 100}) && !mtp.Valid({100, 95}) &&
            !mtp.Valid({kContext + 1, kContext}) && !mtp.Valid({5, 6}),
        "an MTP frontier owes 1..owed_rows entries within the context");
  Check(plain.Valid({kContext, 0}) && !plain.Valid({5, 1}) &&
            !plain.Valid({kContext + 1, 0}),
        "frontiers without MTP");
  Rejects([&] { (void)mtp.Positions({100, 100}); }, "frontier",
          "positions of an invalid frontier");
  auto torn = positions;
  torn.back().valid_rows += 1;
  Rejects([&] { (void)mtp.FrontierOf(torn); }, "inconsistent",
          "a private component off the position");
  torn = positions;
  for (std::size_t i = 0; i < torn.size(); ++i)
    if (mtp.Components()[i].part == ContinuationPart::kMtpValue)
      torn[i].valid_rows = 98;
  Rejects([&] { (void)mtp.FrontierOf(torn); }, "inconsistent",
          "MTP rows at different entries");
  torn = positions;
  torn.pop_back();
  Rejects([&] { (void)mtp.FrontierOf(torn); }, "incomplete",
          "a missing component");
  Rejects([&] { (void)mtp.Component({0}); }, "component id", "id zero");
  Rejects(
      [&] {
        (void)mtp.Component(
            {static_cast<std::uint32_t>(mtp.Components().size() + 1)});
      },
      "component id", "id past the inventory");
}

void Metadata(const m5::Config& c) {
  const m5::ContinuationLayout mtp(c, kContext, 4);
  std::vector<std::byte> bytes(mtp.MetadataBytes());
  const m5::ContinuationMetadata record{{100, 97}, true, {11, 12}};
  mtp.EncodeMetadata(record, bytes);
  m5::ContinuationMetadata back;
  Check(mtp.DecodeMetadata(bytes, &back) && back.frontier == record.frontier &&
            back.logits && back.owed_tokens == record.owed_tokens,
        "metadata round trip");
  auto bad_token = bytes;
  std::fill_n(bad_token.begin() + 16, 4, std::byte{0xff});
  Check(!mtp.DecodeMetadata(bad_token, &back), "negative owed token");
  Rejects(
      [&] {
        mtp.EncodeMetadata(
            {{99, 97}, true, {static_cast<std::int32_t>(c.vocab)}}, bad_token);
      },
      "metadata", "owed token beyond the vocabulary");
  auto padded = bytes;
  padded.back() = std::byte{1};
  Check(!mtp.DecodeMetadata(padded, &back), "nonzero unused token slot");
  auto version = bytes;
  version[0] = std::byte{9};
  Check(!mtp.DecodeMetadata(version, &back), "another metadata version");
  auto frontier = bytes;
  frontier[8] = std::byte{100};  // entries done == position: owes none
  Check(!mtp.DecodeMetadata(frontier, &back), "an invalid frontier");
  Check(!mtp.DecodeMetadata(std::span(bytes).first(bytes.size() - 1), &back),
        "a short record");
  Rejects([&] { mtp.EncodeMetadata({{100, 97}, true, {11}}, bytes); },
          "metadata", "tokens other than the owed entries less one");
  const m5::ContinuationLayout plain(c, kContext, 0);
  std::vector<std::byte> small(plain.MetadataBytes());
  plain.EncodeMetadata({{50, 0}, false, {}}, small);
  Check(plain.DecodeMetadata(small, &back) &&
            back.frontier == m5::ContinuationFrontier{50, 0} && !back.logits,
        "metadata without MTP");
}

void Identity(const m5::Config& c) {
  const m5::ContinuationLayout plain(c, kContext, 0);
  const m5::ContinuationLayout mtp4(c, kContext, 4);
  const m5::ContinuationLayout mtp5(c, kContext, 5);
  const int process = 0, other = 0;
  const std::string sha(64, 'a'), sha2(64, 'b');
  const auto base = m5::ContinuationIdentity(
      plain, {.artifact_fingerprint = sha, .process_instance = &process});
  Check(base == m5::ContinuationIdentity(plain, {.artifact_fingerprint = sha,
                                                 .process_instance = &other}),
        "a durable identity does not name the process");
  Check(base != m5::ContinuationIdentity(plain, {.artifact_fingerprint = sha2}),
        "the checkpoint's files change the identity");
  Check(base != m5::ContinuationIdentity(
                    plain, {.artifact_fingerprint = sha,
                            .nibbles = gufo::quant::Mxfp4Nibbles::kHighEven}),
        "the MXFP4 nibble order changes the identity");
  const auto on = m5::ContinuationIdentity(
      mtp4, {.artifact_fingerprint = sha, .draft_tokens = 3});
  Check(base != on, "the MTP module changes the identity");
  Check(on != m5::ContinuationIdentity(
                  mtp5, {.artifact_fingerprint = sha, .draft_tokens = 4}),
        "the draft count (owed rows) changes the identity");
  const auto local = m5::ContinuationIdentity(
      plain, {.artifact_fingerprint = {}, .process_instance = &process});
  Check(local != m5::ContinuationIdentity(plain, {.artifact_fingerprint = {},
                                                  .process_instance = &other}),
        "a process-local identity names the loaded model");
  Check(local != base, "process-local and durable identities differ");
  Rejects([&] { (void)m5::ContinuationIdentity(plain, {}); }, "incomplete",
          "neither a fingerprint nor a process");
  Rejects(
      [&] {
        (void)m5::ContinuationIdentity(
            mtp4, {.artifact_fingerprint = sha, .draft_tokens = 4});
      },
      "draft tokens", "draft tokens other than the layout's");
  Rejects(
      [&] {
        (void)m5::ContinuationIdentity(
            plain, {.artifact_fingerprint = sha, .draft_tokens = 3});
      },
      "draft tokens", "draft tokens without MTP rows");
}

}  // namespace

int main() {
  try {
    const auto c = m5::Config::Parse(Fixture());
    Components(c);
    Packed(c);
    Frontiers(c);
    Metadata(c);
    Identity(c);
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
  if (failures)
    return 1;
  std::cout << "mistral5 continuation: ok\n";
  return 0;
}
