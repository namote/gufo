// Session snapshots: the pinned snapshot allocator and registry,
// prefill checkpoints, and the saved-session format (save and restore).

#include "src/models/qwen4exp/continuation_layout.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace {

// Row limits in the snapshot lineage and borrowed-region registry.
constexpr unsigned SnapshotAxis(bool draft, bool pooled) {
  return (pooled ? 2u : 0u) + (draft ? 1u : 0u);
}

}  // namespace

std::shared_ptr<hip::SnapshotAllocator> Executor::GetSnapshotAllocator() const {
  return runtime_.SnapshotMemory(
      [&] { return DeferredScratchBytes() + kSnapshotDeviceSlackBytes; },
      kSnapshotSpareBlocks);
}

void Session::PreserveSnapshots(std::uint32_t position,
                                std::uint32_t mtp_position) const {
  if (!frontier_.registry)
    return;
  const auto ratio = owner_->config().compress_ratio;
  frontier_.Preserve({position, mtp_position,
                      std::min(blocks_, position / ratio),
                      std::min(mtp_.blocks, mtp_position / ratio)});
}

PrefillCheckpoint::~PrefillCheckpoint() {
  if (!state)
    return;
  source->frontier_.Include(state->frontier_.held);
  // The view owns no cache allocations. Its borrowed rows belong to source.
  state->frontier_.registry.reset();
}

std::uint32_t Executor::PrefillCheckpointTail() const noexcept {
  return kVecBatch + std::max<std::uint32_t>(1, config().compress_ratio) - 1;
}

std::unique_ptr<PrefillCheckpoint> Executor::MakePrefillCheckpoint(
    Session& source, std::span<const std::int32_t> tokens, std::uint32_t prefix,
    std::string* error_msg) {
  if (source.kvarn_ || source.kv_pool_) {
    AssignError(error_msg,
                "KVarN or shared KV sessions take no in-pass checkpoints");
    return nullptr;
  }
  if (source.owner_ != this || prefix == 0 || prefix > tokens.size() ||
      tokens.size() - prefix > PrefillCheckpointTail() ||
      !source.VisionLayout().images.empty()) {
    AssignError(error_msg, "prefill checkpoint must be in the text tail");
    return nullptr;
  }
  const auto& c = config();
  auto checkpoint = std::make_unique<PrefillCheckpoint>();
  checkpoint->source = &source;
  checkpoint->tokens = prefix;
  checkpoint->hidden_rows =
      source.mtp_enabled_ ? std::min(prefix, options_.max_speculative) : 0;
  checkpoint->logits.resize(c.vocab_size);
  checkpoint->state.reset(new Session);
  auto& view = *checkpoint->state;
  view.owner_ = this;
  view.max_context_ = source.max_context_;
  view.index_capacity_ = source.index_capacity_;
  view.position_ = source.position_ + prefix;
  view.mtp_enabled_ = source.mtp_enabled_;
  view.state_format_ = source.state_format_;
  view.abliteration_ = source.abliteration_;
  view.abliteration_table_ = source.abliteration_table_;
  view.abliteration_device_ = source.abliteration_device_;
  view.abliteration_sites_ = source.abliteration_sites_;
  view.abliteration_add_sites_ = source.abliteration_add_sites_;
  view.abliteration_add_first_ = source.abliteration_add_first_;
  view.lora_ = source.lora_;
  view.body_terms_ = source.body_terms_;
  view.head_terms_ = source.head_terms_;
  view.lora_words_ = source.lora_words_;
  view.attention_ = source.attention_;
  view.linear_.resize(source.linear_.size());
  view.blocks_ = PooledBlocksAt(c, view.position_, source.blocks_).after;
  view.mtp_ = source.mtp_;
  if (source.mtp_enabled_) {
    view.mtp_.position = view.position_ - 1;
    view.mtp_.blocks =
        PooledBlocksAt(c, view.mtp_.position, source.mtp_.blocks).after;
    if (prefix > 1)
      view.mtp_.residual_valid = false;
  }
  view.ngram_ = source.ngram_;
  std::vector<std::uint32_t> rows(std::size_t{prefix} * c.ple_heads);
  if (c.ple_layer >= 0)
    HashNgramRows(c, view.ngram_, tokens.first(prefix), rows);
  source.frontier_.Open([&] { return GetSnapshotAllocator(); },
                        kSnapshotReuseBytes);
  view.frontier_.registry = source.frontier_.registry;
  view.frontier_.lineage = source.frontier_.lineage;
  if (!checkpoint_storage_) {
    const auto hidden =
        has_mtp() ? std::size_t{options_.max_speculative} * c.HcDim() : 0;
    checkpoint_storage_ = source.frontier_.registry->allocator->Allocate(
        PlaceHistory(1).bytes + hidden * sizeof(float));
  }
  const auto history = PlaceHistory(1, checkpoint_storage_.get());
  for (auto il : c.Decoder().StateLayers(true)) {
    const auto index = c.Decoder().RecurrentBefore(il);
    view.linear_[il].conv_state =
        history.conv + index * c.ConvHistoryElements();
    view.linear_[il].state = history.states + index * GdnStateBytes();
  }
  view.ple_history_ = history.ple;
  if (source.mtp_enabled_)
    view.mtp_.target_hidden =
        reinterpret_cast<float*>(history.states + history.bytes);
  return checkpoint;
}

/// Saved-session magics by trunk K/V format (KVarN width, 0 for FP16 K/V)
/// and recurrent-state format. KVarN payloads hold records and FP16 sink and
/// tail rows in place of the trunk layers' FP16 K/V; FP16 recurrent state
/// (GdnStateFormat::kFp16) has 'H' for 'A' at [5] and two bytes per state
/// element. FP32-state payloads keep the magics, header and bytes they had
/// before the state format existed. The KVarN width is not in
/// SnapshotPayloadVersion (engine.hpp): disk persistence keys on the adapter
/// identity, which carries KvarnBits (continuation_adapter.cpp).
namespace {

struct SnapshotMagic {
  int kvarn_bits;
  bool half_state;
  std::array<char, 8> magic;
};
constexpr std::array<SnapshotMagic, 8> kSnapshotMagics{{
    {0, false, {'Q', 'F', 'N', 'S', 'N', 'A', 'P', '6'}},
    {4, false, {'Q', 'F', 'N', 'S', 'N', 'A', 'P', 'K'}},
    {6, false, {'Q', 'F', 'N', 'S', 'N', 'A', 'K', '6'}},
    {8, false, {'Q', 'F', 'N', 'S', 'N', 'A', 'K', '8'}},
    {0, true, {'Q', 'F', 'N', 'S', 'N', 'H', 'P', '6'}},
    {4, true, {'Q', 'F', 'N', 'S', 'N', 'H', 'P', 'K'}},
    {6, true, {'Q', 'F', 'N', 'S', 'N', 'H', 'K', '6'}},
    {8, true, {'Q', 'F', 'N', 'S', 'N', 'H', 'K', '8'}},
}};
/// The KVarN width a payload's magic records (0: FP16 K/V or unknown).
constexpr auto SnapshotWidthTag(unsigned width) {
  // The original 8-channel lane vector keeps its on-disk magic.
  return width == hip::KvarnTileWidth(8)
             ? 'N'
             : static_cast<char>('0' + width / hip::KvarnTileWidth(1));
}
constexpr int SnapshotKvarnBits(std::array<char, 8> magic) {
  // SameGeometry has already compared the tag against the resident model.
  magic[2] = 'N';
  for (const auto& entry : kSnapshotMagics)
    if (entry.magic == magic)
      return entry.kvarn_bits;
  return 0;
}

}  // namespace

/// Fixed header ahead of the section bytes. It carries every geometry
/// value the section sizes derive from, so a payload of another artifact
/// or executor configuration is rejected before anything is copied.
struct SnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t num_layers;
  std::uint32_t full_attention_interval;
  std::uint32_t conv_elems;
  std::uint32_t state_elems;
  std::uint32_t kv_row;
  std::uint32_t indexer_head_dim;
  std::uint32_t compress_ratio;
  std::uint32_t hc_dim;
  std::uint32_t ple_elems;
  std::uint32_t has_mtp;
  std::uint32_t position;
  std::uint32_t blocks;
  std::uint32_t mtp_position;
  std::uint32_t mtp_blocks;
  std::uint32_t mtp_residual_valid;
  std::uint32_t hidden_rows;
  std::uint32_t image_count;
  // Rotated K depends on the rope scaling at every position.
  float rope_factor;
  std::uint32_t rope_original_context;
  float rope_beta_fast;
  float rope_beta_slow;
  std::array<std::int32_t, Config::kMaxPleNgram - 1> ngram_prev;
  std::uint64_t payload_bytes;
};
static_assert(std::is_trivially_copyable_v<SnapshotHeader>);
// The four rope fields must not push payload_bytes off its 8-byte alignment.
// The FP32 header is unchanged from payload version 19.
static_assert(offsetof(SnapshotHeader, payload_bytes) == 104);
static_assert(sizeof(SnapshotHeader) == 112);

/// Bytes per recurrent state element the header's magic records.
constexpr std::uint64_t SnapshotStateElementBytes(const SnapshotHeader& h) {
  return h.magic[5] == 'H' ? 2 : 4;
}

namespace {

SnapshotHeader MakeSnapshotHeader(const Config& c, bool has_mtp,
                                  const Session& session) {
  SnapshotHeader h{};
  const int bits = session.kvarn() ? session.kvarn_bits() : 0;
  const bool half = session.state_format() == GdnStateFormat::kFp16;
  const auto entry =
      std::ranges::find_if(kSnapshotMagics, [&](const SnapshotMagic& m) {
        return m.kvarn_bits == bits && m.half_state == half;
      });
  if ((session.kvarn() && bits == 0) || entry == kSnapshotMagics.end())
    throw std::invalid_argument("unsupported KVarN snapshot width");
  h.magic = entry->magic;
  h.magic[2] = SnapshotWidthTag(c.head_dim);
  h.num_layers = c.num_layers;
  h.full_attention_interval = c.full_attention_interval;
  h.conv_elems = c.ConvHistoryElements();
  h.state_elems = c.StateElements();
  h.kv_row = c.AttentionKvDim();
  h.indexer_head_dim = c.indexer_head_dim;
  h.compress_ratio = c.compress_ratio;
  h.hc_dim = c.HcDim();
  h.ple_elems = c.PleHistoryElements();
  h.has_mtp = has_mtp ? 1 : 0;
  h.position = session.position();
  h.image_count = std::ranges::count_if(
      session.VisionLayout().images,
      [&](const auto& image) { return image.offset < h.position; });
  // Disabled scaling has one disk-cache identity ("absolute-v1" from
  // RopePositionPolicy) regardless of whatever original_context/beta the
  // config happens to carry, so the header must normalize to the same
  // defaults rather than echo them raw (else two "off" configs that differ
  // only in those unused fields would collide on identity but disagree on
  // SameGeometry, and neither could restore the other's snapshot).
  const RopeScaling rope = NormalizedRopeScaling(c.rope_scaling);
  h.rope_factor = rope.factor;
  h.rope_original_context = rope.original_context;
  h.rope_beta_fast = rope.beta_fast;
  h.rope_beta_slow = rope.beta_slow;
  return h;
}

/// Whether `h` describes this executor's geometry (positions aside).
bool SameGeometry(const SnapshotHeader& h, const SnapshotHeader& mine) {
  return h.magic == mine.magic && h.num_layers == mine.num_layers &&
         h.full_attention_interval == mine.full_attention_interval &&
         h.conv_elems == mine.conv_elems && h.state_elems == mine.state_elems &&
         h.kv_row == mine.kv_row &&
         h.indexer_head_dim == mine.indexer_head_dim &&
         h.compress_ratio == mine.compress_ratio && h.hc_dim == mine.hc_dim &&
         h.ple_elems == mine.ple_elems && h.has_mtp == mine.has_mtp &&
         h.rope_factor == mine.rope_factor &&
         h.rope_original_context == mine.rope_original_context &&
         h.rope_beta_fast == mine.rope_beta_fast &&
         h.rope_beta_slow == mine.rope_beta_slow;
}

/// End of the payload's leading state regions (WalkSnapshot's first two
/// loops): every linear layer's convolution and recurrent state, then the
/// PLE history. Their size does not depend on the position.
std::uint64_t SnapshotStateEnd(const SnapshotHeader& h) {
  const auto layers = families::decoder::IntervalLayers(
      h.num_layers, h.full_attention_interval,
      families::decoder::FeedForward::Experts);
  const auto linear = layers.RecurrentBefore(h.num_layers);
  return sizeof(SnapshotHeader) +
         linear *
             (std::uint64_t{h.conv_elems} * sizeof(float) +
              std::uint64_t{h.state_elems} * SnapshotStateElementBytes(h)) +
         std::uint64_t{h.ple_elems} * sizeof(float);
}

}  // namespace

void* Session::SlotData(ContinuationPart part, unsigned layer) const {
  using enum ContinuationPart;
  switch (part) {
    case kConvolution:
      return linear_[layer].conv_state;
    case kRecurrent:
      return linear_[layer].state;
    case kPleHistory:
      return ple_history_;
    case kKey:
      return attention_[layer].k_cache;
    case kValue:
      return attention_[layer].v_cache;
    case kKvarnRecords:
      return attention_[layer].kvarn_records;
    case kKvarnKeyTail:
      return attention_[layer].kvarn_k;
    case kKvarnValueTail:
      return attention_[layer].kvarn_v;
    case kPooledKeys:
      return attention_[layer].block_k;
    case kRawKeys:
      return attention_[layer].index_k;
    case kDraftKey:
      return mtp_.k_cache;
    case kDraftValue:
      return mtp_.v_cache;
    case kDraftPooledKeys:
      return mtp_.block_k;
    case kDraftRawKeys:
      return mtp_.index_k;
    case kDraftResidual:
      return mtp_.h;
    case kKeptHidden:
      return mtp_.target_hidden;
    default:
      throw std::invalid_argument("component has no device state");
  }
}

struct Executor::SnapshotSlots {
  const Config& config;
  const SnapshotHeader& h;
  const Session* session;
  const RegionVisitor& visit;
  std::uint64_t offset = sizeof(SnapshotHeader);
  /// Collects the draft model's own regions (its indexer, K/V and residual),
  /// when set.
  std::vector<SnapshotRange>* draft_ranges = nullptr;
  bool in_draft = false;

  bool Region(void* device, std::uint64_t bytes, const char* what,
              std::uint64_t row_bytes = 0, bool draft = false,
              bool pooled = false) {
    if (bytes != 0 &&
        !visit(device, offset, bytes, what, row_bytes, draft, pooled)) {
      return false;
    }
    if (bytes != 0 && in_draft && draft_ranges != nullptr)
      draft_ranges->push_back({offset, bytes});
    offset += bytes;
    return true;
  }

  bool Slot(ContinuationPart part, unsigned layer, std::uint64_t bytes,
            const char* name, std::uint64_t width = 0) {
    return Region(session ? session->SlotData(part, layer) : nullptr, bytes,
                  name, width, IsDraftPart(part), IsPoolPart(part));
  }
  bool Recurrent(const core::plan::BoundLaunch& op) {
    const auto layer = op.reads.back().index;
    return Slot(ContinuationPart::kConvolution, layer,
                std::uint64_t{h.conv_elems} * sizeof(float), "conv state") &&
           Slot(ContinuationPart::kRecurrent, layer,
                std::uint64_t{h.state_elems} * SnapshotStateElementBytes(h),
                "recurrent state");
  }
  bool Ple() {
    return Slot(ContinuationPart::kPleHistory, 0,
                std::uint64_t{h.ple_elems} * sizeof(float), "PLE history");
  }
  bool Index(unsigned layer, std::uint32_t position, std::uint32_t blocks,
             bool draft) {
    const auto begin = blocks * h.compress_ratio, rows = position - begin;
    if (session) {
      auto* keys = static_cast<float*>(session->SlotData(
          draft ? ContinuationPart::kDraftRawKeys : ContinuationPart::kRawKeys,
          layer));
      if (!session->VisitIndexRows(
              keys, begin, rows, h.indexer_head_dim,
              [&](void* device, std::size_t offset, std::size_t bytes) {
                return Region(device, bytes,
                              offset ? "indexer wrap" : "indexer tail");
              }))
        return false;
    } else if (!Region(nullptr,
                       std::uint64_t{rows} * h.indexer_head_dim * sizeof(float),
                       "indexer keys"))
      return false;
    const auto width = std::uint64_t{h.indexer_head_dim} * sizeof(__half);
    return Slot(draft ? ContinuationPart::kDraftPooledKeys
                      : ContinuationPart::kPooledKeys,
                layer, blocks * width, "pooled block keys", width);
  }

  bool Attention(const core::plan::BoundLaunch& op) {
    const auto* at =
        session ? &session->attention_[op.reads.back().index] : nullptr;
    const std::uint64_t kv_bytes =
        std::uint64_t{h.position} * h.kv_row * sizeof(__half);
    if (const int bits = SnapshotKvarnBits(h.magic)) {
      // The sink, the records of every group before the position's group
      // floor (the KV slot commits them quantized) and the FP16 tail rows
      // after it, all copied when captured: a rewind can requantize a
      // group and the ring is rewritten. Records lie in group order in
      // the session's private span (identity block table).
      const std::uint32_t base = std::max(
          hip::kKvarnSinkTokens,
          h.position >> hip::kKvarnGroupShift << hip::kKvarnGroupShift);
      const std::uint64_t row = std::uint64_t{h.kv_row} * sizeof(__half);
      const std::uint64_t sink =
          std::min(h.position, hip::kKvarnSinkTokens) * row;
      const std::uint64_t record =
          std::uint64_t{config.num_kv_heads} *
          hip::KvarnRecord(bits, hip::KvarnValueOrder::kTokenMajor, bits,
                           config.head_dim)
              .bytes;
      const std::uint64_t records =
          std::uint64_t{(base >> hip::kKvarnGroupShift) - 1} * record;
      // The ring rows of the position's cell (KvarnSource), in at most
      // two runs where the ring wraps.
      const std::uint32_t held = KvarnHeldStart(h.position);
      const std::uint32_t tail_rows = h.position > held ? h.position - held : 0;
      const std::uint32_t first_rows =
          std::min(tail_rows, kKvarnPlaneTokens - KvarnPlaneRow(held));
      const std::size_t tail_row = std::size_t{KvarnPlaneRow(held)} * h.kv_row;
      const std::size_t wrap_row =
          std::size_t{hip::kKvarnSinkTokens} * h.kv_row;
      const std::uint64_t first_tail = std::uint64_t{first_rows} * row;
      const std::uint64_t wrapped_tail =
          std::uint64_t{tail_rows - first_rows} * row;
      if (!Region(at != nullptr ? at->kvarn_k : nullptr, sink,
                  "KVarN K sink") ||
          !Region(at != nullptr ? at->kvarn_v : nullptr, sink,
                  "KVarN V sink") ||
          !Region(at != nullptr ? at->kvarn_records + record : nullptr, records,
                  "KVarN records") ||
          !Region(at != nullptr ? at->kvarn_k + tail_row : nullptr, first_tail,
                  "KVarN K tail") ||
          !Region(at != nullptr ? at->kvarn_v + tail_row : nullptr, first_tail,
                  "KVarN V tail") ||
          (wrapped_tail != 0 &&
           (!Region(at != nullptr ? at->kvarn_k + wrap_row : nullptr,
                    wrapped_tail, "KVarN K tail (wrapped)") ||
            !Region(at != nullptr ? at->kvarn_v + wrap_row : nullptr,
                    wrapped_tail, "KVarN V tail (wrapped)"))))
        return false;
    } else if (!Region(at != nullptr ? at->k_cache : nullptr, kv_bytes,
                       "K cache", std::uint64_t{h.kv_row} * sizeof(__half)) ||
               !Region(at != nullptr ? at->v_cache : nullptr, kv_bytes,
                       "V cache", std::uint64_t{h.kv_row} * sizeof(__half))) {
      return false;
    }
    return Index(op.reads.back().index, h.position, h.blocks, false);
  }

  bool Draft() {
    if (!h.has_mtp)
      return true;
    const auto width = std::uint64_t{h.kv_row} * sizeof(__half);
    const auto bytes = h.mtp_position * width;
    in_draft = true;
    const bool drafted =
        Index(0, h.mtp_position, h.mtp_blocks, true) &&
        Slot(ContinuationPart::kDraftKey, 0, bytes, "draft K cache", width) &&
        Slot(ContinuationPart::kDraftValue, 0, bytes, "draft V cache", width) &&
        Slot(ContinuationPart::kDraftResidual, 0,
             h.mtp_residual_valid ? std::uint64_t{h.hc_dim} * sizeof(float) : 0,
             "draft residual");
    in_draft = false;
    return drafted &&
           Slot(ContinuationPart::kKeptHidden, 0,
                std::uint64_t{h.hidden_rows} * h.hc_dim * sizeof(float),
                "kept trunk rows");
  }
};

void Executor::BindSnapshotSlots(core::plan::BlockTable& bindings) {
  using core::plan::FamilyKernel;
  // This order is the persisted payload ABI, independent of the visit order.
  bindings.at("recurrent").state = {0, FamilyKernel<&SnapshotSlots::Recurrent>};
  bindings.at("embed input").state = {1, FamilyKernel<&SnapshotSlots::Ple>};
  bindings.at("attention").state = {2, FamilyKernel<&SnapshotSlots::Attention>};
  bindings.at("output head").state = {3, FamilyKernel<&SnapshotSlots::Draft>};
}

template<class Visit>
std::uint64_t Executor::WalkSnapshot(const SnapshotHeader& h,
                                     const Session* session, Visit&& visit,
                                     std::vector<SnapshotRange>* draft) const {
  const RegionVisitor visitor = std::ref(visit);
  SnapshotSlots slots{config(), h, session, visitor};
  slots.draft_ranges = draft;
  if (!runtime_.programs().sequence.VisitRegions(&slots))
    return 0;
  return slots.offset +
         std::uint64_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
}

std::uint64_t Executor::SnapshotBytes(const Session& session,
                                      std::uint32_t hidden_rows) const {
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  return WalkSnapshot(h, nullptr,
                      [](void*, std::uint64_t, std::uint64_t, const char*,
                         std::uint64_t, bool, bool) { return true; });
}

std::vector<SnapshotRange> Executor::SnapshotDraftRanges(
    const Session& session, std::uint32_t hidden_rows) const {
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  std::vector<SnapshotRange> ranges;
  WalkSnapshot(
      h, nullptr,
      [](void*, std::uint64_t, std::uint64_t, const char*, std::uint64_t, bool,
         bool) { return true; },
      &ranges);
  return ranges;
}

bool Executor::SaveSnapshot(const Session& session, std::uint32_t hidden_rows,
                            std::span<std::uint8_t> payload,
                            std::string* error_msg,
                            std::shared_ptr<SnapshotState>* deferred,
                            std::shared_ptr<void> storage) const {
  if (session.kv_pool_) {
    AssignError(error_msg, "shared KV sessions use component snapshots");
    return false;
  }
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (session.spec_tokens_ != 0) {
    AssignError(error_msg,
                "snapshot with a pending speculative batch; roll back first");
    return false;
  }
  // The payload copies the recurrent states on other streams, possibly while
  // a peer records a graph on the executor stream: store a chain on the
  // chain stream and wait for it.
  if (!session.chain_.Export(session, error_msg))
    return false;
  if (hidden_rows > session.position_ ||
      hidden_rows > options_.max_speculative) {
    AssignError(error_msg, "kept trunk rows exceed the position or batch");
    return false;
  }
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  h.ngram_prev = session.ngram_.prev;
  h.payload_bytes = SnapshotBytes(session, hidden_rows);
  if (payload.size() != h.payload_bytes) {
    AssignError(error_msg, "snapshot buffer size does not match the payload");
    return false;
  }
  std::shared_ptr<SnapshotState> pending;
  const auto transfer = GetSnapshotAllocator()->Transfer();
  if (deferred) {
    if (!storage) {
      AssignError(error_msg, "borrowed snapshot needs owned payload storage");
      return false;
    }
    session.frontier_.Open([&] { return GetSnapshotAllocator(); },
                           kSnapshotReuseBytes);
    // The mutable block holds the position-independent state regions that
    // lead every payload (SnapshotStateEnd), so every capture asks the
    // allocator for the same spare size, the one DeferredScratchBytes
    // reserves. A KVarN payload's sink, records, tail rows and indexer ring
    // that follow are not row regions; they grow with the position and go
    // to the extra storage like those of the later attention layers.
    const std::uint64_t mutable_prefix = SnapshotStateEnd(h);
    std::uint64_t extra_bytes = 0;
    WalkSnapshot(
        h, nullptr,
        [&](void*, std::uint64_t offset, std::uint64_t bytes, const char*,
            std::uint64_t row_bytes, bool, bool) {
          if (offset < mutable_prefix) {
            if (row_bytes || bytes > mutable_prefix - offset)
              throw std::logic_error("snapshot state regions changed layout");
          } else if (!row_bytes) {
            extra_bytes += bytes;
          }
          return true;
        });
    try {
      pending = std::make_shared<SnapshotState>(
          session.frontier_.registry, storage, payload, sizeof(SnapshotHeader),
          mutable_prefix, extra_bytes);
      pending->lineage = session.frontier_.lineage;
    } catch (const hip::SnapshotDeviceExhausted&) {
      // No device room to freeze this capture: copy it to its host payload.
      pending.reset();
    }
  }
  if (!pending)
    platform::PopulateWritablePages(payload.data(), payload.size());
  std::memcpy(payload.data(), &h, sizeof(h));
  const auto grid_bytes =
      std::size_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(payload.data() + payload.size() - grid_bytes,
                session.VisionLayout().images.data(), grid_bytes);
  }
  const bool saved =
      WalkSnapshot(
          h, &session,
          [&](void* device, std::uint64_t offset, std::uint64_t bytes,
              const char*, std::uint64_t row_bytes, bool draft, bool pooled) {
            if (!session.CheckCancellation(error_msg))
              return false;
            if (pending)
              pending->Capture(*transfer, device, offset, bytes, row_bytes,
                               SnapshotAxis(draft, pooled));
            else
              transfer->Copy(payload.data() + offset, device, bytes);
            return true;
          }) != 0;
  transfer->Finish();
  if (saved && deferred) {
    if (pending)
      session.frontier_.Publish(
          pending, {h.position, h.mtp_position, h.blocks, h.mtp_blocks});
    *deferred = std::move(pending);
  }
  return saved;
}

std::uint64_t Executor::PrefillCheckpointBytes(const Session& session,
                                               std::uint32_t position) const {
  if (session.kvarn_ || session.kv_pool_)
    return 0;
  const auto& c = config();
  auto h = MakeSnapshotHeader(c, session.mtp_enabled_, session);
  h.position = position;
  h.blocks = PooledBlocksAt(c, position, session.blocks_).after;
  if (session.mtp_enabled_) {
    h.mtp_position = position - 1;
    h.mtp_blocks = PooledBlocksAt(c, h.mtp_position, session.mtp_.blocks).after;
    h.hidden_rows =
        std::min(position - session.position_, options_.max_speculative);
  }
  return WalkSnapshot(h, nullptr,
                      [](void*, std::uint64_t, std::uint64_t, const char*,
                         std::uint64_t, bool, bool) { return true; });
}

bool Executor::RestoreSnapshot(Session& session,
                               std::span<const std::uint8_t> payload,
                               SnapshotInfo* info, std::string* error_msg,
                               std::uint32_t next_drafts,
                               const SnapshotState* deferred) const {
  if (session.kv_pool_) {
    AssignError(error_msg, "shared KV sessions use component snapshots");
    return false;
  }
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (deferred && !deferred->Matches(payload)) {
    AssignError(error_msg,
                "snapshot storage does not match its deferred state");
    return false;
  }
  if (payload.size() < sizeof(SnapshotHeader)) {
    AssignError(error_msg, "snapshot payload is truncated");
    return false;
  }
  SnapshotHeader h{};
  std::memcpy(&h, payload.data(), sizeof(h));
  const SnapshotHeader mine =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  if (!SameGeometry(h, mine)) {
    AssignError(error_msg, "snapshot was taken with another model geometry");
    return false;
  }
  const std::uint32_t max_blocks =
      h.compress_ratio == 0 ? 0 : h.position / h.compress_ratio;
  if (h.image_count > h.position || h.position == 0 ||
      h.position > session.max_context_ || h.blocks > max_blocks ||
      h.mtp_position > h.position ||
      h.mtp_blocks > h.mtp_position / h.compress_ratio ||
      h.mtp_position - h.mtp_blocks * h.compress_ratio >
          session.index_capacity_ ||
      h.hidden_rows > h.position || h.hidden_rows > options_.max_speculative ||
      h.mtp_residual_valid > 1 ||
      (h.mtp_residual_valid != 0 && h.mtp_position == 0) ||
      (h.has_mtp == 0 && (h.mtp_position != 0 || h.hidden_rows != 0 ||
                          h.mtp_residual_valid != 0))) {
    AssignError(error_msg, "snapshot positions do not fit this session");
    return false;
  }
  if (h.position - h.blocks * h.compress_ratio > session.index_capacity_) {
    AssignError(error_msg, "unpooled indexer rows exceed the ring capacity");
    return false;
  }
  if (h.payload_bytes != payload.size() ||
      WalkSnapshot(h, nullptr,
                   [](void*, std::uint64_t, std::uint64_t, const char*,
                      std::uint64_t, bool, bool) { return true; }) !=
          payload.size()) {
    AssignError(error_msg, "snapshot payload size does not match its header");
    return false;
  }
  qwen::vision::RopeLayout layout;
  layout.images.resize(h.image_count);
  const auto grid_bytes =
      layout.images.size() * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(layout.images.data(),
                payload.data() + payload.size() - grid_bytes, grid_bytes);
  }
  try {
    layout.Validate(session.max_context_);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return false;
  }
  if (!layout.images.empty() &&
      layout.Prefix(h.position) != session.VisionLayout().Prefix(h.position)) {
    AssignError(error_msg,
                "image snapshot layout does not match its prompt attachment");
    return false;
  }
  // The session's queued work targets buffers the copies overwrite.
  if (!Check(hipStreamSynchronize(stream_), "restore drain", error_msg)) {
    return false;
  }
  const SnapshotRows saved{h.position, h.mtp_position, h.blocks, h.mtp_blocks};
  const SnapshotRows live{session.position_, session.mtp_.position,
                          session.blocks_, session.mtp_.blocks};
  const auto clamp = [&](SnapshotRows& keep) {
    keep[2] = std::min(keep[2], keep[0] / h.compress_ratio);
    keep[3] = std::min(keep[3], keep[1] / h.compress_ratio);
  };
  const auto write = [&](bool borrowed, const SnapshotRows& keep) {
    // The first change to the session, after every check that can refuse the
    // restore: a refused restore keeps the session's images.
    if (layout.images.empty())
      session.ConfigureVision(nullptr, nullptr, stream_);
    // Every recurrent state and history is overwritten below: a chain no
    // longer applies (and no rollback rows may be read for it).
    session.DropGdnChain();
    // Every live state region is overwritten below. Retain only scratch that
    // the restored operation can use; this never allocates new rollback rows.
    // Explicit reset and failed restoration still release all scratch.
    const auto remaining = session.max_context_ - h.position;
    session.TrimRollback(std::min({next_drafts, options_.max_speculative - 1,
                                   remaining ? remaining - 1 : 0}));
    // A borrowed restore may reuse its source slot. Keep recorded graphs, but
    // let unrecorded shapes run eagerly once in the restored request before
    // recording them, just as they would in a fresh execution slot.
    session.graphs_.RetainCapturedShapes();
    std::unique_ptr<gufo::hip::SnapshotTransfer> fork_transfer;
    const auto upload = [&](void* device, const std::uint8_t* source,
                            std::uint64_t bytes, const char* what,
                            hipMemcpyKind kind = hipMemcpyHostToDevice) {
      if (!session.CheckCancellation(error_msg))
        return false;
      if (deferred) {
        if (!fork_transfer)
          fork_transfer = GetSnapshotAllocator()->Transfer();
        fork_transfer->Enqueue(device, source, bytes, kind);
        return true;
      }
      return Check(hipMemcpy(device, source, bytes, hipMemcpyHostToDevice),
                   what, error_msg);
    };

    const hip::DeferredSnapshot::Upload restore_upload = std::cref(upload);
    if (WalkSnapshot(
            h, &session,
            [&](void* device, std::uint64_t offset, std::uint64_t bytes,
                const char* what, std::uint64_t row_bytes, bool draft,
                bool pooled) {
              if (!deferred)
                return upload(device, payload.data() + offset, bytes, what);
              return deferred->Restore(restore_upload, borrowed,
                                       keep[SnapshotAxis(draft, pooled)],
                                       device, offset, bytes, row_bytes, what);
            }) == 0) {
      if (fork_transfer)
        fork_transfer->Finish();
      return false;
    }
    if (fork_transfer)
      fork_transfer->Finish();
    session.RestoreVisionLayout(layout, stream_);
    session.RestoreFrontier(h.position, h.blocks, h.mtp_position, h.mtp_blocks,
                            h.mtp_residual_valid != 0, {h.ngram_prev});
    return true;
  };
  if (!session.frontier_.Restore(deferred, live, saved, clamp, write,
                                 [&] { session.Reset(); }))
    return false;
  if (info != nullptr) {
    info->position = h.position;
    info->hidden_rows = h.hidden_rows;
  }
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
