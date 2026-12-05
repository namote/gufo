// Executor and Session lifetime: model upload, session creation and
// sizing, K/V row management, rollback depth, KVarN planning, the side
// stream and MTP cycle diagnostics, vision input and cancellation.

#include <algorithm>
#include <bit>
#include <iterator>

#include "src/models/qwen4exp/kernels/rocm/code_object_routes.hpp"
#include "src/models/qwen4exp/kvarn_plane.hpp"
#include "src/models/qwen4exp/runtime/executor_snapshot.hpp"

namespace gufo::models::qwen4exp::rocm {

// Keep prompt arithmetic independent of chunk width (see
// executor_internal.hpp).
constinit thread_local bool prefill_phase = false;

Session::~Session() {
  if (owner_)
    for (const auto& key : abliteration_unions_)
      owner_->ReleaseUnion(key);
  if (kv_pool_) {
    (void)hipStreamSynchronize(owner_->stream());
    ReleaseMappedKvBlocks();
    kv_reservation_.Reset();
  }
  try {
    PreserveSnapshots(0, 0);
  } catch (...) {
    // The backing device may be lost. Leave retained checkpoints readable as
    // failures instead of allowing a later reader to touch freed allocations.
    std::lock_guard lock(snapshots_->mutex);
    snapshots_->failure = std::current_exception();
  }
  TrimRollback(0);
  for (auto& [key, exec] : graphs_) {
    (void)hipGraphExecDestroy(exec);
  }
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
}

void Session::RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                                  hipStream_t stream) {
  layout.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.RestoreLayout(layout, stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::PrepareVision(hipStream_t stream) {
  vision_input_.PrepareRope(stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt,
    std::shared_ptr<qwen::vision::Encoder> encoder, hipStream_t stream) {
  if (prompt)
    prompt->rope.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.Configure(std::move(prompt), std::move(encoder), stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  cancelled_ = false;
  is_cancelled_ = std::move(check);
  vision_input_.SetCancellationCheck(is_cancelled_);
}

bool Session::CheckCancellation(std::string* error) const {
  try {
    cancelled_ = cancelled_ || (is_cancelled_ && is_cancelled_());
  } catch (...) {
    cancelled_ = true;
  }
  if (cancelled_) {
    AssignError(error, "generation cancelled");
    return false;
  }
  return true;
}

std::size_t Session::AllocatedBytes() const noexcept {
  return allocated_bytes_ + rollback_bytes_ + vision_input_.Bytes();
}

void Session::TrimRollback(std::uint32_t depth) noexcept {
  if (depth >= rollback_depth_)
    return;
  // Keep graphs whose rows still exist. Deeper verifier graphs capture
  // discarded pointers; ordinary decode and MTP graphs do not.
  for (auto it = graphs_.begin(); it != graphs_.end();) {
    if ((it->first & (std::uint64_t{1} << 32)) != 0 &&
        (it->first & (std::uint64_t{1} << 40)) == 0 &&
        (it->first & 0xFFFFU) > depth + 1) {
      (void)hipGraphExecDestroy(it->second);
      it = graphs_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto row = depth; row < rollback_depth_; ++row) {
    (void)hipFree(rollback_allocations_[row]);
    for (auto& layer : linear_) {
      layer.conv_snapshots.rows[row] = nullptr;
      layer.state_snapshots.rows[row] = nullptr;
    }
    ple_snapshots_.rows[row] = nullptr;
  }
  rollback_allocations_.resize(depth);
  rollback_depth_ = depth;
  rollback_bytes_ =
      owner_->SessionBytes(core::SessionMode::kAutoregressive, max_context_,
                           depth) -
      owner_->SessionBytes(core::SessionMode::kAutoregressive, max_context_, 0);
  ngram_snapshots_.resize(depth);
}

void Session::EnsureKvRows(std::uint32_t rows) {
  if (!kv_pool_)
    return;
  if (kv_unmapped_blocks_)
    throw std::logic_error("qwen4exp KV restore has unmapped blocks");
  if (rows > max_context_)
    throw std::length_error("qwen4exp KV rows exceed context");
  const auto need =
      rows ? hip::KvBlockGeometry::BlocksFor(std::size_t{rows} + kKvPooledRatio)
           : 0;
  if (need <= kv_blocks_.size())
    return;
  // All or nothing: Allocate throws when the pool cannot supply them.
  auto fresh = kv_pool_->Allocate(need - kv_blocks_.size(), &kv_reservation_);
  const auto first = kv_blocks_.size();
  kv_blocks_.insert(kv_blocks_.end(), fresh.begin(), fresh.end());
  std::copy(fresh.begin(), fresh.end(), kv_table_host_ + first);
  const auto result = hipMemcpyAsync(kv_table_ + first, kv_table_host_ + first,
                                     fresh.size() * sizeof(std::uint32_t),
                                     hipMemcpyHostToDevice, owner_->stream());
  if (result != hipSuccess)
    throw std::runtime_error(hipGetErrorString(result));
}

void Session::TrimKvRows(std::uint32_t rows) {
  if (!kv_pool_)
    return;
  const auto keep =
      rows ? hip::KvBlockGeometry::BlocksFor(std::size_t{rows} + kKvPooledRatio)
           : 0;
  if (keep >= kv_blocks_.size())
    return;
  const auto result = hipStreamSynchronize(owner_->stream());
  if (result != hipSuccess)
    throw std::runtime_error(hipGetErrorString(result));
  ReleaseMappedKvBlocks(keep);
  kv_blocks_.resize(keep);
}

void Session::ReleaseMappedKvBlocks(std::size_t first) noexcept {
  const auto begin = kv_blocks_.begin() + static_cast<std::ptrdiff_t>(first);
  const auto end = std::remove(begin, kv_blocks_.end(), kUnmappedKvBlock);
  kv_unmapped_blocks_ -= std::distance(end, kv_blocks_.end());
  kv_pool_->Release(std::span(begin, end));
}

void Session::PrepareKvRestoreRows(std::uint32_t rows) {
  if (!kv_pool_)
    return;
  if (rows > max_context_)
    throw std::length_error("qwen4exp KV restore exceeds context");
  const auto need =
      rows ? hip::KvBlockGeometry::BlocksFor(std::size_t{rows} + kKvPooledRatio)
           : 0;
  kv_blocks_.reserve(need);
  TrimKvRows(rows);
  const auto previous = kv_blocks_.size();
  kv_blocks_.resize(need, kUnmappedKvBlock);
  kv_unmapped_blocks_ += need - previous;
}

void Session::EnsureKvRestoreBlock(std::uint32_t logical) {
  auto& physical = kv_blocks_.at(logical);
  if (physical != kUnmappedKvBlock)
    return;
  physical = kv_pool_->Allocate(1, &kv_reservation_).front();
  kv_table_host_[logical] = physical;
  --kv_unmapped_blocks_;
}

void Session::MapKvBlock(std::uint32_t logical, std::uint32_t physical) {
  auto& entry = kv_blocks_.at(logical);
  if (entry == physical)
    return;
  kv_pool_->Retain(std::span(&physical, 1));
  const auto replaced = std::exchange(entry, physical);
  kv_table_host_[logical] = physical;
  if (replaced == kUnmappedKvBlock)
    --kv_unmapped_blocks_;
  else
    kv_pool_->Release(std::span(&replaced, 1), kv_reservation_);
}

void Session::UploadKvTable() {
  if (!kv_pool_ || kv_blocks_.empty())
    return;
  if (kv_unmapped_blocks_)
    throw std::logic_error("qwen4exp KV restore has unmapped blocks");
  const auto result = hipMemcpyAsync(kv_table_, kv_table_host_,
                                     kv_blocks_.size() * sizeof(std::uint32_t),
                                     hipMemcpyHostToDevice, owner_->stream());
  if (result != hipSuccess)
    throw std::runtime_error(hipGetErrorString(result));
}

void Session::UnshareKvRows(std::uint32_t first, std::uint32_t end) {
  if (!kv_pool_ || first >= end)
    return;
  const auto check = [](hipError_t result) {
    if (result != hipSuccess)
      throw std::runtime_error(hipGetErrorString(result));
  };
  const auto& geometry = kv_pool_->geometry();
  const auto last = std::min<std::size_t>(hip::KvBlockGeometry::BlocksFor(end),
                                          kv_blocks_.size());
  for (std::size_t logical = first >> hip::kKvBlockShift; logical < last;
       ++logical) {
    const auto shared = kv_blocks_[logical];
    if (shared == kUnmappedKvBlock)
      throw std::logic_error("cannot write unmapped qwen4exp KV rows");
    if (kv_pool_->references(shared) < 2)
      continue;
    // Drain graph/table users before changing the pinned table. Copy every
    // plane: target, predictor and pooled indexer share one physical ID.
    check(hipStreamSynchronize(owner_->stream()));
    const auto copy = kv_pool_->Allocate(1, &kv_reservation_).front();
    try {
      for (std::size_t plane = 0; plane < geometry.planes().size(); ++plane) {
        const auto pitch = geometry.layer_pitch(plane);
        const auto width = geometry.block_bytes(plane);
        auto* base = kv_pool_->plane_data(plane);
        check(hipMemcpy2DAsync(base + copy * width, pitch,
                               base + shared * width, pitch, width,
                               geometry.planes()[plane].layers,
                               hipMemcpyDeviceToDevice, owner_->stream()));
      }
      check(hipStreamSynchronize(owner_->stream()));
    } catch (...) {
      if (hipStreamSynchronize(owner_->stream()) == hipSuccess)
        kv_pool_->Release(std::span(&copy, 1), kv_reservation_);
      throw;
    }
    kv_blocks_[logical] = copy;
    kv_table_host_[logical] = copy;
    try {
      check(hipMemcpyAsync(kv_table_ + logical, kv_table_host_ + logical,
                           sizeof(std::uint32_t), hipMemcpyHostToDevice,
                           owner_->stream()));
      check(hipStreamSynchronize(owner_->stream()));
    } catch (...) {
      kv_pool_->Release(std::span(&shared, 1));
      throw;
    }
    kv_pool_->Release(std::span(&shared, 1));
  }
}

std::uint32_t Session::ReserveKvRows(std::uint32_t rows, std::uint32_t margin) {
  if (!kv_pool_)
    return 0;
  if (rows > max_context_)
    throw std::length_error("qwen4exp KV reservation exceeds context");
  const auto target = std::min(hip::KvBlockGeometry::BlocksFor(rows) + margin,
                               hip::KvBlockGeometry::BlocksFor(
                                   std::size_t{max_context_} + kKvPooledRatio));
  if (kv_unmapped_blocks_)
    throw std::logic_error("cannot reserve an incomplete qwen4exp restore");
  auto first = mtp_enabled_ ? std::min(position_, mtp_.position) : position_;
  if (kvarn_)
    first = std::min(first, kvarn_tail_.flushed_end);
  if (rows > owner_->config().indexer_top_k) {
    first = std::min(first, blocks_ * kKvPooledRatio);
    if (mtp_enabled_)
      first = std::min(first, mtp_.blocks * kKvPooledRatio);
  }
  std::uint32_t copies = 0;
  for (std::size_t i = first >> hip::kKvBlockShift;
       i < std::min<std::size_t>(target, kv_blocks_.size()); ++i)
    copies += kv_pool_->references(kv_blocks_[i]) > 1;
  const auto need =
      (target > kv_blocks_.size() ? target - kv_blocks_.size() : 0) + copies;
  // Resized in place: a reservation that cannot grow keeps what it held, so
  // a request whose growth must wait does not lose its guarantee.
  if (!kv_pool_->TryResize(kv_reservation_, need))
    throw std::length_error(
        "qwen4exp shared KV pool reservation exhausted: " +
        std::to_string(need) + " blocks needed, " +
        std::to_string(kv_pool_->free_blocks() + kv_reservation_.blocks()) +
        " available");
  return need;
}
std::uint32_t Session::ReleaseKvReservation() noexcept {
  const auto unused = kv_reservation_.blocks();
  kv_reservation_.Reset();
  return unused;
}

void Session::ConfigureAbliteration(
    std::shared_ptr<const qwen::AbliterationSettings> settings,
    std::shared_ptr<const AbliterationTable> table) {
  const auto parts = settings
                         ? qwen::AbliterationParts(*settings)
                         : std::vector<const qwen::AbliterationSettings*>{};
  if (settings && !table)
    throw std::invalid_argument("abliteration profile is not loaded");
  for (const auto* part : parts) {
    const auto* profile = table->Find(part->profile);
    if (!profile)
      throw std::invalid_argument("abliteration profile is not loaded");
    if (!qwen::AbliterationSettingsFit(*profile, *part))
      throw std::invalid_argument(
          "abliteration settings do not fit the profile");
  }
  if (settings && abliteration_ &&
      settings->identity == abliteration_->identity)
    return;
  if (!settings && !abliteration_)
    return;
  std::vector<std::int16_t> sites;
  std::vector<std::string> unions;
  // Union rows of the new settings are taken before the old ones are let go,
  // and given back if anything below fails.
  struct UnionGuard {
    const Executor* owner;
    std::vector<std::string>* keys;
    ~UnionGuard() {
      if (keys)
        for (const auto& key : *keys)
          owner->ReleaseUnion(key);
    }
  } guard{owner_, &unions};
  std::vector<std::uint8_t> add_sites;
  std::uint32_t add_first = 0;
  if (settings) {
    // One profile: its block at every site. Several: a weighted block per
    // distinct ordered set of profiles active at a site
    // (CombineAbliterationBlocks).
    std::vector<float> words;
    if (parts.size() == 1)
      words = parts[0]->DeviceWords(table->Row(parts[0]->profile));
    else
      owner_->CombineAbliterationBlocks(parts, *table, &words, &sites, &unions,
                                        &add_first, &add_sites);
    const auto bytes = words.size() * sizeof(float);
    if (!abliteration_device_) {
      void* data = nullptr;
      if (hip::AllocateDevice(&data, kAbliterationMaxBlocks *
                                         qwen::AbliterationWeightedWords(
                                             owner_->config().num_layers) *
                                         sizeof(float)) != hipSuccess)
        throw std::runtime_error("abliteration settings allocation failed");
      abliteration_device_.reset(static_cast<float*>(data),
                                 [](float* p) { (void)hipFree(p); });
    }
    // In place, ordered after every pass already queued on the shared executor
    // stream (the synchronization waits for other sessions' queued work too,
    // once per settings change). Like ConfigureVision from the same call
    // site, this assumes it runs between passes, not while a graph is being
    // captured on that stream; captured graphs read the new values at their
    // next launch.
    if (hipMemcpyAsync(abliteration_device_.get(), words.data(), bytes,
                       hipMemcpyHostToDevice, owner_->stream()) != hipSuccess ||
        hipStreamSynchronize(owner_->stream()) != hipSuccess)
      throw std::runtime_error("abliteration settings upload failed");
  }
  if (!settings || !abliteration_ ||
      settings->ResidualActive() != abliteration_->ResidualActive() ||
      !sites.empty() || !abliteration_sites_.empty()) {
    // ON/OFF changes which kernels a pass launches, and so do nonzero
    // residual strengths (their projection and the unfused layer end) and
    // a combination's sites (it launches only where a block projects).
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
  // The new settings' rows belong to `table`: hold it (OFF holds none).
  abliteration_table_ = settings ? std::move(table) : nullptr;
  abliteration_ = std::move(settings);
  abliteration_sites_ = std::move(sites);
  // Keep the new union rows; release the old ones.
  abliteration_unions_.swap(unions);
  abliteration_add_sites_ = std::move(add_sites);
  abliteration_add_first_ = add_first;
}

struct Executor::AbliterationPool {
  std::mutex mutex;
  /// One flag per profile direction row (the rows before the union rows).
  std::vector<bool> rows;
  /// Per detector column: the layer its direction reads, while allocated.
  std::array<std::optional<std::uint32_t>, kDetectorColumns> columns{};
};

namespace {
/// Address space reserved per row of a wide pass for its scratch set
/// (about 0.53 MiB per row measured on the EXL3 pack, B7).
constexpr std::size_t kArenaRowBytes = std::size_t{1} << 20;
/// Alignment of the wide set's buffers inside the arena (hipMalloc's).
constexpr std::size_t kArenaAlignment = 256;
/// Host memory left to the OS, the RAM cache and other processes after the
/// wide set is mapped (kHostSnapshotHeadroomBytes in serve).
constexpr std::uint64_t kWidePassHostFloor = std::uint64_t{4} << 30;

/// One state serves whichever fused decode HC mixer the routes select
/// (route::FusedHcMixerKernel); both kernels keep their counters first.
std::size_t HcFusedStateBytes() {
  return std::max(HcMixQ8FusedStateBytes(), HcMixQ8FusedQwen4StateBytes());
}

/// One profile's rows and detector column; given back when the last table
/// (or session) holding it lets go.
struct AbliterationLease {
  std::shared_ptr<void> pool_owner;
  std::vector<bool>* rows{nullptr};
  std::array<std::optional<std::uint32_t>, kDetectorColumns>* columns{nullptr};
  std::mutex* mutex{nullptr};
  std::uint32_t first{0};
  std::uint32_t count{0};
  std::optional<std::uint32_t> column;
  AbliterationLease() = default;
  AbliterationLease(const AbliterationLease&) = delete;
  AbliterationLease& operator=(const AbliterationLease&) = delete;
  ~AbliterationLease() {
    if (!mutex)
      return;
    const std::lock_guard lock(*mutex);
    for (std::uint32_t r = 0; r < count; ++r)
      (*rows)[first + r] = false;
    if (column)
      (*columns)[*column].reset();
  }
};
}  // namespace

bool Executor::ReserveAbliteration(std::size_t profile_rows, bool unions,
                                   bool detectors, std::string* error) {
  if (abliteration_directions_ != nullptr) {
    AssignError(error, "repeated abliteration reservation");
    return false;
  }
  // Several profiles may be ON together: reserve rows for the unions of
  // their directions (CombineAbliterationBlocks).
  const std::size_t combo = unions ? kAbliterationUnionRows : 0;
  if (profile_rows + combo > qwen::kAbliterationRowMask) {
    AssignError(error, "abliteration direction table is too large");
    return false;
  }
  const auto hidden = std::size_t{config().hidden_size};
  void* data = nullptr;
  const auto bytes =
      std::max<std::size_t>(profile_rows + combo, 1) * hidden * sizeof(float);
  if (!Check(hip::AllocateDevice(&data, bytes), "abliteration directions",
             error))
    return false;
  allocations_.push_back(data);
  if (!Check(hipMemset(data, 0, bytes), "abliteration directions", error))
    return false;
  abliteration_directions_ = static_cast<float*>(data);
  union_first_ = static_cast<std::uint32_t>(profile_rows);
  union_used_.assign(combo, false);
  auto pool = std::make_shared<AbliterationPool>();
  pool->rows.assign(profile_rows, false);
  abliteration_pool_ = std::move(pool);
  if (detectors) {
    void* directions = nullptr;
    void* scores = nullptr;
    void* host = nullptr;
    const auto direction_bytes =
        std::size_t{kDetectorColumns} * hidden * sizeof(float);
    const auto score_bytes =
        std::size_t{max_pass_rows_} * kDetectorColumns * sizeof(float);
    if (!Check(hip::AllocateDevice(&directions, direction_bytes),
               "abliteration detectors", error))
      return false;
    allocations_.push_back(directions);
    if (!Check(hip::AllocateDevice(&scores, score_bytes),
               "abliteration detector scores", error))
      return false;
    allocations_.push_back(scores);
    if (!Check(host_allocations_.Allocate(&host, score_bytes),
               "pinned abliteration detector scores", error))
      return false;
    if (!Check(hipMemset(directions, 0, direction_bytes),
               "abliteration detectors", error) ||
        !Check(hipMemset(scores, 0, score_bytes),
               "abliteration detector scores", error))
      return false;
    detector_directions_ = static_cast<float*>(directions);
    detector_scores_ = static_cast<float*>(scores);
    detector_scores_host_ = static_cast<float*>(host);
  }
  return true;
}

std::shared_ptr<AbliterationTable> Executor::PrepareAbliteration(
    const AbliterationProfileSet& profiles) const {
  if (!abliteration_pool_ || abliteration_directions_ == nullptr)
    throw std::invalid_argument("abliteration profiles cannot load now");
  if (profiles.size() > qwen::kAbliterationMaxProfiles)
    throw std::invalid_argument("abliteration: too many profiles");
  const auto hidden = std::size_t{config().hidden_size};
  const auto current = Abliteration();
  auto table = std::make_shared<AbliterationTable>();
  for (const auto& profile : profiles) {
    if (!profile || profile->hidden != config().hidden_size ||
        profile->layers != config().num_layers ||
        profile->direction_rows() == 0 ||
        profile->directions.size() !=
            std::size_t{profile->direction_rows()} * profile->hidden)
      throw std::invalid_argument("invalid abliteration profile");
    if (profile->trigger && (profile->trigger->direction.size() != hidden ||
                             profile->trigger->layer >= config().num_layers))
      throw std::invalid_argument("invalid abliteration trigger");
    // The same profile object keeps its rows: requests holding either table
    // read identical directions.
    std::optional<std::size_t> kept;
    if (current)
      for (std::size_t i = 0; i < current->profiles.size(); ++i)
        if (current->profiles[i] == profile)
          kept = i;
    if (kept) {
      table->profiles.push_back(profile);
      table->rows.push_back(current->rows[*kept]);
      table->columns.push_back(current->columns[*kept]);
      table->leases.push_back(current->leases[*kept]);
      continue;
    }
    auto lease = std::make_shared<AbliterationLease>();
    const auto count = profile->direction_rows();
    {
      auto& pool = *abliteration_pool_;
      const std::lock_guard lock(pool.mutex);
      // First fit among the profile rows.
      std::size_t first = 0;
      for (;; ++first) {
        if (first + count > pool.rows.size())
          throw std::length_error(
              "abliteration: no free direction rows (earlier versions are "
              "still held by running requests or by the sessions that last "
              "ran them; retry later)");
        bool free = true;
        for (std::uint32_t r = 0; r < count && free; ++r)
          free = !pool.rows[first + r];
        if (free)
          break;
      }
      std::optional<std::uint32_t> column;
      if (profile->trigger) {
        for (std::uint32_t c = 0; c < kDetectorColumns && !column; ++c)
          if (!pool.columns[c])
            column = c;
        if (!column || detector_directions_ == nullptr)
          throw std::length_error(
              "abliteration: no free detector column (earlier versions are "
              "still held by running requests or by the sessions that last "
              "ran them; retry later)");
        pool.columns[*column] = profile->trigger->layer;
      }
      for (std::uint32_t r = 0; r < count; ++r)
        pool.rows[first + r] = true;
      lease->pool_owner = abliteration_pool_;
      lease->rows = &pool.rows;
      lease->columns = &pool.columns;
      lease->mutex = &pool.mutex;
      lease->first = static_cast<std::uint32_t>(first);
      lease->count = count;
      lease->column = column;
    }
    // Free rows and columns: no pass reads them until a table naming them
    // is published.
    if (hipMemcpy(abliteration_directions_ + std::size_t{lease->first} * hidden,
                  profile->directions.data(),
                  profile->directions.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess ||
        (lease->column &&
         hipMemcpy(detector_directions_ + std::size_t{*lease->column} * hidden,
                   profile->trigger->direction.data(), hidden * sizeof(float),
                   hipMemcpyHostToDevice) != hipSuccess))
      throw std::runtime_error("abliteration directions upload failed");
    table->profiles.push_back(profile);
    table->rows.push_back(lease->first);
    table->columns.push_back(lease->column);
    table->leases.push_back(std::move(lease));
  }
  return table;
}

void Executor::PublishAbliteration(
    std::shared_ptr<const AbliterationTable> table) {
  {
    const std::lock_guard lock(abliteration_table_mutex_);
    abliteration_table_ = std::move(table);
  }
  // Every allocated column is scored: older tables still held by running
  // requests keep reading theirs.
  std::vector<Detector> scored;
  if (abliteration_pool_) {
    const std::lock_guard lock(abliteration_pool_->mutex);
    for (std::uint32_t c = 0; c < kDetectorColumns; ++c)
      if (const auto layer = abliteration_pool_->columns[c])
        scored.push_back({c, *layer});
  }
  const auto same = [](const Detector& a, const Detector& b) {
    return a.column == b.column && a.layer == b.layer;
  };
  if (!std::ranges::equal(scored, scored_detectors_, same)) {
    scored_detectors_ = std::move(scored);
    ++detector_generation_;
  }
}

std::shared_ptr<const AbliterationTable> Executor::Abliteration() const {
  const std::lock_guard lock(abliteration_table_mutex_);
  return abliteration_table_;
}

void Executor::ScoreDetectors(std::uint32_t layer, const float* res,
                              std::uint32_t first, std::uint32_t rows) const {
  std::array<std::uint32_t, kDetectorColumns> ids{};
  std::size_t count = 0;
  for (const auto& detector : scored_detectors_)
    if (detector.layer == layer)
      ids[count++] = detector.column;
  if (count == 0)
    return;
  // The residual must hold every HC stream's final value, as the collector
  // reads it (a deferred update is settled first).
  ApplyPendingResidual();
  // The detector index is its score column; one launch scores at most
  // kAbliterationMaxProfiles detectors.
  for (std::size_t at = 0; at < count; at += qwen::kAbliterationMaxProfiles) {
    const auto list = std::span<const std::uint32_t>(
        ids.data() + at,
        std::min<std::size_t>(count - at, qwen::kAbliterationMaxProfiles));
    AbliterationDetectorScores(
        res, detector_directions_, list, list,
        detector_scores_ + std::size_t{first} * kDetectorColumns,
        kDetectorColumns, rows, config().hidden_size, config().hc_count,
        stream_);
  }
}

bool Executor::DownloadDetectorScores(std::uint32_t rows,
                                      std::string* error) const {
  return Check(
      hipMemcpyAsync(detector_scores_host_, detector_scores_,
                     std::size_t{rows} * kDetectorColumns * sizeof(float),
                     hipMemcpyDeviceToHost, stream_),
      "detector scores download", error);
}

void Executor::KeepDetectorScores(Session& session, std::uint32_t first_row,
                                  std::uint32_t rows,
                                  std::uint32_t first_position,
                                  bool prefill) const {
  const float* begin =
      detector_scores_host_ + std::size_t{first_row} * kDetectorColumns;
  session.detect_scores_.assign(begin,
                                begin + std::size_t{rows} * kDetectorColumns);
  session.detect_first_ = first_position;
  session.detect_rows_ = rows;
  session.detect_prefill_ = prefill;
  session.detect_pass_ = ++detector_passes_;
}

void Executor::CombineAbliterationBlocks(
    std::span<const qwen::AbliterationSettings* const> parts,
    const AbliterationTable& table, std::vector<float>* words,
    std::vector<std::int16_t>* sites, std::vector<std::string>* unions,
    std::uint32_t* add_first, std::vector<std::uint8_t>* add_sites) const {
  // Suppression profiles project per site first (PlanAbliteration); then
  // each additive profile (R5) adds at its sites.
  std::vector<const qwen::AbliterationSettings*> adds;
  for (const auto* part : parts)
    if (part->additive)
      adds.push_back(part);
  const auto layers = config().num_layers;
  const std::uint32_t site_count = 3 * layers;
  const auto plan = PlanAbliteration(parts, table.profiles);
  const auto stride = qwen::AbliterationWeightedWords(layers);
  if (adds.size() > kMaxAdditiveProfiles)
    throw std::invalid_argument("abliteration: more than 8 additive profiles");
  if (plan.blocks.size() + adds.size() > kAbliterationMaxBlocks)
    throw std::invalid_argument(
        "abliteration: the profiles need more than 16 blocks");
  words->assign((plan.blocks.size() + adds.size()) * stride, 0.0F);
  for (std::size_t b = 0; b < plan.blocks.size(); ++b) {
    const auto& block = plan.blocks[b];
    std::uint32_t row = 0;
    if (block.basis.empty()) {
      row = table.Row(block.profile) + block.row;
    } else {
      row = AcquireUnion(block.key, block.basis);
      unions->push_back(block.key);
    }
    float* out = words->data() + b * stride;
    out[0] = std::bit_cast<float>(
        row | (block.count - 1) << qwen::kAbliterationCountShift |
        (block.preserve_norm ? qwen::kAbliterationPreserveNormBit : 0U) |
        qwen::kAbliterationWeightedBit);
    std::copy(block.weights.begin(), block.weights.end(), out + 1);
  }
  *sites = plan.sites;
  *add_first = static_cast<std::uint32_t>(plan.blocks.size());
  add_sites->clear();
  if (adds.empty())
    return;
  add_sites->assign(site_count, 0);
  for (std::size_t a = 0; a < adds.size(); ++a) {
    const auto block = adds[a]->DeviceWords(table.Row(adds[a]->profile));
    std::copy(block.begin(), block.end(),
              words->begin() +
                  static_cast<std::ptrdiff_t>((*add_first + a) * stride));
    for (std::uint32_t site = 0; site < site_count; ++site) {
      const auto layer = site % layers;
      const float weight = site < layers       ? adds[a]->attention[layer]
                           : site < 2 * layers ? adds[a]->mlp[layer]
                                               : adds[a]->residual[layer];
      if (weight != 0)
        (*add_sites)[site] |= static_cast<std::uint8_t>(1U << a);
    }
  }
}

bool Executor::UnionRowsAvailable(const AbliterationPlan& plan) const {
  const std::lock_guard lock(union_mutex_);
  auto used = union_used_;
  for (const auto& block : plan.blocks) {
    if (block.basis.empty() || union_rows_.contains(block.key))
      continue;
    // The same first fit AcquireUnion takes.
    std::size_t first = 0;
    for (;; ++first) {
      if (first + block.count > used.size())
        return false;
      bool free = true;
      for (std::uint32_t r = 0; r < block.count && free; ++r)
        free = !used[first + r];
      if (free)
        break;
    }
    for (std::uint32_t r = 0; r < block.count; ++r)
      used[first + r] = true;
  }
  return true;
}

std::uint32_t Executor::AcquireUnion(const std::string& key,
                                     std::span<const float> basis) const {
  const std::lock_guard lock(union_mutex_);
  const auto hidden = std::size_t{config().hidden_size};
  if (auto found = union_rows_.find(key); found != union_rows_.end()) {
    ++found->second.references;
    return found->second.first;
  }
  const auto count = static_cast<std::uint32_t>(basis.size() / hidden);
  // First fit among the reserved rows.
  std::uint32_t first = 0;
  for (;; ++first) {
    if (first + count > union_used_.size())
      throw std::runtime_error(
          "abliteration: union rows exhausted (too many distinct profile "
          "combinations active at once)");
    bool free = true;
    for (std::uint32_t r = 0; r < count && free; ++r)
      free = !union_used_[first + r];
    if (free)
      break;
  }
  if (hipMemcpy(
          abliteration_directions_ + std::size_t{union_first_ + first} * hidden,
          basis.data(), basis.size() * sizeof(float),
          hipMemcpyHostToDevice) != hipSuccess)
    throw std::runtime_error("combined abliteration upload failed");
  for (std::uint32_t r = 0; r < count; ++r)
    union_used_[first + r] = true;
  union_rows_.emplace(key, UnionRows{union_first_ + first, count, 1});
  return union_first_ + first;
}

void Executor::ReleaseUnion(const std::string& key) const noexcept {
  const std::lock_guard lock(union_mutex_);
  const auto found = union_rows_.find(key);
  if (found == union_rows_.end() || --found->second.references != 0)
    return;
  for (std::uint32_t r = 0; r < found->second.count; ++r)
    union_used_[found->second.first - union_first_ + r] = false;
  union_rows_.erase(found);
}

void Executor::ProjectAbliteration(float* output, std::uint32_t rows,
                                   AbliterationSite site) const {
  if (site.settings != nullptr)
    AbliterateRows(output, abliteration_directions_, site.settings, site.layer,
                   site.mlp, config().num_layers, rows, config().hidden_size,
                   stream_);
  // A combination's additive profiles add after the suppression.
  for (std::uint32_t a = 0; site.add_mask >> a; ++a)
    if (site.add_mask >> a & 1U)
      AbliterateRows(
          output, abliteration_directions_,
          site.adds + a * qwen::AbliterationWeightedWords(config().num_layers),
          site.layer, site.mlp, config().num_layers, rows, config().hidden_size,
          stream_);
}

void Executor::ProjectResidual(float* res, const Session& session,
                               std::uint32_t layer, std::uint32_t rows) const {
  const Config& c = config();
  const AbliterationSpan span{rows, ResidualAbliterationAt(session, layer)};
  AbliterateResidualBatchRows(res, abliteration_directions_,
                              std::span(&span, 1), layer, c.num_layers, rows,
                              c.hidden_size, c.hc_count, stream_);
  if (!ResidualAbliteration(session))
    return;
  const auto [adds, mask] = SiteAdds(session, 2 * c.num_layers + layer);
  for (std::uint32_t a = 0; mask >> a; ++a)
    if (mask >> a & 1U) {
      const AbliterationSpan add{
          rows, adds + a * qwen::AbliterationWeightedWords(c.num_layers)};
      AbliterateResidualBatchRows(res, abliteration_directions_,
                                  std::span(&add, 1), layer, c.num_layers, rows,
                                  c.hidden_size, c.hc_count, stream_);
    }
}

void Session::DropGdnChain() const noexcept {
  const std::lock_guard lock(gdn_chain_mutex_);
  chain_rows_ = 0;
  chain_round_ = 0;
  chain_spec_ = false;
  chain_broken_ = false;
}

void Session::Reset(bool reuse_mtp) {
  // Every state is zeroed below: the chain's rows no longer apply.
  DropGdnChain();
  if (kv_pool_) {
    const auto result = hipStreamSynchronize(owner_->stream());
    if (result != hipSuccess)
      throw std::runtime_error(hipGetErrorString(result));
    ReleaseMappedKvBlocks();
    kv_blocks_.clear();
    kv_reservation_.Reset();
  }

  // Reset leaves append-only rows intact. Preserve them at the first write
  // that would overwrite them, allowing cancellation to resume by rewind.
  // Scratch is overwritten by the next verification. Retaining its stable
  // addresses also retains the graphs; freeing it at every cache reassignment
  // makes later MTP requests allocate and record those shapes again. Its full
  // bound is already included in speculative SessionBytes and AllocatedBytes.
  if (!reuse_mtp || !mtp_enabled_)
    TrimRollback(0);
  snapshot_lineage_.reset();
  position_ = 0;
  spec_tokens_ = 0;
  kvarn_tail_ = {};
  kvarn_pass_ = {};
  ngram_.Reset();
  mtp_.position = 0;
  mtp_.residual_valid = false;
  mtp_.blocks = 0;
  const Config& c = owner_->config();
  const auto zero = [&](void* pointer, std::size_t bytes) {
    const auto result = hipMemsetAsync(pointer, 0, bytes, owner_->stream());
    // Adapter invalidation may report success only after every zero fill was
    // submitted and completed. Keep legacy cleanup's error policy unchanged.
    if (result != hipSuccess && continuation_hooks_)
      throw std::runtime_error(hipGetErrorString(result));
  };
  for (auto& l : linear_) {
    if (l.state != nullptr) {
      zero(l.conv_state, c.ConvHistoryElements() * sizeof(float));
      zero(l.state, static_cast<std::size_t>(c.ssm_num_v_heads) *
                        c.ssm_head_dim * c.ssm_head_dim *
                        GdnStateElementBytes(state_format_));
    }
  }
  blocks_ = 0;
  if (ple_history_ != nullptr) {
    zero(ple_history_, static_cast<std::size_t>(c.PleConvHistory()) *
                           c.HcDim() * sizeof(float));
  }
}

Executor::~Executor() {
  // Readers write pinned staging memory; drain them before freeing it,
  // including when a forward failed before reaching PLE.
  if (ple_pending_ || prefetch_.pending) {
    (void)ngram_->WaitRead();
  }
  (void)hipFree(batch_logits_);
  (void)hipFree(score_logits_);
  (void)hipFree(dflash_taps_);
  (void)hipFree(score_targets_);
  (void)hipFree(score_results_);
  (void)hipFree(score_moe_out_);
  (void)hipFree(wide_controls_);
  for (float* p : wide_allocations_)
    (void)hipFree(p);
  (void)hipFree(verification_penalties_);
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
  host_allocations_.Reset();
  if (blas_ != nullptr) {
    (void)hipblasDestroy(blas_);
  }
  if (counts_ready_ != nullptr) {
    (void)hipEventDestroy(counts_ready_);
  }
  for (hipEvent_t event : {side_start_, side_done_, weight_prefetch_fork_,
                           weight_prefetch_done_}) {
    if (event != nullptr)
      (void)hipEventDestroy(event);
  }
  if (side_stream_ != nullptr)
    (void)hipStreamDestroy(side_stream_);
  if (weight_prefetch_stream_ != nullptr)
    (void)hipStreamDestroy(weight_prefetch_stream_);
  if (chain_stream_ != nullptr)
    (void)hipStreamDestroy(chain_stream_);
  if (stream_ != nullptr) {
    qfn_mmq_release_stream(stream_);
    (void)hipStreamDestroy(stream_);
  }
}

std::unique_ptr<Executor> Executor::Create(const DeviceModel& model,
                                           NgramTable* ngram, Options options,
                                           std::string* error_msg) {
  if (!SupportedKvarnBits(options.kvarn_bits)) {
    if (error_msg)
      *error_msg = "KVarN bits must be 4, 6 or 8";
    return nullptr;
  }
  if (options.recurrent_state != GdnStateFormat::kFp32 &&
      options.recurrent_state != GdnStateFormat::kFp16) {
    if (error_msg)
      *error_msg = "recurrent state must be fp32 or fp16";
    return nullptr;
  }

  std::unique_ptr<Executor> e(new Executor());
  e->model_ = &model;
  // Every config-level route, decided once for this model.
  e->routes_ = route::RoutePolicyFor(model.config());
  e->format_ = FormatPolicy::For(model);
  e->ngram_ = ngram;
  e->options_ = options;
  e->options_.max_batch = std::max<std::uint32_t>(1, options.max_batch);
  // Wide prompt passes run on a second set of the row buffers, reserved as
  // address space now and mapped only while AcquireWidePasses() holds them
  // (upstream #1265). Without virtual memory every pass is narrow.
  // GGUF experts outside the WMMA route take the MMQ routed GEMMs, whose
  // stack pool only grows: a wide pass would keep a larger block for the
  // process's life. Such models stay narrow.
  const bool mmq_experts = std::any_of(
      model.layers().begin(), model.layers().end(), [&](const auto& layer) {
        return !layer.ffn_gate_exps.empty() &&
               layer.ffn_gate_exps.exl3 == nullptr &&
               !e->WmmaExperts(layer, options.wide_batch);
      });
  if (options.wide_batch > e->options_.max_batch && mmq_experts) {
    e->wide_unavailable_ = "mmq_routed_experts";
  } else if (options.wide_batch > e->options_.max_batch) {
    int device = 0;
    std::string reason;
    if (hipGetDevice(&device) != hipSuccess) {
      (void)hipGetLastError();
      reason = "no_device";
    } else if (auto pages = hip::VmmScratchPages(device, &reason)) {
      e->scratch_arena_ = hip::ScratchArena::Reserve(
          std::move(pages), std::size_t{options.wide_batch} * kArenaRowBytes,
          &reason);
    }
    if (e->scratch_arena_)
      e->wide_pass_rows_ = options.wide_batch;
    else
      e->wide_unavailable_ = reason.empty() ? "reservation_failed" : reason;
  } else if (options.wide_batch != 0) {
    e->wide_unavailable_ = "not_wider";
  } else {
    e->wide_unavailable_ = "disabled";
  }
  e->max_pass_rows_ = std::max(e->options_.max_batch, e->wide_pass_rows_);
  e->scratch_rows_ = e->options_.max_batch;
  e->options_.max_logit_rows = std::clamp<std::uint32_t>(
      options.max_logit_rows, 1, e->options_.max_batch);
  e->options_.max_speculative = std::clamp<std::uint32_t>(
      options.max_speculative, 1, e->options_.max_logit_rows);
  if (qfn_mmq_init(0) != 0) {
    AssignError(error_msg, "quantized GEMM tier initialization failed");
    return nullptr;
  }
  // The code objects of this model's kernel translation units, so no
  // request pays a load on its first launch of a kernel prefill did not use.
  const auto q5k_down = [](const auto& layer) {
    return route::RoutedWmmaDown(layer.ffn_down_exps.type) ==
           route::RoutedDown::kQ5K;
  };
  const bool routed_down_q5k =
      std::any_of(model.layers().begin(), model.layers().end(), q5k_down) ||
      (model.has_mtp() && q5k_down(model.mtp()));
  if (!Check(LoadCodeObjects(CodeObjectNeedsFor(
                 e->routes_, e->format_.exl3_weights, routed_down_q5k)),
             "kernel code object load", error_msg))
    return nullptr;
  if (!Check(PrepareHcDecodeKernels(), "HC decode kernel preparation",
             error_msg))
    return nullptr;
  // The first greedy verification otherwise resolves the shared argmax
  // module on the decode path. Preparation launches no trial kernels.
  if (e->verifies_drafts() && !Check(gufo::hip::PrepareBatchedGPUArgmax(),
                                     "MTP argmax preparation", error_msg))
    return nullptr;
  if (!Check(hipStreamCreate(&e->stream_), "hipStreamCreate", error_msg)) {
    return nullptr;
  }
  if (!Check(hipEventCreateWithFlags(&e->counts_ready_, hipEventDisableTiming),
             "expert counts event", error_msg) ||
      !Check(hipStreamCreate(&e->side_stream_), "side stream", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_start_, hipEventDisableTiming),
             "side stream fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_done_, hipEventDisableTiming),
             "side stream join event", error_msg) ||
      !Check(hipStreamCreate(&e->weight_prefetch_stream_),
             "weight prefetch stream", error_msg) ||
      !Check(hipStreamCreateWithFlags(&e->chain_stream_, hipStreamNonBlocking),
             "recurrent chain stream", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->weight_prefetch_fork_,
                                     hipEventDisableTiming),
             "weight prefetch fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->weight_prefetch_done_,
                                     hipEventDisableTiming),
             "weight prefetch join event", error_msg)) {
    return nullptr;
  }
  if (hipblasCreate(&e->blas_) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(e->blas_, e->stream_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error_msg, "hipblasCreate failed");
    return nullptr;
  }
  const Config& c = model.config();
  if (options.max_context > c.MaxContextLength()) {
    AssignError(error_msg, "executor context exceeds the model context");
    return nullptr;
  }
  e->context_capacity_ = std::max(c.context_length, options.max_context);
  if (!options.dflash_layers.empty()) {
    if (options.dflash_rows == 0 ||
        !std::is_sorted(options.dflash_layers.begin(),
                        options.dflash_layers.end()) ||
        options.dflash_layers.back() + 1 >= c.num_layers) {
      // The last layer's rows may be skipped (ForwardBody `skipped`).
      AssignError(error_msg, "invalid DFlash-2 tap layers");
      return nullptr;
    }
    const std::size_t bytes = std::size_t{options.dflash_rows} *
                              options.dflash_layers.size() * c.hidden_size *
                              sizeof(float);
    if (!Check(hip::AllocateDevice(&e->dflash_taps_, bytes), "DFlash taps",
               error_msg))
      return nullptr;
  }
  e->yarn_ = MakeYarnRope(c.rope_scaling, c.rotary_dim, c.rope_theta);
  // Pinned host staging serves both scratch sets: Tw is the widest pass.
  const std::size_t T = e->options_.max_batch;
  const std::size_t Tw = e->max_pass_rows_;
  e->blaslt_ = BlasLt::Create(e->stream_, error_msg, c.hidden_size);
  if (e->blaslt_ == nullptr) {
    return nullptr;
  }
  if (MatrixRows(T)) {
    // The first indexer heuristic query also loads the library's code object.
    // Do that before readiness instead of leaving a ~100 ms GPU idle gap in
    // the first prefill. Exact geometry still determines every plan; no trial
    // GEMM runs and no model activations or session state are touched.
    for (const auto& layer : model.layers()) {
      for (const auto* tensor : {&layer.indexer_k, &layer.indexer_q}) {
        if (!tensor->empty() &&
            (tensor->type == GgmlType::kBF16 ||
             tensor->type == GgmlType::kF16) &&
            !e->blaslt_->Prepare(
                tensor->type == GgmlType::kBF16 ? HIP_R_16BF : HIP_R_16F,
                tensor->rows, T, tensor->cols, error_msg)) {
          return nullptr;
        }
      }
    }
  }
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t wide_slots = Tw * c.num_experts_used;
  auto& a = e->allocations_;
  Scratch& s = e->s_;
  auto f32 = [&](std::size_t n) { return Alloc<float>(a, n, error_msg); };
  if (e->format_.exl3_weights) {
    auto& ex = e->exl3_;
    auto& projection = ex.projection;
    const auto width = std::max(
        {c.hidden_size, c.SsmValueDim(), c.AttentionQDim(), c.expert_ff});
    // projection.rotated and slice have a row per pass token (CarveRows).
    projection.weight_elements = std::size_t{128} * width;
    projection.weight = f32(projection.weight_elements);
    projection.fast_input_elements = std::size_t{3 * 8} * width;
    projection.fast_input =
        Alloc<std::uint16_t>(a, projection.fast_input_elements, error_msg);
    projection.fast_counter_count =
        std::max(c.vocab_size / 128, 3 * c.AttentionQDim() / 128);
    projection.fast_counters =
        Alloc<std::uint32_t>(a, projection.fast_counter_count, error_msg);
    projection.fast_down_input_elements =
        std::size_t{8} * std::max(c.expert_ff, c.shared_expert_ff);
    projection.fast_down_input =
        Alloc<std::uint16_t>(a, projection.fast_down_input_elements, error_msg);
    ex.rotated_input_elements = std::size_t{3 * 8} * width;
    ex.rotated_input =
        Alloc<std::uint16_t>(a, ex.rotated_input_elements, error_msg);
    // The decode side branch's projections (ForkSide): kVecBatch rows of
    // one hidden-width consumer.
    auto& side = e->exl3_side_;
    auto& side_projection = side.projection;
    side_projection.fast_input_elements = std::size_t{8} * c.hidden_size;
    side_projection.fast_input =
        Alloc<std::uint16_t>(a, side_projection.fast_input_elements, error_msg);
    side_projection.fast_counter_count =
        std::max(3 * c.AttentionQDim(),
                 (c.indexer_heads + 1) * c.indexer_head_dim) /
        128;
    side_projection.fast_counters =
        Alloc<std::uint32_t>(a, side_projection.fast_counter_count, error_msg);
    side.slice_elements =
        std::size_t{kVecBatch} * (c.indexer_heads + 1) * c.indexer_head_dim;
    side.slice = f32(side.slice_elements);
    const auto assignments = std::size_t{64} * c.num_experts_used;
    ex.routed_input = Alloc<std::uint16_t>(
        a,
        assignments *
            std::max(std::size_t{2} * c.hidden_size, std::size_t{c.expert_ff}),
        error_msg);
    ex.tiles = Alloc<Exl3RouteTile>(a, assignments, error_msg);
    ex.tile_count = Alloc<std::uint32_t>(a, 1, error_msg);
    ex.route_arrivals = Alloc<std::uint32_t>(a, 1, error_msg);
    ex.down_exponents = Alloc<std::int32_t>(a, assignments, error_msg);
    e->exl3_dense_rotations_ =
        Alloc<gufo::hip::Exl3RotateProblem>(a, 3, error_msg);
    e->exl3_dense_gemms_ = Alloc<gufo::hip::Exl3GemmProblem>(a, 3, error_msg);
    if (e->max_pass_rows_ >= 512) {
      // Shared EXL3 projections may run beside routed prefill. Their rotated
      // operands (CarveRows) and descriptors must not borrow either routed or
      // x_half space.
      auto& shared = e->exl3_shared_workspace_;
      shared.rotations = Alloc<gufo::hip::Exl3RotateProblem>(a, 3, error_msg);
      shared.gemms = Alloc<gufo::hip::Exl3GemmProblem>(a, 3, error_msg);
    }
    ex.head_segments =
        Alloc<std::uint32_t>(a, kMtpDraftExtraRows + 1, error_msg);
    ex.head_values = f32(c.vocab_size + std::size_t{kMtpDraftExtraRows} * 128);
    // The bucket prefill's slabs (CarveRows) for the narrow width.
    Exl3PrefillLayout layout;
    if (!PlanExl3Prefill(c, e->options_.max_batch, &layout, error_msg))
      return nullptr;
    e->exl3_prefill_scratch_bytes_ = layout.bytes;
  }
  // F32 plain weights do not contribute to max_half_cols during upload.
  // EXL3 prefill nevertheless narrows their inputs, including F32 HC/PLE.
  e->half_input_cols_ =
      e->format_.exl3_weights
          ? std::max(
                {model.max_half_cols(), hc_dim, hidden,
                 std::size_t{c.PleEmbeddingDim()}, std::size_t{c.SsmValueDim()},
                 std::size_t{c.AttentionQDim()}, std::size_t{c.hc_low_rank},
                 std::size_t{c.expert_ff}, std::size_t{c.shared_expert_ff}})
          : model.max_half_cols();
  if (e->format_.exl3_weights) {
    e->hc_down_q8_ = !model.layers().empty();
    for (const auto& layer : model.layers())
      e->hc_down_q8_ = e->hc_down_q8_ && !layer.hc_attn.down_q8.empty() &&
                       !layer.hc_ffn.down_q8.empty();
  }
  for (void*& slot : s.x_q8) {
    slot = Alloc<std::uint8_t>(
        a,
        qfn_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                           static_cast<int>(model.max_q8_cols())),
        error_msg);
  }
  const auto q8_1 = [&](std::size_t k) {
    return Alloc<std::uint8_t>(
        a, qfn_mmq_q8_1_bytes(static_cast<int>(kVecBatch), static_cast<int>(k)),
        error_msg);
  };
  s.xn_q8_1 = q8_1(hc_dim);
  s.lo_q8_1 = q8_1(c.hc_low_rank);
  s.mixed_q8_1 = q8_1(hidden);
  s.gdn_q8_1 = q8_1(c.SsmValueDim());
  s.ctx_q8_1 = q8_1(c.AttentionQDim());
  e->mask_words_ = c.SparseMaskWords(e->context_capacity_);
  // Keep score/selection traffic near the device cache size. Captured
  // verification still needs all its rows at the maximum context.
  const std::size_t score_stride = std::size_t{e->mask_words_} * 32;
  e->select_score_floats_ =
      std::max(kVecBatch * score_stride,
               std::min(std::size_t{5 * 1024 * 1024}, 512 * score_stride));
  s.scores = f32(e->select_score_floats_);
  s.attn_partials = f32(static_cast<std::size_t>(kVecBatch) * c.num_heads *
                        kAttnSplits * (c.head_dim + 2));
  s.attn_lists = Alloc<std::uint32_t>(
      a, std::size_t{kVecBatch} * (c.indexer_top_k / c.compress_ratio),
      error_msg);
  s.attn_counts = Alloc<std::uint32_t>(a, kVecBatch, error_msg);
  e->router_fused_state_ =
      Alloc<std::uint8_t>(a, RouterFusedStateBytes(), error_msg);
  e->gdn_fused_state_ = Alloc<std::uint8_t>(a, GdnFusedStateBytes(), error_msg);
  e->indexer_fused_state_ =
      Alloc<std::uint8_t>(a, IndexerFusedStateBytes(), error_msg);
  e->indexer_side_fused_state_ =
      Alloc<std::uint8_t>(a, IndexerFusedStateBytes(), error_msg);
  e->hc_fused_state_ = Alloc<std::uint8_t>(a, HcFusedStateBytes(), error_msg);
  if (c.ple_layer >= 0) {
    s.ple_history_scratch =
        f32(static_cast<std::size_t>(c.PleConvHistory()) * hc_dim);
    // The quantizer reads each n-gram row once. On this UMA target it can
    // consume the coherent reader buffer directly, without another device
    // allocation or upload. Its address stays fixed for graph replay; the
    // next-chunk prefetch uses separate storage until this forward finishes.
    // Both scratch sets share it, so it holds the widest pass.
    void* pinned = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &pinned, Tw * c.PleEmbeddingDim() * sizeof(float),
                   hipHostMallocMapped | hipHostMallocCoherent),
               "pinned n-gram buffer", error_msg)) {
      return nullptr;
    }
    e->host_emb_ = static_cast<float*>(pinned);
    if (!Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&s.ple_emb),
                                       pinned, 0),
               "mapped n-gram buffer", error_msg)) {
      return nullptr;
    }
    e->host_rows_.resize(Tw * c.ple_heads);
    if (ngram)
      ngram->ReserveGather(Tw * c.ple_heads);
  }
  if (options.kvarn && c.head_dim != hip::kKvarnHeadDim) {
    AssignError(error_msg, "KVarN needs 256-wide attention heads");
    return nullptr;
  }
  s.expert_counts = Alloc<std::uint32_t>(a, c.num_experts, error_msg);
  s.routed_bounds = Alloc<std::int32_t>(a, c.num_experts + 1, error_msg);
  s.routed_cursors = Alloc<std::int32_t>(a, c.num_experts, error_msg);
  // Buffers with a row per pass token, whole at the narrow width.
  if (!e->CarveRows(
          s, e->narrow_extras_, static_cast<std::uint32_t>(T),
          [&](std::size_t bytes) -> void* {
            return Alloc<std::uint8_t>(a, bytes, error_msg);
          },
          error_msg))
    return nullptr;
  s.logits =
      f32(static_cast<std::size_t>(e->options_.max_logit_rows) * c.vocab_size);
  {
    void* control = nullptr;
    void* tokens = nullptr;
    void* logits = nullptr;
    if (!Check(
            e->host_allocations_.Allocate(&control, sizeof(Session::Control)),
            "pinned control buffer", error_msg) ||
        !Check(
            e->host_allocations_.Allocate(&tokens, Tw * sizeof(std::int32_t)),
            "pinned token buffer", error_msg) ||
        !Check(
            e->host_allocations_.Allocate(
                &logits, static_cast<std::size_t>(e->options_.max_logit_rows) *
                             c.vocab_size * sizeof(float)),
            "pinned logits buffer", error_msg)) {
      return nullptr;
    }
    void* counts = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &counts, c.num_experts * sizeof(std::uint32_t)),
               "pinned expert counts", error_msg)) {
      return nullptr;
    }
    e->counts_host_ = static_cast<std::uint32_t*>(counts);
    void* tiles = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &tiles, 3 * RoutedTileCapacity(wide_slots, c) *
                               sizeof(std::int32_t)),
               "pinned routed tile map", error_msg)) {
      return nullptr;
    }
    e->tiles_host_ = static_cast<std::int32_t*>(tiles);
    e->control_host_ = static_cast<Session::Control*>(control);
    e->tokens_host_ = static_cast<std::int32_t*>(tokens);
    e->logits_host_ = static_cast<float*>(logits);
  }
  // The wide mixer route (F16 norm for the epilogue, tiled Q8 norm for the
  // W8A8 down projection) needs the four-stream geometry, 32-wide blocks and
  // a Q8_0 down projection.
  e->wide_mixer_ = route::HcWideMixerGeometry(c.hc_count, c.hidden_size) &&
                   !model.layers().empty() &&
                   model.layers()[0].hc_ffn.down.type == GgmlType::kQ8_0;
  // Draft selection and verification scratch: the MTP head's and every
  // drafter's verification (GreedyMtpPredictions, SampledMtpCandidates).
  if (e->verifies_drafts()) {
    s.mtp_argmax = Alloc<ArgmaxCandidate>(a, kArgmaxParts, error_msg);
    s.mtp_token = Alloc<std::int32_t>(a, 1, error_msg);
    s.draft_head_ids =
        Alloc<std::int32_t>(a, Scratch::kDraftHeadRows, error_msg);
    s.draft_sketch_counters = Alloc<std::uint32_t>(a, 2, error_msg);
    const auto candidate_ids = std::max<std::size_t>(
        MtpCandidateWorkspaceSize(c.vocab_size),
        e->options_.max_speculative * kArgmaxParts *
            sizeof(PenaltyArgmaxCandidate) / sizeof(std::uint32_t));
    s.mtp_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    s.mtp_scratch_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    // Final selection consumes intermediate IDs before writing its scores.
    // Pack those scores behind the 64 returned IDs for one host transfer.
    s.mtp_scores = reinterpret_cast<float*>(s.mtp_ids + kMtpCandidates);
    if (!Check(e->host_allocations_.Allocate(&e->mtp_token_host_,
                                             sizeof(std::int32_t)),
               "pinned draft token", error_msg) ||
        !Check(e->host_allocations_.Allocate(&e->mtp_candidates_host_,
                                             sizeof(MtpCandidateLogits)),
               "pinned draft candidates", error_msg)) {
      return nullptr;
    }
    std::construct_at(e->mtp_candidates_host_);
    e->mtp_candidates_host_->size =
        std::min<std::size_t>(c.GenerationVocabSize(), kMtpCandidates);
    const auto rows = std::min<std::size_t>(7, e->options_.max_speculative - 1);
    if (rows != 0) {
      e->verification_ids_ = Alloc<std::uint32_t>(
          a, rows * MtpCandidateWorkspaceSize(c.vocab_size), error_msg);
      e->verification_scratch_ids_ = Alloc<std::uint32_t>(
          a, rows * MtpCandidateWorkspaceSize(c.vocab_size), error_msg);
      const auto candidates = rows * (kMtpCandidates + kCompactPenaltyLimit);
      e->verification_candidates_ =
          Alloc<sampling::LogitCandidate>(a, candidates, error_msg);
      if (!Check(e->host_allocations_.Allocate(
                     &e->verification_candidates_host_,
                     candidates * sizeof(sampling::LogitCandidate)),
                 "pinned verification candidates", error_msg) ||
          !Check(hip::AllocateDevice(&e->verification_penalties_,
                                     rows * kCompactPenaltyLimit *
                                         sizeof(sampling::TokenPenalty)),
                 "verification penalties", error_msg))
        return nullptr;
      e->verification_penalty_capacity_ = rows * kCompactPenaltyLimit;
      e->verification_penalty_host_.reserve(e->verification_penalty_capacity_);
    }
  }
  for (void* p : a) {
    if (p == nullptr) {
      return nullptr;
    }
  }
  e->narrow_s_ = s;
  e->UseRows(e->narrow_s_, e->narrow_extras_, e->options_.max_batch);
  if (e->scratch_arena_) {
    // The wide set shares every other buffer; its rows are carved densely
    // from the reserved address space and take memory only when mapped.
    e->wide_s_ = s;
    std::string reason;
    if (!e->CarveRows(
            e->wide_s_, e->wide_extras_, e->wide_pass_rows_,
            [&](std::size_t bytes) {
              return e->scratch_arena_->Take(bytes, &reason, kArenaAlignment);
            },
            &reason)) {
      e->scratch_arena_.reset();
      e->wide_pass_rows_ = 0;
      // Pinned staging keeps its wide size; sessions' rings need not.
      e->max_pass_rows_ = e->options_.max_batch;
      e->wide_unavailable_ = "carve_failed:" + reason;
      e->wide_s_ = {};
      e->wide_extras_ = {};
    }
  }
  if (!e->CalibrateDecodeOverlap(error_msg))
    return nullptr;
  // The weight prefetch adds cross-stream dependencies of the same kind as
  // the shared-expert overlap; where those cost more than the overlap saves
  // (upstream #1107), the prefetch would too. EXL3 (nothing measured) stays
  // off until a GPU A/B on c03 qualifies it.
  e->decode_prefetch_ = e->decode_overlap_;
  return e;
}

bool Executor::CarveRows(Scratch& s, RowExtras& extras, std::uint32_t rows,
                         const std::function<void*(std::size_t)>& allocate,
                         std::string* error_msg) const {
  const Config& c = config();
  const DeviceModel& model = *model_;
  const std::size_t T = rows;
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  bool ok = true;
  const auto bytes = [&](std::size_t count) {
    void* p = allocate(std::max<std::size_t>(1, count));
    ok = ok && p != nullptr;
    return p;
  };
  const auto f32 = [&](std::size_t n) {
    return static_cast<float*>(bytes(n * sizeof(float)));
  };
  const auto i32 = [&](std::size_t n) {
    return static_cast<std::int32_t*>(bytes(n * sizeof(std::int32_t)));
  };
  const auto u16 = [&](std::size_t n) {
    return static_cast<std::uint16_t*>(bytes(n * sizeof(std::uint16_t)));
  };
  extras = {};
  if (format_.exl3_weights) {
    const auto width = std::max(
        {c.hidden_size, c.SsmValueDim(), c.AttentionQDim(), c.expert_ff});
    extras.exl3_rotated_elements = std::max(T, std::size_t{64}) * width;
    extras.exl3_rotated = f32(extras.exl3_rotated_elements);
    extras.exl3_slice_elements = std::max(T, std::size_t{64}) *
                                 (c.indexer_heads + 1) * c.indexer_head_dim;
    extras.exl3_slice = f32(extras.exl3_slice_elements);
    if (T >= 512 && exl3_shared_workspace_.rotations != nullptr) {
      extras.shared_elements = T * std::max(std::size_t{2} * c.hidden_size,
                                            std::size_t{c.shared_expert_ff});
      extras.shared_input = u16(extras.shared_elements);
    }
    Exl3PrefillLayout layout;
    if (!PlanExl3Prefill(c, rows, &layout, error_msg))
      return false;
    auto& pp = extras.prefill;
    pp.max_assignments = layout.assignments;
    pp.max_buckets = layout.buckets;
    const std::size_t A = layout.assignments;
    pp.offsets = static_cast<std::uint32_t*>(
        bytes((std::size_t{c.num_experts} + 1) * sizeof(std::uint32_t)));
    pp.slots = i32(A);
    pp.buckets = static_cast<Exl3ExpertBucket*>(
        bytes(std::size_t{layout.buckets} * sizeof(Exl3ExpertBucket)));
    pp.bucket_count = static_cast<std::uint32_t*>(bytes(sizeof(std::uint32_t)));
    pp.input = u16(A * std::max(c.hidden_size, c.expert_ff));
    // Gate/up borrow the current stage view at dispatch. Packed out must
    // remain separate from stage down_e, which receives the scattered rows.
    pp.out = f32(A * c.hidden_size);
    pp.down_exponents = i32(A);
    pp.inverse = i32(A);
  }
  s.tokens = i32(T);
  s.x_half = u16(T * half_input_cols_);
  s.x_q8t = bytes(Q8TiledBytes(T, model.max_q8_cols()));
  s.res = f32(T * hc_dim);
  s.xn = f32(T * hc_dim);
  s.xn_half = static_cast<__half*>(bytes(T * hc_dim * sizeof(__half)));
  s.xn_q8t = bytes(Q8TiledBytes(T, hc_dim));
  s.lo = f32(T * c.hc_low_rank);
  s.mixed = f32(T * hidden);
  s.inject = f32(T * c.hc_count * HcInjectParts(hidden));
  s.block_out = f32(T * hidden);
  s.hc_defer_w = f32(T * c.hc_count);
  s.xn_scale = f32(T * c.hc_count);
  const std::size_t linear_projection = std::max<std::size_t>(
      c.SsmConvChannels() + c.SsmValueDim(), c.ple_layer >= 0 ? hc_dim : 0);
  const std::size_t linear_floats =
      T * (linear_projection + 2 * c.ssm_num_v_heads + 2 * c.SsmKeyDim() +
           2 * c.SsmValueDim()) +
      (T + c.ssm_conv_kernel) * c.SsmConvChannels();
  const std::size_t attention_floats =
      T *
      (5 * c.AttentionQDim() + 4 * c.AttentionKvDim() +
       c.indexer_heads * c.indexer_head_dim + c.indexer_head_dim + mask_words_);
  const std::size_t expert_floats = slots * (2 * c.expert_ff + hidden);
  // Linear/full attention and routed experts run sequentially on stream_.
  // Their intermediates die before the next stage, including batched rows,
  // MTP catch-up and the deferred MoE epilogue consumed by Combine. Keep
  // stable addresses for graph replay without reserving all three stages.
  float* const stage =
      f32(std::max({linear_floats, attention_floats, expert_floats,
                    T * (linear_projection + hc_dim)}));
  if (stage == nullptr)
    return false;
  // Mixer gates die before attention/experts start. PLE also uses this
  // buffer as its key, so keep it beyond PLE's gated output at stage.
  s.hc_gate = stage + T * linear_projection;
  float* cursor = stage;
  const auto take = [&](std::size_t count) {
    float* result = cursor;
    cursor += count;
    return result;
  };
  // Stacked and separate SSM projections are mutually exclusive. MTP's
  // projected embedding is consumed before attention and reuses this space.
  s.qkvz = take(T * linear_projection);
  s.qkv = s.qkvz;
  s.z = s.qkvz + T * c.SsmConvChannels();
  s.alpha_beta = take(T * 2 * c.ssm_num_v_heads);
  s.conv_scratch = take((T + c.ssm_conv_kernel) * c.SsmConvChannels());
  s.qn = take(T * c.SsmKeyDim());
  s.kn = take(T * c.SsmKeyDim());
  s.gdn_raw = take(T * c.SsmValueDim());
  s.gdn_out = take(T * c.SsmValueDim());
  cursor = stage;
  s.qg = take(T * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim()));
  s.q = take(T * c.AttentionQDim());
  s.attn_gate = take(T * c.AttentionQDim());
  s.k = take(T * c.AttentionKvDim());
  s.v = take(T * c.AttentionKvDim());
  s.iq = take(T * c.indexer_heads * c.indexer_head_dim);
  s.ik = take(T * c.indexer_head_dim);
  s.mask = reinterpret_cast<std::uint32_t*>(take(T * mask_words_));
  s.ctx = take(T * c.AttentionQDim());
  if (c.ple_layer >= 0) {
    // PLE finishes before this layer's mixer/SSM. Its gate consumes key
    // and query before normalization/convolution reuse those two buffers.
    // The gated input stays separate until PleInject consumes both outputs.
    s.ple_key = s.hc_gate;
    s.ple_value = s.block_out;
    s.ple_query = s.xn;
    s.ple_gated = s.qkvz;
    s.ple_norm = s.hc_gate;
    s.ple_conv = s.xn;
  }
  if (options_.kvarn) {
    // A prompt chunk stages the FP16 rows of its first cell before it too.
    const std::size_t staging =
        (std::size_t{T} + kKvarnCellTokens) * std::size_t{c.AttentionKvDim()};
    extras.kvarn_k = static_cast<__half*>(bytes(staging * sizeof(__half)));
    extras.kvarn_v = static_cast<__half*>(bytes(staging * sizeof(__half)));
  }
  s.router = f32(T * (c.num_experts + 1));
  s.ids = i32(slots);
  const std::size_t compact = RoutedCompactRows(slots, c.num_experts);
  s.rows_token = i32(compact);
  s.rows_slot = i32(compact);
  s.routed_tiles = i32(3 * RoutedTileCapacity(slots, c));
  s.weights = f32(slots);
  cursor = stage;
  s.gate_e = take(slots * c.expert_ff);
  s.up_e = take(slots * c.expert_ff);
  s.down_e = take(slots * hidden);
  s.shexp_gate = f32(T * c.shared_expert_ff);
  s.shexp_up = f32(T * c.shared_expert_ff);
  s.shexp_out = f32(T * hidden);
  s.shexp_half =
      static_cast<__half*>(bytes(T * c.shared_expert_ff * sizeof(__half)));
  if (model.has_mtp()) {
    // The trunk's kept rows are session-owned. Its transient residual and
    // mixer buffers are free while MTP constructs its input. The split
    // projections consume h/embd before the first mixer rewrites xn/mixed.
    s.mtp_h = s.xn;
    s.mtp_embd = s.mixed;
    s.mtp_eproj = s.qkvz;
    s.mtp_res = s.res;
  }
  return ok;
}

void Executor::UseRows(const Scratch& scratch, const RowExtras& extras,
                       std::uint32_t rows) const {
  // exl3_ and the workspaces are read through const members by the dense
  // routes; their row pointers change only between passes.
  auto& self = const_cast<Executor&>(*this);
  self.exl3_.projection.rotated = extras.exl3_rotated;
  self.exl3_.projection.rotated_elements = extras.exl3_rotated_elements;
  self.exl3_.slice = extras.exl3_slice;
  self.exl3_.slice_elements = extras.exl3_slice_elements;
  self.exl3_shared_workspace_.input = extras.shared_input;
  self.exl3_shared_workspace_.elements = extras.shared_elements;
  self.exl3_prefill_ = extras.prefill;
  self.kvarn_staging_k_ = extras.kvarn_k;
  self.kvarn_staging_v_ = extras.kvarn_v;
  scratch_rows_ = rows;
  UseScratch(scratch);
  // Producer-readiness caches match by address. The wide set keeps its
  // addresses across unmap and remap but not its contents, so a stale match
  // would skip staging: forget them when the set changes.
  staging_.exl3_rotated = {};
  staging_.xn_q8_ready = {};
  staging_.mixed_q8_ready = {};
  staging_.shexp_half_ready = false;
}

bool Executor::WidePassesMapped() const noexcept {
  return scratch_arena_ && scratch_arena_->transient_mapped();
}

std::size_t Executor::WidePassBytes() const noexcept {
  return scratch_arena_ ? scratch_arena_->transient_bytes() : 0;
}

Executor::WideDecision Executor::AcquireWidePasses(
    std::uint64_t host_available) const {
  WideDecision decision;
  decision.host_available = host_available;
  if (!scratch_arena_) {
    decision.refused = wide_unavailable_;
    return decision;
  }
  decision.bytes = scratch_arena_->transient_bytes();
  if (scratch_arena_->transient_mapped()) {
    decision.mapped = decision.was_mapped = true;
    return decision;
  }
  // The wide set plus room for what the pass maps itself (its K/V rows,
  // checkpoint and pooled pages) must fit the device heap and leave the
  // host its floor; mapping never evicts the RAM cache or waits.
  const std::size_t need = decision.bytes + kWidePassSpare;
  std::size_t total_bytes = 0;
  if (hipMemGetInfo(&decision.device_free, &total_bytes) != hipSuccess) {
    (void)hipGetLastError();
    decision.refused = "device_query_failed";
    return decision;
  }
  if (decision.device_free < need) {
    decision.refused = "device_memory";
    return decision;
  }
  if (host_available < kWidePassHostFloor + need) {
    decision.refused = "host_memory";
    return decision;
  }
  const auto started = std::chrono::steady_clock::now();
  std::string error;
  if (!scratch_arena_->MapTransient(&error)) {
    decision.refused = "map_failed:" + error;
    return decision;
  }
  // Fresh pages hold whatever the driver left there; the narrow set was
  // zeroed once when allocated. Clear the wide set before its first pass.
  if (hipMemsetAsync(scratch_arena_->base(), 0, scratch_arena_->carved_bytes(),
                     stream_) != hipSuccess ||
      hipStreamSynchronize(stream_) != hipSuccess) {
    (void)hipGetLastError();
    scratch_arena_->ReleaseTransient();
    decision.refused = "clear_failed";
    return decision;
  }
  decision.map_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - started)
                        .count();
  decision.mapped = true;
  return decision;
}

std::size_t Executor::ReleaseWidePasses() const {
  if (!scratch_arena_ || !scratch_arena_->transient_mapped() ||
      wide_pass_running_)
    return 0;
  // Nothing reads the wide set once the pass that used it returned; only
  // the shared pinned n-gram buffer outlives it, for the next prefetch.
  // Unmapping waits for in-flight GPU work; drain this executor's streams
  // first so no queued kernel of a failed pass touches an unmapped page.
  (void)hipStreamSynchronize(stream_);
  (void)hipStreamSynchronize(side_stream_);
  (void)hipGetLastError();
  const std::size_t bytes = scratch_arena_->transient_bytes();
  scratch_arena_->ReleaseTransient();
  return bytes;
}

hip::KvBlockGeometry Executor::KvGeometry(core::SessionMode mode,
                                          std::uint32_t context) const {
  return SessionKvPlanes(config(),
                         mode == core::SessionMode::kSpeculative && has_mtp(),
                         options_.kvarn, context, options_.kvarn_bits)
      .geometry;
}

std::optional<std::uint32_t> Executor::DFlashTapSlot(
    std::uint32_t il) const noexcept {
  const auto& layers = options_.dflash_layers;
  const auto it = std::lower_bound(layers.begin(), layers.end(), il);
  if (it == layers.end() || *it != il)
    return std::nullopt;
  return static_cast<std::uint32_t>(it - layers.begin());
}

void Executor::CaptureDFlashTaps(std::uint32_t il, const float* res,
                                 std::uint32_t first,
                                 std::uint32_t rows) const {
  const auto slot = DFlashTapSlot(il);
  if (!slot || rows == 0)
    return;
  const Config& c = config();
  const std::size_t width = options_.dflash_layers.size() * c.hidden_size;
  HcStreamMean(res + std::size_t{first} * c.HcDim(),
               dflash_taps_ + std::size_t{*slot} * c.hidden_size, rows,
               c.hidden_size, c.hc_count, width, stream_);
}

std::unique_ptr<Session> Executor::CreateSession(
    core::SessionMode mode, std::uint32_t max_context, std::string* error_msg,
    std::shared_ptr<hip::KvBlockPool> pool) const {
  std::unique_ptr<Session> s(new Session());
  s->owner_ = this;
  // A speculative session drafts with the MTP predictor, or with a DFlash-2
  // drafter outside the executor (its passes capture the taps).
  s->mtp_enabled_ = mode == core::SessionMode::kSpeculative && has_mtp();
  s->dflash_taps_ = mode == core::SessionMode::kSpeculative &&
                    !options_.dflash_layers.empty();
  if (mode == core::SessionMode::kSpeculative && !s->mtp_enabled_ &&
      !s->dflash_taps_) {
    AssignError(error_msg, "speculative session requires a loaded drafter");
    return nullptr;
  }
  const Config& c = config();
  if (max_context == 0 || max_context > context_capacity_) {
    AssignError(error_msg, "session context exceeds the model context");
    return nullptr;
  }
  s->max_context_ = max_context;
  // Before sparse attention starts, pooling can lag by indexer_top_k
  // rows. Afterwards only an incomplete block precedes the current batch.
  // Completed block keys remain in block_k; their raw rows are dead.
  s->index_capacity_ = IndexerCapacity(c, max_pass_rows_, max_context);
  s->linear_.resize(c.num_layers);
  s->attention_.resize(c.num_layers);
  auto& a = s->allocations_;
  if (c.compress_ratio != kKvPooledRatio) {
    AssignError(error_msg, "pooled indexer keys need a ratio of 4");
    return nullptr;
  }
  const auto layout = SessionKvPlanes(c, s->mtp_enabled_, options_.kvarn,
                                      max_context, options_.kvarn_bits);
  const auto& logical = layout.geometry;
  if (pool &&
      !std::ranges::equal(pool->geometry().planes(), logical.planes())) {
    AssignError(error_msg, "qwen4exp KV pool has incompatible planes");
    return nullptr;
  }
  s->kv_pool_ = std::move(pool);
  const auto& kv = s->kv_pool_ ? s->kv_pool_->geometry() : logical;
  // The attention kernels keep a layer's token row (KvRow) and a KVarN
  // record row (KvarnSource: plane row << 7 in 30 bits) in 32 bits.
  if (std::uint64_t{kv.blocks()} * hip::kKvBlockTokens >
          (std::uint64_t{1} << 32) ||
      std::uint64_t{kv.blocks()} * hip::kKvarnGroupsPerBlock >=
          (std::uint64_t{1} << 23)) {
    AssignError(error_msg, "qwen4exp KV pool has too many blocks");
    return nullptr;
  }
  auto* kv_rows = s->kv_pool_ ? static_cast<std::byte*>(s->kv_pool_->data())
                              : Alloc<std::byte>(a, kv.bytes(), error_msg,
                                                 &s->allocated_bytes_);
  auto* kv_table = Alloc<std::uint32_t>(a, logical.blocks(), error_msg,
                                        &s->allocated_bytes_);
  if (kv_rows == nullptr || kv_table == nullptr)
    return nullptr;
  if (s->kv_pool_) {
    s->kv_blocks_.reserve(logical.blocks());
    if (!Check(
            s->kv_table_host_owner_.Allocate(
                &s->kv_table_host_, logical.blocks() * sizeof(std::uint32_t)),
            "KV host block table", error_msg))
      return nullptr;
  } else {
    std::vector<std::uint32_t> identity(logical.blocks());
    for (std::uint32_t b = 0; b < logical.blocks(); ++b)
      identity[b] = b;
    if (!Check(hipMemcpy(kv_table, identity.data(),
                         identity.size() * sizeof(std::uint32_t),
                         hipMemcpyHostToDevice),
               "KV block table", error_msg))
      return nullptr;
  }
  const auto plane_layer = [&](std::size_t plane, std::uint32_t slot) {
    return kv_rows + kv.plane_offset(plane) + slot * kv.layer_pitch(plane);
  };
  s->kv_table_ = kv_table;
  // Kernels read the block table only when it is not the identity: without a
  // pool the rows are contiguous, and a null table makes every K/V, record
  // and pooled-key lookup the position itself (KvRow, KvarnRecordOffset,
  // PooledRow), with no table load in the attention loops (FN-F: the WMMA
  // prefill tile and the decode key rows paid for these reads at depth).
  const std::uint32_t* const kernel_table = s->kv_pool_ ? kv_table : nullptr;
  const std::uint32_t attention_layers =
      c.num_layers / c.full_attention_interval;
  const std::size_t fp16_layer =
      std::size_t{kKvarnPlaneTokens} * c.AttentionKvDim();
  s->state_format_ = options_.recurrent_state;
  if (options_.kvarn) {
    s->kvarn_ = true;
    s->kvarn_bits_ = options_.kvarn_bits;
    s->kvarn_fp16_ =
        Alloc<__half>(a, KvarnFp16Elements(c), error_msg, &s->allocated_bytes_);
    if (s->kvarn_fp16_ == nullptr)
      return nullptr;
    s->kvarn_records_ =
        reinterpret_cast<std::uint8_t*>(plane_layer(layout.records, 0));
    s->kvarn_records_pitch_ = kv.layer_pitch(layout.records);
  }
  std::uint32_t kv_slot = 0;
  const std::size_t conv_elems = c.ConvHistoryElements();
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (c.IsLinearLayer(il)) {
      auto& l = s->linear_[il];
      l.conv_state =
          Alloc<float>(a, conv_elems, error_msg, &s->allocated_bytes_);
      l.state = Alloc<std::uint8_t>(a, GdnStateBytes(), error_msg,
                                    &s->allocated_bytes_);
      // The chained state's update rows (GdnChainWords), for the
      // session's life: captured graphs keep their address.
      l.ring = Alloc<float>(
          a,
          std::size_t{kGdnChainSlots} *
              GdnRollbackRecordFloats(c.ssm_num_k_heads, c.ssm_num_v_heads,
                                      c.ssm_head_dim),
          error_msg, &s->allocated_bytes_);
    } else {
      auto& at = s->attention_[il];
      if (layout.fp16_trunk) {
        at.k_cache =
            reinterpret_cast<__half*>(plane_layer(layout.keys, kv_slot));
        at.v_cache =
            reinterpret_cast<__half*>(plane_layer(layout.values, kv_slot));
      } else {
        at.kvarn_k = s->kvarn_fp16_ + kv_slot * fp16_layer;
        at.kvarn_v = s->kvarn_fp16_ + (attention_layers + kv_slot) * fp16_layer;
        at.kvarn_records =
            s->kvarn_records_ + std::size_t{kv_slot} * s->kvarn_records_pitch_;
        at.kvarn_pass = &s->kvarn_pass_;
      }
      at.block_k =
          reinterpret_cast<__half*>(plane_layer(layout.pooled, kv_slot));
      at.kv_blocks = kernel_table;
      ++kv_slot;
      at.index_k = Alloc<float>(
          a, static_cast<std::size_t>(s->index_capacity_) * c.indexer_head_dim,
          error_msg, &s->allocated_bytes_);
      at.index_capacity = s->index_capacity_;
    }
  }
  if (c.ple_layer >= 0) {
    const std::size_t hist =
        static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
    s->ple_history_ = Alloc<float>(a, hist, error_msg, &s->allocated_bytes_);
  }
  s->control_ = Alloc<Session::Control>(a, 1, error_msg, &s->allocated_bytes_);
  if (s->mtp_enabled_) {
    // Wide copy verification keeps every row for the draft catch-up.
    s->mtp_.target_hidden =
        Alloc<float>(a,
                     static_cast<std::size_t>(
                         std::max(options_.max_speculative, max_copy_rows())) *
                         c.HcDim(),
                     error_msg, &s->allocated_bytes_);
    // The draft block's FP16 K/V follow the trunk's FP16 layers, or are the
    // only FP16 layer of a KVarN session.
    const std::uint32_t draft_slot = layout.fp16_trunk ? kv_slot : 0;
    s->mtp_.k_cache =
        reinterpret_cast<__half*>(plane_layer(layout.keys, draft_slot));
    s->mtp_.v_cache =
        reinterpret_cast<__half*>(plane_layer(layout.values, draft_slot));
    s->mtp_.block_k =
        reinterpret_cast<__half*>(plane_layer(layout.pooled, kv_slot));
    s->mtp_.kv_blocks = kernel_table;
    s->mtp_.index_k =
        Alloc<float>(a, std::size_t{s->index_capacity_} * c.indexer_head_dim,
                     error_msg, &s->allocated_bytes_);
    s->mtp_.h = Alloc<float>(a, c.HcDim(), error_msg, &s->allocated_bytes_);
    if (!model_->draft_output().empty()) {
      s->mtp_.draft_rows = Alloc<std::uint8_t>(
          a,
          std::size_t{kMtpDraftExtraRows} * model_->output_row_bytes() + 4096,
          error_msg, &s->allocated_bytes_);
      s->mtp_.draft_ids = Alloc<std::int32_t>(a, kMtpDraftExtraRows, error_msg,
                                              &s->allocated_bytes_);
    }
  }
  for (void* p : a) {
    if (p == nullptr) {
      return nullptr;
    }
  }
  // The zero fills above run on the null stream; nothing may read the new
  // buffers until they have landed.
  if (!Check(hipDeviceSynchronize(), "session init", error_msg)) {
    return nullptr;
  }
  // The table starts with the special tokens; every other slot is empty.
  if (s->mtp_.draft_rows != nullptr &&
      (!ClearDraftRows(*s, 0, error_msg) ||
       !AppendDraftRows(*s, 0, model_->draft_specials(), error_msg) ||
       !Check(hipStreamSynchronize(stream_), "draft table init", error_msg))) {
    return nullptr;
  }
  return s;
}

void Executor::FlushKvarnGroups(const Session& session, std::uint32_t first,
                                std::uint32_t groups) const {
  const Config& c = config();
  const std::uint32_t attention = c.num_layers / c.full_attention_interval;
  const std::size_t layer = std::size_t{kKvarnPlaneTokens} * c.AttentionKvDim();
  KvarnQuantizeGroups(
      session.kvarn_fp16_, session.kvarn_fp16_ + std::size_t{attention} * layer,
      layer, session.kvarn_records_, session.kvarn_records_pitch_,
      session.kv_pool_ ? session.kv_table_ : nullptr, c.num_kv_heads, attention,
      first, groups, stream_, kKvarnRingRows, options_.kvarn_bits);
}

bool Executor::PlanKvarn(Session& session, std::uint32_t start, std::uint32_t n,
                         std::string* error_msg) const {
  KvarnPass pass{.start = start, .rows = n};
  // Every prompt pass is a prompt chunk, however short (a cache boundary's
  // tail, a budget's remainder): its rows then run the fused prefill kernel
  // with the same record ranges whatever the split (KvarnSource).
  if (n <= hip::kKvarnMaxPassRows && !prefill_phase) {
    const auto plan =
        hip::PlanKvarnPass(session.kvarn_tail_, start, n, kKvarnRingTokens);
    if (!plan.error.empty()) {
      AssignError(error_msg, std::string(plan.error));
      return false;
    }
    FlushKvarnGroups(session, plan.first_group, plan.groups);
    pass.flushed_end = plan.flushed_end;
  } else {
    const auto plan =
        hip::PlanKvarnPrefill(session.kvarn_tail_, start, n, kKvarnRingTokens);
    if (!plan.error.empty()) {
      AssignError(error_msg, std::string(plan.error));
      return false;
    }
    // The chunk's lead (its cell's rows before it) must still be in the ring.
    if (start < session.kvarn_tail_.written_end &&
        KvarnHeldStart(start) + kKvarnRingTokens <
            session.kvarn_tail_.written_end) {
      AssignError(error_msg,
                  "KVarN cannot rewind into a cell whose FP16 rows the tail "
                  "ring no longer holds");
      return false;
    }
    FlushKvarnGroups(session, plan.first_group, plan.groups);
    pass.prefill = true;
    // Staging starts at the chunk's cell: the rows before the chunk in that
    // cell lead (from the sink and the ring), since its first rows read them
    // in FP16 (KvarnSource). A chunk in the first cell stages from position
    // 0 and stores its sink rows afterwards.
    pass.staging_first = KvarnCellStart(start);
    // The groups before plan.target are records already (flushed above).
    pass.quant_first = plan.target;
    pass.flushed_end = plan.flushed_end;
    if (start + n - pass.staging_first >
        std::size_t{scratch_rows_} + kKvarnCellTokens) {
      AssignError(error_msg, "KVarN prompt chunk exceeds its staging rows");
      return false;
    }
  }
  session.kvarn_pass_ = pass;
  return true;
}

bool Executor::FinishKvarn(Session& session, std::string* error_msg) const {
  const auto& pass = session.kvarn_pass_;
  const std::uint32_t end = pass.start + pass.rows;
  session.kvarn_tail_.flushed_end = pass.flushed_end;
  session.kvarn_tail_.written_end =
      std::max(session.kvarn_tail_.written_end, end);
  // A pass ending exactly at a group end quantizes that group now, so the
  // records of every committed state reach its group floor (snapshots).
  if (!pass.prefill && KvarnEndsGroup(end) && pass.flushed_end < end) {
    FlushKvarnGroups(session, (end >> hip::kKvarnGroupShift) - 1, 1);
    session.kvarn_tail_.flushed_end = end;
    // The forward already synchronized; a snapshot capture right after it
    // copies these records on its own stream, so they must be complete.
    return Check(hipStreamSynchronize(stream_), "KVarN flush", error_msg);
  }
  return Check(hipGetLastError(), "KVarN flush", error_msg);
}

bool Executor::EnsureRollback(Session& session, std::uint32_t depth,
                              std::string* error_msg) const {
  if (depth <= session.rollback_depth_)
    return true;
  if (depth >= options_.max_speculative ||
      depth > std::size(session.ple_snapshots_.rows) ||
      session.spec_tokens_ != 0) {
    AssignError(error_msg, "invalid rollback allocation depth");
    return false;
  }
  const auto& c = config();
  const std::size_t conv = c.ConvHistoryElements();
  const std::size_t linear = c.LinearLayerCount();
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  session.rollback_allocations_.reserve(depth);
  session.ngram_snapshots_.resize(depth);
  for (auto row = session.rollback_depth_; row < depth; ++row) {
    const auto state = GdnRollbackRowFloats(row, c.ssm_num_k_heads,
                                            c.ssm_num_v_heads, c.ssm_head_dim);
    const auto bytes = (linear * (conv + state) + ple) * sizeof(float);
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, bytes), "rollback allocation",
               error_msg))
      return false;
    session.rollback_allocations_.push_back(allocation);
    session.rollback_bytes_ += bytes;
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      session.linear_[il].conv_snapshots.rows[row] = next;
      next += conv;
      session.linear_[il].state_snapshots.rows[row] = next;
      next += state;
    }
    if (ple != 0) {
      session.ple_snapshots_.rows[row] = next;
    }
    session.rollback_depth_ = row + 1;
  }
  return true;
}

std::size_t Executor::SessionBytes(
    core::SessionMode mode, std::uint32_t max_context,
    std::uint32_t rollback_depth) const noexcept {
  const auto& c = config();
  const std::size_t attention = c.num_layers / c.full_attention_interval;
  const std::size_t linear = c.num_layers - attention;
  const std::size_t conv = c.ConvHistoryElements();
  const std::size_t state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  // K/V/pooled rows and the block table (CreateSession); the raw indexer
  // rings stay per layer.
  const auto kv_layout =
      SessionKvPlanes(c, mode == core::SessionMode::kSpeculative && has_mtp(),
                      options_.kvarn, max_context, options_.kvarn_bits);
  const std::size_t kv_blocks =
      kv_layout.geometry.bytes() +
      std::size_t{kv_layout.geometry.blocks()} * sizeof(std::uint32_t) +
      (options_.kvarn ? KvarnFp16Elements(c) * sizeof(__half) : 0);
  const std::size_t index =
      std::size_t{IndexerCapacity(c, max_pass_rows_, max_context)} *
      c.indexer_head_dim * sizeof(float);
  const auto rollback_state =
      rollback_depth == 0
          ? 0
          : GdnRollbackRowFloats(0, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                 c.ssm_head_dim) +
                (rollback_depth - 1) *
                    GdnRollbackRowFloats(1, c.ssm_num_k_heads,
                                         c.ssm_num_v_heads, c.ssm_head_dim);
  // MTP keeps every verified trunk hidden row (target_hidden: the verifier
  // width, or a wide copy's) plus the draft block's own row (h).
  const std::size_t hidden_rows =
      std::size_t{std::max(options_.max_speculative, max_copy_rows())} + 1;
  // The chained state's ring (Session::LinearState::ring), every mode.
  const std::size_t ring =
      std::size_t{kGdnChainSlots} * GdnRollbackRecordFloats(c.ssm_num_k_heads,
                                                            c.ssm_num_v_heads,
                                                            c.ssm_head_dim);
  return ((linear * conv + ple) * (rollback_depth + 1) +
          linear * (rollback_state + ring)) *
             sizeof(float) +
         linear * state * GdnStateElementBytes(options_.recurrent_state) +
         kv_blocks + attention * index + sizeof(Session::Control) +
         // The MTP predictor's state (CreateSession: mtp_enabled_ only).
         (mode == core::SessionMode::kSpeculative && has_mtp()
              ? index + hidden_rows * c.HcDim() * sizeof(float) +
                    (model_->draft_output().empty()
                         ? 0
                         : std::size_t{kMtpDraftExtraRows} *
                                   (model_->output_row_bytes() +
                                    sizeof(std::int32_t)) +
                               4096)
              : 0);
}

std::size_t Executor::DeferredScratchBytes() const {
  const auto& c = config();
  std::size_t bytes = batch_logits_ == nullptr
                          ? std::size_t{kBatchSessions} *
                                std::min(kDecodeRows, options_.max_logit_rows) *
                                c.vocab_size * sizeof(float)
                          : 0;
  const auto linear = c.LinearLayerCount();
  const auto conv = c.ConvHistoryElements();
  const auto state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const auto ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const auto mutable_bytes =
      (linear * conv + ple) * sizeof(float) +
      linear * state * GdnStateElementBytes(options_.recurrent_state);
  if (!checkpoint_storage_) {
    bytes +=
        mutable_bytes + (has_mtp() ? std::size_t{options_.max_speculative} *
                                         c.HcDim() * sizeof(float)
                                   : 0);
  }
  // Rollback rows and the starting states of a wide copy verification's
  // later segments (ForwardWide), allocated on first use.
  const std::size_t wide_segments =
      (max_copy_rows() + kWideSegmentRows - 1) / kWideSegmentRows;
  if (wide_segments > 1 + wide_segments_.size())
    bytes += (wide_segments - 1 - wide_segments_.size()) * WideSegmentFloats() *
             sizeof(float);
  if (wide_segments > 1 && wide_state_.empty())
    bytes += WideStateBytes();
  // Committed spare blocks for captures, whether or not they exist yet.
  return bytes + SnapshotAllocator::SpareBytes(mutable_bytes);
}

std::size_t Executor::GdnStateBytes() const noexcept {
  const auto& c = config();
  return std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim *
         GdnStateElementBytes(options_.recurrent_state);
}

std::size_t Executor::WideStateBytes() const {
  const auto& c = config();
  const std::size_t linear = c.LinearLayerCount();
  // wide_state_ and wide_base_, then wide_conv_base_ and wide_ple_base_.
  const std::size_t conv = c.ConvHistoryElements() * sizeof(float);
  const std::size_t ple = c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} *
                                                 c.HcDim() * sizeof(float)
                                           : 0;
  return 2 * linear * GdnStateBytes() + linear * conv + ple;
}

std::size_t Executor::WideSegmentFloats() const {
  const auto& c = config();
  const std::size_t conv = c.ConvHistoryElements();
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows = kWideSegmentRows - 1;
  std::size_t floats = ple * (kRows + 1);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (!c.IsLinearLayer(il))
      continue;
    floats += conv * (kRows + 1);
    for (std::uint32_t row = 0; row < kRows; ++row)
      floats += GdnRollbackRowFloats(row, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                     c.ssm_head_dim);
  }
  return floats;
}

bool Executor::EnsureWideSegments(std::uint32_t segments,
                                  std::string* error_msg) const {
  if (segments == 0)
    return true;
  const auto& c = config();
  if (wide_controls_ == nullptr &&
      !Check(hip::AllocateDevice(&wide_controls_,
                                 std::size_t{kWideRows / kWideSegmentRows} *
                                     sizeof(Session::Control)),
             "wide verification controls", error_msg))
    return false;
  if (wide_state_.empty()) {
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, WideStateBytes()),
               "wide verification state", error_msg))
      return false;
    wide_allocations_.push_back(allocation);
    wide_state_.assign(c.num_layers, nullptr);
    wide_base_.assign(c.num_layers, nullptr);
    wide_conv_base_.assign(c.num_layers, nullptr);
    auto* next = reinterpret_cast<std::uint8_t*>(allocation);
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      wide_state_[il] = next;
      next += GdnStateBytes();
      wide_base_[il] = next;
      next += GdnStateBytes();
    }
    const std::size_t conv_bytes = c.ConvHistoryElements() * sizeof(float);
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      wide_conv_base_[il] = reinterpret_cast<float*>(next);
      next += conv_bytes;
    }
    wide_ple_base_ =
        c.ple_layer >= 0 ? reinterpret_cast<float*>(next) : nullptr;
  }
  const std::size_t conv = c.ConvHistoryElements();
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows = kWideSegmentRows - 1;
  static_assert(kRows == std::size(RollbackRows{}.rows));
  while (wide_segments_.size() < segments) {
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation,
                                   WideSegmentFloats() * sizeof(float)),
               "wide rollback allocation", error_msg))
      return false;
    wide_allocations_.push_back(allocation);
    WideSegment seg;
    seg.conv.resize(c.num_layers);
    seg.state.resize(c.num_layers);
    seg.conv_start.resize(c.num_layers, nullptr);
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      seg.conv_start[il] = next;
      next += conv;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.conv[il].rows[row] = next;
        next += conv;
        seg.state[il].rows[row] = next;
        next += GdnRollbackRowFloats(row, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                     c.ssm_head_dim);
      }
    }
    if (ple != 0) {
      seg.ple_start = next;
      next += ple;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.ple.rows[row] = next;
        next += ple;
      }
    }
    wide_segments_.push_back(std::move(seg));
  }
  return true;
}

bool Executor::SideCapturing() const {
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  return hipStreamIsCapturing(side_stream_, &status) == hipSuccess &&
         status != hipStreamCaptureStatusNone;
}

bool Executor::SideBranchAvailable() const noexcept {
  return !prefill_phase && side_stream_ != nullptr &&
         exl3_side_.projection.fast_counters != nullptr &&
         exl3_side_.slice != nullptr;
}

bool Executor::ForkSide(const std::function<bool()>& enqueue,
                        std::string* error_msg) const {
  if (!SideBranchAvailable() ||
      !Check(hipEventRecord(side_start_, stream_), "side branch fork",
             error_msg) ||
      !Check(hipStreamWaitEvent(side_stream_, side_start_, 0),
             "side branch wait", error_msg))
    return false;
  const hipStream_t main = stream_;
  // However the branch exits, later work returns to the main stream and
  // the side launches queued so far are joined (JoinSide).
  struct Restore {
    const Executor* executor;
    hipStream_t main;
    bool joined = false;
    bool Join() {
      executor->stream_ = main;
      executor->dense_exl3_ = nullptr;
      if (joined)
        return true;
      joined = true;
      if (hipEventRecord(executor->side_done_, executor->side_stream_) ==
          hipSuccess) {
        executor->side_pending_ = true;
        return true;
      }
      // Nothing to join: wait for the whole side stream instead (not while
      // a graph captures it).
      if (!executor->SideCapturing())
        (void)hipStreamSynchronize(executor->side_stream_);
      return false;
    }
    ~Restore() { (void)Join(); }
  } restore{this, main};
  stream_ = side_stream_;
  dense_exl3_ = &exl3_side_;
  ++side_branches_;
  const bool ok = enqueue();
  if (!restore.Join()) {
    AssignError(error_msg, "side branch join record failed");
    return false;
  }
  return ok;
}

std::size_t WeightBytes(const DeviceTensor& w) {
  if (w.exl3 != nullptr)
    return w.exl3->TrellisBytes();
  const std::size_t n = std::size_t{w.rows} * w.cols * w.experts;
  switch (w.type) {
    case GgmlType::kF32:
      return n * 4;
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return n * 2;
    case GgmlType::kQ8_0:
      return n / 32 * 34;
    case GgmlType::kQ5_1:
      return n / 32 * 24;
    case GgmlType::kIQ4_NL:
      return n / 32 * 18;
    case GgmlType::kQ4_K:
      return n / 256 * 144;
    case GgmlType::kQ5_K:
      return n / 256 * 176;
    case GgmlType::kQ6_K:
      return n / 256 * 210;
    default:
      return 0;
  }
}

void Executor::PrefetchWeights(std::uint32_t n_tokens, const DeviceTensor* a,
                               std::size_t a_bytes, const DeviceTensor* b,
                               std::size_t b_bytes) const {
  if (!decode_prefetch_ || !weight_prefetch_scope_ || prefill_phase ||
      n_tokens > kVecBatch)
    return;
  PrefetchRanges ranges;
  for (auto [w, bytes] : {std::pair{a, a_bytes}, std::pair{b, b_bytes}}) {
    if (w == nullptr || w->empty() || bytes == 0)
      continue;
    bytes = std::min(bytes, WeightBytes(*w)) / 16 * 16;
    if (bytes == 0)
      continue;
    // The kernel reads 16-byte words; device allocations are aligned far
    // more, so an unaligned start is skipped rather than read.
    if (reinterpret_cast<std::uintptr_t>(w->data) % 16 != 0)
      continue;
    ranges.data[ranges.count] = w->data;
    ranges.bytes[ranges.count++] = bytes;
  }
  if (ranges.count == 0)
    return;
  if (hipEventRecord(weight_prefetch_fork_, stream_) != hipSuccess ||
      hipStreamWaitEvent(weight_prefetch_stream_, weight_prefetch_fork_, 0) !=
          hipSuccess)
    return;
  PrefetchRangesKernelLaunch(ranges, kPrefetchBlocks, weight_prefetch_stream_);
  weight_prefetch_pending_ = true;
  assert(hipPeekAtLastError() == hipSuccess && "weight prefetch launch");
}

void Executor::ResetFusedCounters() const {
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(stream_, &status) != hipSuccess ||
      status != hipStreamCaptureStatusNone)
    return;
  if (router_fused_state_ != nullptr)
    (void)hipMemsetAsync(router_fused_state_, 0, RouterFusedStateBytes(),
                         stream_);
  if (gdn_fused_state_ != nullptr)
    (void)hipMemsetAsync(gdn_fused_state_, 0, GdnFusedStateBytes(), stream_);
  if (indexer_fused_state_ != nullptr)
    (void)hipMemsetAsync(indexer_fused_state_, 0, IndexerFusedStateBytes(),
                         stream_);
  if (indexer_side_fused_state_ != nullptr)
    (void)hipMemsetAsync(indexer_side_fused_state_, 0, IndexerFusedStateBytes(),
                         stream_);
  if (hc_fused_state_ != nullptr)
    (void)hipMemsetAsync(hc_fused_state_, 0, HcFusedStateBytes(), stream_);
  if (s_.draft_sketch_counters != nullptr)
    (void)hipMemsetAsync(s_.draft_sketch_counters, 0, 2 * sizeof(std::uint32_t),
                         stream_);
}

void Executor::JoinWeightPrefetch() const {
  if (!weight_prefetch_pending_)
    return;
  weight_prefetch_pending_ = false;
  if (hipEventRecord(weight_prefetch_done_, weight_prefetch_stream_) ==
          hipSuccess &&
      hipStreamWaitEvent(stream_, weight_prefetch_done_, 0) == hipSuccess)
    return;
  // Not while a graph captures the stream: capture cleanup discards it.
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(weight_prefetch_stream_, &status) == hipSuccess &&
      status == hipStreamCaptureStatusNone)
    (void)hipStreamSynchronize(weight_prefetch_stream_);
}

bool Executor::JoinSide(std::string* error_msg) const {
  if (!side_pending_)
    return true;
  const auto status = hipStreamWaitEvent(stream_, side_done_, 0);
  if (status != hipSuccess && !SideCapturing())
    (void)hipStreamSynchronize(side_stream_);
  side_pending_ = false;
  return Check(status, "side stream join wait", error_msg);
}

Exl3PrefillScratch Executor::Exl3PrefillView() const {
  auto view = exl3_prefill_;
  // Attention intermediates are dead. Resolve these pointers after any
  // RowScratch narrowing, rather than retaining the arena's base addresses.
  view.gate = s_.gate_e;
  view.up = s_.up_e;
  return view;
}

std::size_t Executor::EstimateExl3PrefillScratchBytes(const Config& config,
                                                      std::uint32_t rows,
                                                      std::string* error_msg) {
  Exl3PrefillLayout layout;
  return PlanExl3Prefill(config, rows, &layout, error_msg) ? layout.bytes : 0;
}

bool Executor::BeginMtpCycleDiagnostics(std::string* error_msg) const {
  if (diagnostics_active_ || !format_.exl3_weights) {
    AssignError(error_msg, "MTP cycle diagnostics require idle EXL3 executor");
    return false;
  }
  if (!Check(hipStreamSynchronize(stream_), "diagnostic cycle start",
             error_msg))
    return false;
  cycle_diagnostics_ = {};
  diagnostic_depth_ = 0;
  diagnostic_phase_ = nullptr;
  diagnostic_started_ = std::chrono::steady_clock::now();
  diagnostics_active_ = true;
  return true;
}

bool Executor::EndMtpCycleDiagnostics(std::uint64_t committed_tokens,
                                      std::uint64_t drafts,
                                      MtpCycleDiagnostics* output,
                                      std::string* error_msg) const {
  if (!diagnostics_active_ || diagnostic_depth_ != 0 || output == nullptr) {
    AssignError(error_msg, "invalid MTP diagnostic cycle end");
    return false;
  }
  // Always release the diagnostic scope, including a failed GPU cycle.
  diagnostics_active_ = false;
  if (!Check(hipStreamSynchronize(stream_), "diagnostic cycle end", error_msg))
    return false;
  cycle_diagnostics_.committed_tokens = committed_tokens;
  cycle_diagnostics_.drafts = drafts;
  cycle_diagnostics_.wall_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - diagnostic_started_)
          .count();
  *output = cycle_diagnostics_;
  return true;
}

Executor::DiagnosticPhase::DiagnosticPhase(const Executor& e, DiagnosticStage s)
    : executor(e), stage(s), active(e.diagnostics_active_) {
  if (active) {
    ++executor.diagnostic_depth_;
    parent = executor.diagnostic_phase_;
    executor.diagnostic_phase_ = this;
    started = std::chrono::steady_clock::now();
  }
}

Executor::DiagnosticPhase::~DiagnosticPhase() {
  if (!active)
    return;
  --executor.diagnostic_depth_;
  executor.diagnostic_phase_ = parent;
  const auto elapsed = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - started)
                           .count();
  if (parent != nullptr)
    parent->children_ms += elapsed;
  const auto ms = elapsed - children_ms;
  auto& d = executor.cycle_diagnostics_;
  switch (stage) {
    case DiagnosticStage::kTarget:
      d.target_ms += ms;
      break;
    case DiagnosticStage::kDraft:
      d.draft_ms += ms;
      break;
    case DiagnosticStage::kHead:
      d.head_ms += ms;
      break;
    case DiagnosticStage::kCatchUp:
      d.catch_up_ms += ms;
      break;
  }
}

bool Executor::DiagnosticCount(const std::uint32_t* device,
                               std::uint64_t* total,
                               std::string* error_msg) const {
  std::uint32_t count = 0;
  if (!Check(hipMemcpyAsync(&count, device, sizeof(count),
                            hipMemcpyDeviceToHost, stream_),
             "diagnostic count", error_msg) ||
      !Check(hipStreamSynchronize(stream_), "diagnostic count ready",
             error_msg))
    return false;
  *total += count;
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
