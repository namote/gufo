// LoRA adapters of the per-session additive layer (plan/shared/survey/host.md
// section 3.2): device residency of every loaded adapter, a session's device
// words, and the after-matrix hooks (adapt::AfterMatrix). Today the output
// head carries the hook: the AR head, the MTP draft head and the draft
// vocabulary's prefix and table columns.

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

namespace lora = kernels::rocm::adapt;

/// Rows per shrink/expand launch pair; the delta scratch holds this many.
constexpr std::uint32_t kLoraChunkRows = 64;

static_assert(lora::kMaxSessionLoras == adapt::kMaxSessionLoras);
static_assert(lora::kMaxRank == adapt::kMaxLoraRank);
static_assert(lora::kMaxSpans >= kBatchSessions);

/// Whether any span carries words (the launchers' own test, host side).
bool AnyWords(std::span<const LoraSpan> spans) {
  return std::ranges::any_of(spans, [](const LoraSpan& s) { return s.words; });
}

}  // namespace

struct Executor::LoraDevice {
  std::shared_ptr<const adapt::LoraRegistry> registry;
  /// The matrices some adapter adapts, and each adapter's slot for each.
  std::vector<adapt::MatrixId> matrices;
  std::vector<std::vector<std::int32_t>> slot;  ///< [adapter][matrix]
  std::vector<void*> allocations;
  LoraSlot* slots{nullptr};
  float* t{nullptr};  ///< [kLoraChunkRows][kTRowFloats]
  int head{-1};

  LoraDevice() = default;
  LoraDevice(const LoraDevice&) = delete;
  LoraDevice& operator=(const LoraDevice&) = delete;
  ~LoraDevice() {
    for (void* p : allocations)
      if (p != nullptr)
        (void)hipFree(p);
  }
};

bool Executor::UploadLoras(std::shared_ptr<const adapt::LoraRegistry> registry,
                           std::string* error) {
  if (lora_) {
    AssignError(error, "LoRA adapters are already uploaded");
    return false;
  }
  if (!registry || registry->empty())
    return true;
  auto device = std::make_shared<LoraDevice>();
  device->registry = registry;
  for (const auto* m : registry->AdaptedMatrices())
    device->matrices.push_back(m->id);
  for (std::size_t i = 0; i < device->matrices.size(); ++i)
    if (device->matrices[i] ==
        adapt::MatrixId{adapt::MatrixRole::kOutputHead, adapt::kGlobalLayer})
      device->head = static_cast<int>(i);
  std::vector<LoraSlot> slots;
  const auto adapters = registry->adapters();
  device->slot.assign(adapters.size(),
                      std::vector<std::int32_t>(device->matrices.size(), -1));
  // A and B of every target as F16, one allocation per half.
  const auto upload = [&](const std::vector<float>& values,
                          const std::string& what) -> __half* {
    std::vector<__half> halves(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (!(std::fabs(values[i]) <= 65504.0f)) {
        AssignError(error, what + " exceeds the F16 range");
        return nullptr;
      }
      halves[i] = __float2half(values[i]);
    }
    auto* p = Alloc<__half>(device->allocations, halves.size(), error);
    if (p == nullptr ||
        !Check(hipMemcpy(p, halves.data(), halves.size() * sizeof(__half),
                         hipMemcpyHostToDevice),
               "LoRA upload", error))
      return nullptr;
    return p;
  };
  for (std::size_t a = 0; a < adapters.size(); ++a) {
    for (const auto& resolved : adapters[a].targets) {
      const auto& t = *resolved.target;
      std::size_t matrix = 0;
      while (matrix < device->matrices.size() &&
             !(device->matrices[matrix] == resolved.matrix->id))
        ++matrix;
      if (matrix == device->matrices.size()) {
        AssignError(error, "LoRA target outside the adapted matrices");
        return false;
      }
      const std::string what = adapters[a].name + " " + t.tensor;
      auto* da = upload(t.a, what + " A");
      auto* db = da ? upload(t.b, what + " B") : nullptr;
      if (db == nullptr)
        return false;
      device->slot[a][matrix] = static_cast<std::int32_t>(slots.size());
      slots.push_back({da, db, t.rank, t.in, t.out, t.experts, t.scale});
    }
  }
  device->slots = Alloc<LoraSlot>(device->allocations, slots.size(), error);
  device->t =
      Alloc<float>(device->allocations,
                   std::size_t{kLoraChunkRows} * lora::kTRowFloats, error);
  if (device->slots == nullptr || device->t == nullptr ||
      !Check(hipMemcpy(device->slots, slots.data(),
                       slots.size() * sizeof(LoraSlot), hipMemcpyHostToDevice),
             "LoRA slot table", error) ||
      !Check(LoadLoraCodeObject(), "LoRA code object", error))
    return false;
  lora_ = std::move(device);
  return true;
}

const adapt::LoraRegistry* Executor::Loras() const noexcept {
  return lora_ ? lora_->registry.get() : nullptr;
}

int Executor::LoraMatrix(adapt::MatrixId id) const noexcept {
  if (!lora_)
    return -1;
  for (std::size_t i = 0; i < lora_->matrices.size(); ++i)
    if (lora_->matrices[i] == id)
      return static_cast<int>(i);
  return -1;
}

const LoraWord* Executor::LoraWords(const Session& session,
                                    int matrix) const noexcept {
  if (!lora_ || matrix < 0 || !session.lora_ ||
      static_cast<std::size_t>(matrix) >= session.lora_matrices_.size() ||
      !session.lora_matrices_[matrix])
    return nullptr;
  return session.lora_words_.get() +
         static_cast<std::size_t>(matrix) * lora::kMaxSessionLoras;
}

bool Executor::AfterMatrix(int matrix, std::span<const LoraSpan> spans,
                           const float* x, std::uint32_t ldx,
                           std::uint32_t rows,
                           std::span<const LoraColumns> columns,
                           std::string* error) const {
  if (!lora_ || matrix < 0 || rows == 0)
    return true;
  if (spans.size() > lora::kMaxSpans) {
    AssignError(error, "LoRA pass exceeds eight sessions");
    return false;
  }
  if (!AnyWords(spans))
    return true;
  std::array<LoraSpan, lora::kMaxSpans> local{};
  for (std::uint32_t first = 0; first < rows; first += kLoraChunkRows) {
    const auto n = std::min(kLoraChunkRows, rows - first);
    for (std::size_t i = 0; i < spans.size(); ++i) {
      const auto end = spans[i].end_row;
      local[i] = {end <= first ? 0U : std::min(end - first, n), spans[i].words};
    }
    const auto chunk = std::span(local.data(), spans.size());
    LoraShrink(x + std::size_t{first} * ldx, ldx, lora_->slots, chunk, lora_->t,
               n, stream_);
    for (const auto& col : columns)
      LoraExpand(col.y + std::size_t{first} * col.ldy, col.ldy, col.cols,
                 col.map, col.col_base, lora_->slots, chunk, lora_->t, n,
                 stream_);
  }
  return true;
}

bool Executor::HeadLora(const Session& session, const float* x, float* logits,
                        std::uint32_t rows, std::string* error) const {
  const auto* words = lora_ ? LoraWords(session, lora_->head) : nullptr;
  if (words == nullptr)
    return true;
  const auto vocab = config().vocab_size;
  const LoraSpan span{rows, words};
  const LoraColumns columns{logits, vocab, vocab, nullptr, 0};
  return AfterMatrix(lora_->head, std::span(&span, 1), x, config().hidden_size,
                     rows, std::span(&columns, 1), error);
}

bool Executor::HeadLoraRows(
    std::span<const std::pair<std::uint32_t, const Session*>> spans,
    std::uint32_t first_row, const float* x, float* logits, std::uint32_t rows,
    std::string* error) const {
  if (!lora_ || lora_->head < 0)
    return true;
  const auto hidden = config().hidden_size;
  const auto vocab = config().vocab_size;
  // Groups of at most kMaxSpans sessions, each over its own rows.
  std::uint32_t start = 0;
  for (std::size_t i = 0; i < spans.size() && start < rows;) {
    const auto k = std::min<std::size_t>(lora::kMaxSpans, spans.size() - i);
    std::array<LoraSpan, lora::kMaxSpans> local{};
    std::uint32_t end = start;
    for (std::size_t j = 0; j < k; ++j) {
      const auto abs = spans[i + j].first;
      const auto rel = abs <= first_row ? 0U : std::min(abs - first_row, rows);
      end = std::max(end, rel);
      local[j] = {rel <= start ? 0U : rel - start,
                  LoraWords(*spans[i + j].second, lora_->head)};
    }
    if (end > start) {
      const LoraColumns columns{logits + std::size_t{start} * vocab, vocab,
                                vocab, nullptr, 0};
      if (!AfterMatrix(lora_->head, std::span(local.data(), k),
                       x + std::size_t{start} * hidden, hidden, end - start,
                       std::span(&columns, 1), error))
        return false;
    }
    start = end;
    i += k;
  }
  return true;
}

bool Executor::DraftHeadLora(const Session& session, const float* x,
                             float* logits, std::string* error) const {
  const auto* words = lora_ ? LoraWords(session, lora_->head) : nullptr;
  if (words == nullptr)
    return true;
  const auto prefix = model_->draft_output().rows;
  const auto width = prefix + kMtpDraftExtraRows;
  const LoraSpan span{1, words};
  const std::array<LoraColumns, 2> columns = {
      LoraColumns{logits, width, prefix, nullptr, 0},
      LoraColumns{logits + prefix, width, kMtpDraftExtraRows,
                  session.mtp_.draft_ids, 0}};
  return AfterMatrix(lora_->head, std::span(&span, 1), x, config().hidden_size,
                     1, columns, error);
}

void Session::ConfigureLora(std::shared_ptr<const adapt::SessionLoras> loras) {
  if (loras && loras->empty())
    loras = nullptr;
  const auto* device = owner_->lora_.get();
  if (loras && !device)
    throw std::invalid_argument("no LoRA adapters are loaded");
  if (!loras && !lora_)
    return;
  if (loras && lora_ && loras->identity == lora_->identity)
    return;
  const std::size_t matrices = device ? device->matrices.size() : 0;
  std::vector<bool> mask(matrices, false);
  if (loras) {
    if (loras->entries.size() > lora::kMaxSessionLoras)
      throw std::invalid_argument("too many stacked LoRA adapters");
    std::vector<LoraWord> words(matrices * lora::kMaxSessionLoras,
                                LoraWord{-1, 0.0f});
    for (std::size_t j = 0; j < loras->entries.size(); ++j) {
      const auto& entry = loras->entries[j];
      if (entry.adapter >= device->slot.size())
        throw std::invalid_argument("LoRA adapter is not loaded");
      for (std::size_t m = 0; m < matrices; ++m) {
        const auto slot = device->slot[entry.adapter][m];
        if (slot < 0)
          continue;
        words[m * lora::kMaxSessionLoras + j] = {slot, entry.scale};
        mask[m] = true;
      }
    }
    if (!lora_words_) {
      void* data = nullptr;
      if (hip::AllocateDevice(&data, std::max<std::size_t>(1, words.size()) *
                                         sizeof(LoraWord)) != hipSuccess)
        throw std::runtime_error("LoRA words allocation failed");
      lora_words_.reset(static_cast<LoraWord*>(data),
                        [](LoraWord* p) { (void)hipFree(p); });
    }
    // In place, after every queued pass (as ConfigureAbliteration).
    if (hipMemcpyAsync(lora_words_.get(), words.data(),
                       words.size() * sizeof(LoraWord), hipMemcpyHostToDevice,
                       owner_->stream()) != hipSuccess ||
        hipStreamSynchronize(owner_->stream()) != hipSuccess)
      throw std::runtime_error("LoRA words upload failed");
  }
  const std::vector<bool> previous =
      lora_ ? lora_matrices_ : std::vector<bool>(matrices, false);
  if (mask != previous) {
    // The adapted matrices decide which kernels a pass launches.
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
  lora_ = std::move(loras);
  lora_matrices_ = lora_ ? std::move(mask) : std::vector<bool>{};
}

}  // namespace gufo::models::qwen4exp::rocm
