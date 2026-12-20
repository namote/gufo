#include "src/core/text/text_model_runner.hpp"

#include <fstream>
#include <sstream>
#include <thread>

#if defined(_OPENMP)
#include <omp.h>
#endif

#include "src/cache/component_resources.hpp"
#include "src/cache/persistence_identity.hpp"
#include "src/cache/slot.hpp"
#include "src/core/platform/os_info.hpp"

namespace gufo::server {

void TextPromptContext::BindAddTermIdentity(AddTermIdentity terms) {
  cache_identity = AdaptedInputIdentity(cache_identity, terms);
  for (auto& prefix : cache_prefixes)
    prefix.identity = AdaptedInputIdentity(prefix.identity, terms);
}

void TextModelRunner::SelectHostRows(
    std::size_t rows, std::size_t sampled,
    const std::function<void(std::size_t)>& select) const {
  const auto serial = [&] {
    for (std::size_t i = 0; i < rows; ++i)
      select(i);
  };
  if (sampled <= serial_host_rows_ || rows < 2 || host_workers_ < 2) {
    serial();
    return;
  }
  auto workers = std::min<std::size_t>(
      {rows, host_workers_, std::thread::hardware_concurrency()});
#if defined(_OPENMP)
  workers = std::min<std::size_t>(workers, omp_get_max_threads());
#endif
  if (workers < 2 ||
      host_selection_active_.test_and_set(std::memory_order_acquire)) {
    serial();
    return;
  }
  struct Release {
    std::atomic_flag& active;
    ~Release() { active.clear(std::memory_order_release); }
  } release{host_selection_active_};

  std::vector<std::exception_ptr> errors(rows);
  const auto visit = [&](std::size_t row) {
    try {
      select(row);
    } catch (...) {
      errors[row] = std::current_exception();
    }
  };
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) num_threads(workers)
  for (std::size_t i = 0; i < rows; ++i)
    visit(i);
#else
  std::atomic<std::size_t> next{};
  const auto consume = [&] {
    for (auto row = next.fetch_add(1, std::memory_order_relaxed); row < rows;
         row = next.fetch_add(1, std::memory_order_relaxed))
      visit(row);
  };
  {
    std::vector<std::jthread> threads;
    threads.reserve(workers - 1);
    for (std::size_t i = 1; i < workers; ++i)
      threads.emplace_back(consume);
    consume();
  }
#endif
  for (const auto& error : errors)
    if (error)
      std::rethrow_exception(error);
}

std::optional<std::uint64_t> MeminfoAvailableBytes(std::string_view meminfo) {
  const auto sample = MeminfoSample(meminfo);
  if (!sample)
    return std::nullopt;
  return sample->available > sample->cma_free
             ? sample->available - sample->cma_free
             : 0;
}

std::optional<HostMemorySample> MeminfoSample(std::string_view meminfo) {
  std::optional<std::uint64_t> available_kib;
  std::uint64_t cma_free_kib = 0;
  std::istringstream lines{std::string(meminfo)};
  for (std::string line; std::getline(lines, line);) {
    std::istringstream fields(line);
    std::string key;
    std::uint64_t kib = 0;
    if (!(fields >> key >> kib))
      continue;
    if (key == "MemAvailable:")
      available_kib = kib;
    else if (key == "CmaFree:")
      cma_free_kib = kib;
  }
  if (!available_kib)
    return std::nullopt;
  return HostMemorySample{.available = *available_kib * 1024,
                          .cma_free = cma_free_kib * 1024};
}

std::uint64_t CgroupAvailableBytes(const std::filesystem::path& root,
                                   std::string_view membership_text,
                                   std::uint64_t host_available) {
  std::uint64_t available = host_available;
  // A cgroup limit can be much smaller than the host's available memory.
  // Walk parents too: a child may say "max" beneath a limited ancestor.
  std::istringstream membership{std::string(membership_text)};
  for (std::string line; std::getline(membership, line);) {
    if (!line.starts_with("0::/"))
      continue;
    const auto relative = std::filesystem::path(line.substr(4));
    if (std::ranges::any_of(relative,
                            [](const auto& part) { return part == ".."; }))
      continue;
    for (auto path = root / relative;; path = path.parent_path()) {
      std::ifstream limit_file(path / "memory.max");
      std::ifstream used_file(path / "memory.current");
      std::uint64_t limit = 0, used = 0;
      if ((limit_file >> limit) && (used_file >> used)) {
        // memory.current includes page cache the kernel reclaims under
        // pressure. Count inactive file pages as free; the active ones may
        // still be in use, so they stay charged. Dirty and writeback pages
        // cannot be dropped until written, so they stay charged too. A
        // malformed memory.stat is ignored.
        std::ifstream stat_file(path / "memory.stat");
        std::uint64_t inactive_file = 0, unreclaimable = 0;
        bool found = false, valid = true;
        for (std::string key; stat_file >> key;) {
          std::uint64_t value = 0;
          if (!(stat_file >> value)) {
            valid = false;
            break;
          }
          if (key == "inactive_file") {
            inactive_file = value;
            found = true;
          } else if (key == "file_dirty" || key == "file_writeback") {
            unreclaimable += value;
          }
        }
        if (found && valid)
          used -= std::min(
              used, inactive_file - std::min(inactive_file, unreclaimable));
        available = std::min(available, limit > used ? limit - used : 0);
      }
      if (path == root)
        break;
    }
    break;
  }
  return available;
}

HostMemorySample SampleHostMemory() {
  HostMemorySample sample{.available = platform::AvailableMemoryBytes()};
  std::ifstream meminfo("/proc/meminfo");
  std::ostringstream meminfo_text;
  meminfo_text << meminfo.rdbuf();
  if (const auto parsed = MeminfoSample(meminfo_text.str()))
    sample = *parsed;
  std::ifstream membership("/proc/self/cgroup");
  std::ostringstream membership_text;
  membership_text << membership.rdbuf();
  sample.cgroup_available =
      CgroupAvailableBytes("/sys/fs/cgroup", membership_text.str(),
                           std::numeric_limits<std::uint64_t>::max());
  return sample;
}

namespace {

std::uint64_t SaturatingSubtract(std::uint64_t value, std::uint64_t amount) {
  return value > amount ? value - amount : 0;
}

}  // namespace

std::uint64_t PinnableBytes(const HostMemorySample& sample) {
  return std::min(SaturatingSubtract(sample.available, sample.cma_free),
                  sample.cgroup_available);
}

std::uint64_t SnapshotBudgetBytes(const HostMemorySample& sample) {
  return PinnableBytes(sample) / 2;
}

std::uint64_t SnapshotCeilingBytes(const HostMemorySample& sample) {
  const auto host = SaturatingSubtract(
      sample.available, std::max(sample.cma_free, kHostSnapshotHeadroomBytes));
  const auto cgroup =
      SaturatingSubtract(sample.cgroup_available, kHostSnapshotHeadroomBytes);
  return std::min(host, cgroup);
}

std::uint64_t HostAvailableBytes() {
  return PinnableBytes(SampleHostMemory());
}

namespace {

std::size_t ClampToSize(std::uint64_t bytes) {
  return static_cast<std::size_t>(
      std::min<std::uint64_t>(bytes, std::numeric_limits<std::size_t>::max()));
}

}  // namespace

std::size_t HostSnapshotBudgetBytes() {
  return ClampToSize(SnapshotBudgetBytes(SampleHostMemory()));
}

std::size_t HostSnapshotCeilingBytes() {
  return ClampToSize(SnapshotCeilingBytes(SampleHostMemory()));
}

void TextModelRunner::SetBatchWidth(std::size_t width) {
  plans_ = {{}};
  for (std::size_t lanes = 2; lanes <= width; ++lanes)
    plans_.push_back({TextExecutionPlanKind::kBatched, lanes});
}

void TextModelRunner::AdvanceBatch(
    std::span<const TextRunnerAdvance> advances) const {
  for (const auto& advance : advances) {
    try {
      Advance(advance.state.get(), advance.token);
    } catch (...) {
      advance.Fail(std::current_exception());
    }
  }
}

void TextModelRunner::ScoreBatch(
    std::span<const TextRunnerScoring> requests) const {
  for (const auto& request : requests) {
    try {
      *request.scored =
          ScoreTokens(request.state.get(), request.prompt, request.tokens);
    } catch (...) {
      if (!request.failure)
        throw;
      *request.failure = std::current_exception();
    }
  }
}

TextDecodeStep TextModelRunner::DecodeAutoregressive(
    TextRunnerState& state, std::size_t max_tokens,
    sampling::SamplerState& sampler) const {
  if (max_tokens == 0) {
    throw std::invalid_argument(
        "text runner decode step budget must be at least one token");
  }
  auto selection = SelectNext(state, sampler);
  if (selection.stop) {
    return {
        .selections = {},
        .draft_tokens = 0,
        .draft_accepted_tokens = 0,
        .stop = true,
        .terminal_logprobs = std::move(selection.logprobs),
    };
  }
  const TextRunnerToken token = selection.token;
  Advance(state, token);
  return {
      .selections = {std::move(selection)},
  };
}

void TextModelRunner::Verify(std::span<const TextRunnerDecode>,
                             std::span<sampling::SamplerState>,
                             std::span<TextDecodeStep>) const {
  throw std::logic_error("text runner has no verification provider");
}

TextDecodeStep TextModelRunner::DecodeStep(
    TextRunnerState& state, std::size_t max_tokens,
    sampling::SamplerState& sampler) const {
  if (!verification_width_ || (single_token_ar_ && max_tokens == 1))
    return DecodeAutoregressive(state, max_tokens, sampler);
  const TextRunnerDecode lane{state, max_tokens, sampler};
  auto working = sampler;
  TextDecodeStep step;
  Verify({&lane, 1}, {&working, 1}, {&step, 1});
  if (step.failure)
    std::rethrow_exception(step.failure);
  return step;
}

std::vector<TextDecodeStep> TextModelRunner::DecodeBatch(
    std::span<const TextRunnerDecode> decodes) const {
  if (decodes.size() >= 2 && decodes.size() <= verification_width_) {
    std::vector<TextDecodeStep> steps(decodes.size());
    std::vector<sampling::SamplerState> working;
    working.reserve(decodes.size());
    for (const auto& lane : decodes)
      working.push_back(lane.sampler.get());
    Verify(decodes, working, steps);
    return steps;
  }
  std::vector<TextDecodeStep> steps;
  steps.reserve(decodes.size());
  for (const auto& decode : decodes) {
    try {
      steps.push_back(DecodeStep(decode.state.get(), decode.max_tokens,
                                 decode.sampler.get()));
    } catch (...) {
      TextDecodeStep failed;
      failed.failure = std::current_exception();
      steps.push_back(std::move(failed));
    }
  }
  return steps;
}

std::unique_ptr<ComponentCacheResources>
TextModelRunner::CreateComponentCacheResources(cache::ResourceLedger&) const {
  throw std::logic_error("text runner has no component cache provider");
}
std::unique_ptr<TextRunnerState> TextModelRunner::BindComponentState(
    cache::Adapter&, cache::Slot&) const {
  throw std::logic_error("text runner has no component execution facade");
}
std::shared_ptr<TextRunnerState> TextModelRunner::OpenLocalState() const {
  struct Session {
    explicit Session(const TextModelRunner& runner, std::size_t budget)
        : ledger({budget, budget, budget, budget}),
          resources(runner.CreateComponentCacheResources(ledger)),
          stream(resources->stream()),
          slot(ledger, *resources->adapter, *stream, cache::SlotId{1}),
          lease(slot.Acquire()),
          state(runner.BindComponentState(*resources->adapter,
                                          lease.Execution())) {}
    cache::ResourceLedger ledger;
    std::unique_ptr<ComponentCacheResources> resources;
    std::unique_ptr<cache::Stream> stream;
    cache::LeasedSlot slot;
    cache::SlotLease lease;
    std::unique_ptr<TextRunnerState> state;
  };
  auto session = std::make_shared<Session>(*this, HostSnapshotCeilingBytes());
  return std::shared_ptr<TextRunnerState>(session, session->state.get());
}

std::shared_ptr<const sampling::TokenConstraint>
TextModelRunner::BindConstraint(
    std::shared_ptr<const sampling::JsonConstraint> grammar) const {
  const std::lock_guard lock(constraint_mutex_);
  for (const auto& binding : constraints_)
    if (binding->grammar == grammar)
      return binding;
  if (!constraint_vocabulary_)
    constraint_vocabulary_ = BuildConstraintVocabulary();
  if (!constraint_vocabulary_)
    throw std::invalid_argument("model does not support structured output");
  auto binding = std::make_shared<sampling::TokenConstraint>();
  binding->grammar = std::move(grammar);
  binding->vocabulary = constraint_vocabulary_;
  if (constraints_.size() >= 4)
    constraints_.erase(constraints_.begin());
  constraints_.push_back(binding);
  return binding;
}

std::size_t TextModelRunner::PrepareConstraintVocabulary() const {
  const std::lock_guard lock(constraint_mutex_);
  if (!constraint_vocabulary_)
    constraint_vocabulary_ = BuildConstraintVocabulary();
  return constraint_vocabulary_ ? constraint_vocabulary_->size() : 0;
}

ChatCapabilities TextModelRunner::DescribeChat(
    const ReasoningOptions& defaults) const {
  ChatCapabilities result;
  {
    // The scheduler prepares this vocabulary before publishing the backend.
    const std::lock_guard lock(constraint_mutex_);
    result.structured_output =
        constraint_vocabulary_ && constraint_vocabulary_->size() != 0;
  }
  result.stop_sequences = Descriptor().capabilities.incremental_text_is_exact;
  result.can_disable_reasoning = reasoning_can_be_disabled_;
  for (const auto& level : kReasoningEfforts) {
    ReasoningOptions request;
    request.effort = level.second;
    const auto native = NativeReasoningEffort(request);
    if (!native.empty() &&
        std::ranges::find(result.reasoning_efforts, native) ==
            result.reasoning_efforts.end())
      result.reasoning_efforts.emplace_back(native);
  }
  if (!result.reasoning_efforts.empty()) {
    if (defaults.enabled != false)
      result.default_reasoning_effort = NativeReasoningEffort(defaults);
    else if (reasoning_can_be_disabled_)
      result.default_reasoning_effort = "none";
    // A forced-off default on an always-reasoning model is not usable.
  }
  return result;
}

std::shared_ptr<const sampling::ReasoningBudget>
TextModelRunner::BuildReasoningBudget(std::size_t tokens,
                                      std::span<const TextRunnerToken> prompt,
                                      OutputPhase initial,
                                      bool may_force) const {
  if (initial == OutputPhase::kContent)
    return nullptr;
  const auto tags = ReasoningBudgetTags();
  const auto start = TokenizeMarkup(tags.start);
  auto forced = TokenizeMarkup(tags.forced_end);
  if (start.size() != 1 || forced.empty())
    return nullptr;
  auto budget = std::make_shared<sampling::ReasoningBudget>();
  budget->tokens = tokens;
  budget->forced.assign(forced.begin(), forced.end());
  for (const auto end : tags.ends) {
    const auto token = TokenizeMarkup(end);
    if (token.size() != 1)
      return nullptr;
    budget->ends.push_back(token.front());
  }
  // Count prompt tokens after the start tag, including any newline. A reply
  // that opens reasoning itself counts from its own opener: earlier turns'
  // thoughts in the prompt are not this reply's.
  if (initial == OutputPhase::kAuto) {
    budget->opener = start.front();
  } else if (const auto opened = std::ranges::find(
                 prompt.rbegin(), prompt.rend(), start.front());
             opened != prompt.rend()) {
    budget->prompt.assign(opened.base(), prompt.end());
  }
  // A phase-only budget never forces, so it needs no UTF-8 table.
  if (tokens == sampling::ReasoningBudget::kUnlimited && !may_force)
    return budget;
  const std::lock_guard lock(constraint_mutex_);
  if (!partial_utf8_ && VocabularySize() != 0) {
    auto partial = std::make_shared<std::vector<bool>>(VocabularySize());
    for (TextRunnerToken token = 0; token < partial->size(); ++token) {
      // As llama.cpp common_utf8_is_complete: the last lead byte within the
      // final four bytes must have all of its continuation bytes.
      const auto text = Decode(std::span(&token, 1));
      bool complete = text.empty();
      for (std::size_t i = 1; i <= std::min<std::size_t>(4, text.size()); ++i) {
        const auto byte = static_cast<unsigned char>(text[text.size() - i]);
        if ((byte & 0xC0U) != 0x80U) {
          complete = i >= (byte >= 0xF0U   ? 4U
                           : byte >= 0xE0U ? 3U
                           : byte >= 0xC0U ? 2U
                                           : 1U);
          break;
        }
      }
      (*partial)[token] = !complete;
    }
    partial_utf8_ = std::move(partial);
  }
  budget->partial_utf8 = partial_utf8_;
  return budget;
}

}  // namespace gufo::server
