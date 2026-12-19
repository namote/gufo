#include "src/core/text/runner_pool.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <future>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "src/core/json.hpp"
#include "src/core/logging.hpp"
#include "src/core/text/component_text_cache.hpp"

namespace gufo::server {

std::optional<ChatRequest> ConstrainChatRequest(
    const ChatRequest& request, const TextModelRunner& runner,
    sampling::SamplingConfig* sampling,
    std::optional<tokenization::ToolFormat>* tool_format) {
  // Output parsing needs the runner's dialect even without tool constraints.
  if (tool_format)
    *tool_format = runner.ToolFormat();
  if (!request.response_format &&
      (request.tools.empty() ||
       request.tool_choice == ChatRequest::ToolChoice::kNone))
    return std::nullopt;
  auto constrained = request;
  auto instruction = request.response_format ? request.response_format->prompt()
                                             : std::string();
  auto grammar = request.response_format;
  if (!request.tools.empty() &&
      request.tool_choice != ChatRequest::ToolChoice::kNone) {
    std::vector<sampling::JsonConstraint::Tool> tools;
    const bool required =
        request.tool_choice == ChatRequest::ToolChoice::kRequired;
    auto format = runner.ToolFormat();
    for (const auto& tool : request.tools) {
      const auto definition = tool.definition_json.empty()
                                  ? json::Value()
                                  : json::parse(tool.definition_json);
      const auto* function = definition.find("function");
      const auto* strict = function ? function->find("strict") : nullptr;
      const bool enforce = strict && strict->as_bool();
      auto schema = json::parse(tool.parameters_json);
      auto native =
          sampling::JsonConstraint::ToolParameters(schema, enforce, format);
      tools.emplace_back(tool.name, std::move(native));
    }
    grammar = sampling::JsonConstraint::WithTools(
        grammar, std::move(tools), required,
        !request.response_format && request.parallel_tool_calls, format);
    // A native form follows the model's own template; a form the model does
    // not know is taught by its instruction.
    if (const auto teach = tokenization::ToolDialect::Of(format).instruction();
        !teach.empty()) {
      instruction += '\n';
      instruction += teach;
    }
    if (request.response_format)
      instruction += " The JSON response schema applies to the final answer.";
  }
  if (!request.response_format_description.empty())
    instruction.insert(0, request.response_format_description + "\n\n");
  if (instruction.empty()) {
    // Native constraints follow the model's existing template. In particular
    // they do not change prompt tokens or invalidate continuation checkpoints.
  } else if (!constrained.messages.empty() &&
             (constrained.messages.front().role ==
                  tokenization::ChatRole::kSystem ||
              constrained.messages.front().role ==
                  tokenization::ChatRole::kDeveloper)) {
    constrained.messages.front().framing_suffix += "\n\n" + instruction;
  } else {
    tokenization::ChatMessage message{tokenization::ChatRole::kSystem, ""};
    message.framing_suffix = std::move(instruction);
    constrained.messages.insert(constrained.messages.begin(),
                                std::move(message));
  }
  const auto initial = runner.InitialOutputState(request);
  if (const auto markers = runner.ReasoningGrammarMarkers()) {
    // The runner's own markers (upstream ConstrainChatRequest): reasoning the
    // prompt opened may still repeat the opener; otherwise the model may open
    // it itself.
    if (initial == OutputPhase::kReasoning)
      grammar =
          sampling::JsonConstraint::WithReasoning(grammar, markers->close);
    else if (initial == OutputPhase::kAuto && !markers->open.empty())
      grammar = sampling::JsonConstraint::WithReasoning(grammar, markers->close,
                                                        markers->open);
  } else if (initial == OutputPhase::kReasoning) {
    grammar = sampling::JsonConstraint::WithReasoning(grammar);
  }
  if (request.continue_final_message) {
    const auto& last = request.messages.back();
    const auto& prefix =
        request.continue_final_reasoning ? last.thought : last.content;
    auto state = grammar->Start();
    for (const unsigned char byte : prefix)
      state = grammar->Advance(state, byte);
    if (state.empty())
      throw std::invalid_argument(
          "assistant prefill is not a valid prefix of the output constraint");
    sampling->constraint_initial_state =
        std::make_shared<const sampling::JsonConstraint::State>(
            std::move(state));
  }
  sampling->constraint = runner.BindConstraint(grammar);
  return constrained;
}

namespace {

struct ValidatedRunner {
  std::shared_ptr<TextModelRunner> runner;
  TextRunnerDescriptor descriptor;
  std::vector<TextExecutionPlan> plans;
  TextRunnerResourceClaim claim;
};

std::optional<std::size_t> PerStateReservationBytes(
    const TextRunnerResourceClaim& resources) {
  if (!resources.per_request_state_bytes.has_value() ||
      !resources.temporary_scratch_bytes.has_value()) {
    return std::nullopt;
  }
  if (*resources.per_request_state_bytes >
      std::numeric_limits<std::size_t>::max() -
          *resources.temporary_scratch_bytes) {
    throw std::invalid_argument("text runner resource claim overflows");
  }
  return *resources.per_request_state_bytes +
         *resources.temporary_scratch_bytes;
}

ValidatedRunner ValidateRunner(std::shared_ptr<TextModelRunner> runner,
                               std::size_t state_count,
                               const std::size_t* pending_device_bytes) {
  if (runner == nullptr) {
    throw std::invalid_argument("text model runner must not be null");
  }
  if (state_count == 0) {
    throw std::invalid_argument("text runner state count must be at least one");
  }

  auto descriptor = runner->Descriptor();
  if (descriptor.model_id.empty()) {
    throw std::invalid_argument("text runner model ID must not be empty");
  }
  if (descriptor.state_abi.empty()) {
    throw std::invalid_argument("text runner state ABI must not be empty");
  }
  if (descriptor.max_context == 0) {
    throw std::invalid_argument(
        "text runner maximum context must be at least one token");
  }
  if (descriptor.capabilities.fork && !descriptor.capabilities.snapshot) {
    throw std::invalid_argument(
        "text runner fork capability requires snapshot support");
  }
  if (descriptor.persistence.has_value()) {
    if (!descriptor.capabilities.snapshot || !descriptor.capabilities.fork) {
      throw std::invalid_argument(
          "text runner persistence requires snapshot and fork support");
    }
    if (descriptor.persistence->compatibility_identity.empty()) {
      throw std::invalid_argument(
          "text runner persistence identity must not be empty");
    }
    if (descriptor.persistence->payload_version == 0) {
      throw std::invalid_argument(
          "text runner persistence payload version must be nonzero");
    }
  }

  auto resources = runner->ResourceClaim();
  const auto available = [&]() -> std::optional<std::size_t> {
    const auto free = resources.state_capacity_bytes.value_or(0);
    const auto prior = pending_device_bytes ? *pending_device_bytes : 0;
    if (prior > free || resources.deferred_shared_bytes > free - prior)
      return std::nullopt;
    return free - prior - resources.deferred_shared_bytes;
  };
  const auto exceeds = [&] {
    const auto room = available();
    return resources.state_capacity_bytes &&
           (!room || PerStateReservationBytes(resources).value_or(0) >
                         *room / state_count);
  };
  if (exceeds() && runner->ReleaseOptionalDeviceMemory() != 0)
    resources = runner->ResourceClaim();
  const auto per_state_reservation = PerStateReservationBytes(resources);
  if (pending_device_bytes && !resources.state_capacity_bytes &&
      (per_state_reservation || resources.deferred_shared_bytes))
    throw std::runtime_error(
        "cannot determine available device memory for model load");
  if (exceeds()) {
    const std::size_t per_request = per_state_reservation.value_or(0);
    const std::size_t capacity = available().value_or(0);
    if (!per_request)
      throw std::invalid_argument(
          "loaded models exceed available device memory");
    const auto describe = [](std::size_t bytes) {
      std::ostringstream text;
      text << bytes << " bytes (" << std::fixed << std::setprecision(1)
           << static_cast<double>(bytes) / static_cast<double>(1ULL << 30)
           << " GiB)";
      return text.str();
    };
    const std::size_t fitting = capacity / per_request;
    std::ostringstream message;
    message << "text runner request-state claim exceeds state capacity: "
            << state_count << " sessions at " << descriptor.max_context
            << "-token context need " << describe(per_request)
            << " each, but only " << describe(capacity)
            << " of device memory is available; ";
    if (fitting == 0) {
      message << "no session fits at this context, reduce --context";
    } else {
      message << "at most " << fitting
              << (fitting == 1 ? " session fits" : " sessions fit")
              << " at this context, reduce --sessions or --context";
    }
    throw std::invalid_argument(message.str());
  }

  auto plans = runner->SupportedPlans();
  if (plans.empty()) {
    throw std::invalid_argument(
        "text runner must expose at least one execution plan");
  }
  bool supports_serial_single = false;
  for (std::size_t index = 0; index < plans.size(); ++index) {
    const auto& plan = plans[index];
    if (plan.physical_width == 0) {
      throw std::invalid_argument(
          "text runner execution plan width must be at least one");
    }
    if ((plan.kind == TextExecutionPlanKind::kSerial &&
         plan.physical_width != 1) ||
        (plan.kind == TextExecutionPlanKind::kBatched &&
         plan.physical_width < 2)) {
      throw std::invalid_argument(
          "text runner execution plan kind and width are inconsistent");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (plans[previous] == plan) {
        throw std::invalid_argument(
            "text runner execution plans must be unique");
      }
    }
    supports_serial_single = supports_serial_single ||
                             (plan.kind == TextExecutionPlanKind::kSerial &&
                              plan.physical_width == 1);
  }
  if (!supports_serial_single) {
    throw std::invalid_argument(
        "text runner must support the serial single-request plan");
  }

  return {
      .runner = std::move(runner),
      .descriptor = std::move(descriptor),
      .plans = std::move(plans),
      .claim = resources,
  };
}

}  // namespace

struct TextRunnerPool::Impl {
  Impl(std::shared_ptr<TextModelRunner> model_runner, std::size_t state_count,
       std::optional<TextRunnerDiskCacheOptions> disk_cache_options,
       std::size_t* pending_device_bytes)
      : validated(ValidateRunner(std::move(model_runner), state_count,
                                 pending_device_bytes)) {
    // No RAM checkpoint tier (only per-slot rewind points and held prompt
    // ends, as retained device rows and snapshot-pool arenas): the host
    // ceiling bounds what the slots pin as they allocate
    // (ComponentTextCache).
    const auto& resources = validated.claim;
    const auto ceiling = resources.retained_snapshot_ceiling_bytes.value_or(
        resources.retained_snapshot_capacity_bytes.value_or(0));
    component_cache = std::make_unique<ComponentTextCache>(
        validated.runner, state_count, disk_cache_options, ceiling);
    if (pending_device_bytes && resources.state_capacity_bytes) {
      const auto after = validated.runner->ResourceClaim();
      if (!after.state_capacity_bytes)
        throw std::runtime_error(
            "cannot determine available device memory after model load");
      const auto free = *after.state_capacity_bytes;
      const auto deferred = component_cache->DeferredDeviceBytes(
          PerStateReservationBytes(resources).value_or(0));
      if (*pending_device_bytes > free ||
          deferred > free - *pending_device_bytes ||
          after.deferred_shared_bytes > free - *pending_device_bytes - deferred)
        throw std::invalid_argument(
            "loaded models exceed available device memory");
      *pending_device_bytes += deferred + after.deferred_shared_bytes;
    }
    disk = std::move(disk_cache_options);
  }

  ValidatedRunner validated;
  std::unique_ptr<ComponentTextCache> component_cache;
  // Publish a live checkpoint before another admission can fall back to the
  // older prompt snapshot. Decode/prefill work never holds this mutex.
  std::timed_mutex admission_mutex;
  std::optional<TextRunnerDiskCacheOptions> disk;
};

struct TextRunnerPool::Request::Impl {
  Impl(std::shared_ptr<TextModelRunner> model_runner,
       std::unique_ptr<ComponentTextCache::Lease> state_lease,
       std::vector<TextRunnerToken> prompt_tokens,
       const sampling::SamplingConfig& sampling_config,
       std::shared_ptr<const TextPromptContext> prompt_context,
       std::size_t cache_prefix_tokens, bool overlap_snapshots)
      : runner(std::move(model_runner)),
        lease(std::move(state_lease)),
        prompt(std::move(prompt_tokens)),
        prefill_offset(lease->cached_tokens()),
        decode_ready(prefill_offset == prompt.size()),
        sampler(sampling_config, prompt),
        context(std::move(prompt_context)),
        retain_fallback(cache_prefix_tokens != 0),
        overlap_snapshots(overlap_snapshots) {
    alignment = std::max<std::size_t>(
        1, runner->Descriptor().capabilities.prefill_alignment);
    // On a warm continuation the reused frontier is already a safe fallback.
    // Freeze it before prefill, then retain this turn's own stable boundary
    // before mutable assistant framing.
    auto count = cache_prefix_tokens == 0 ? prompt.size() : cache_prefix_tokens;
    // A newly consumed image needs its own stable checkpoint. Otherwise the
    // next assistant turn can invalidate the complete prompt's framing and
    // force the image through prefill again from the older text frontier.
    const bool new_images =
        context && !std::ranges::equal(context->CacheIdentity(prefill_offset),
                                       context->CacheIdentity(count));
    // A component capture copies the whole private state, so freezing a live
    // frontier just before a nearby stable boundary doubles the synchronous
    // cost of each tool-loop turn. Only an edit inside that gap would need
    // the frontier; it falls back to an earlier boundary instead.
    constexpr std::size_t kNearbyStableTokens = 64;
    const bool nearby_stable =
        prefill_offset < count && count - prefill_offset <= kNearbyStableTokens;
    if (retain_fallback && lease->cache_hit() && prefill_offset <= count &&
        !new_images && !nearby_stable) {
      // Freezing the reused frontier must not cost this turn its own stable
      // boundary. A client that rewrites the assistant turn, as one dropping
      // reasoning does, diverges after that boundary, so retaining only the
      // frontier pins every later turn to the same early position and the
      // re-prefilled tail grows for the rest of the conversation.
      if (prefill_offset < count)
        stable_prefix_position = count;
      count = prefill_offset;
    }
    // Stopping prefill at a stable boundary costs a pass over the whole
    // context; skip it when that checkpoint could not be stored anyway.
    if (stable_prefix_position && lease->CaptureRefused(stable_prefix_position))
      stable_prefix_position = 0;
    // So does a prompt snapshot target short of the prompt, as a stable
    // boundary just past a reused frontier is: the complete prompt is
    // offered after the first token instead. A request that reuses nothing
    // still splits there whatever the disk holds (CaptureRefused).
    if (count > prefill_offset && count < prompt.size() &&
        lease->CaptureRefused(count))
      count = prompt.size();
    // A nearby stable boundary is not worth its stop either: once captures
    // are cheap it is no longer refused, and the stop costs a pass over the
    // whole context each turn, while an edit inside the gap re-prefills at
    // most kNearbyStableTokens from the reused frontier.
    if (nearby_stable && lease->cache_hit() && prefill_offset != 0 &&
        count < prompt.size())
      count = prompt.size();
    if (lease->restored_from_disk() && prefill_offset == prompt.size())
      count = prompt.size();
    // Cancellation can leave a component live frontier past the stable
    // checkpoint. That earlier state cannot be captured here; keep its
    // immutable fallback and freeze the complete prompt before decoding.
    if (prefill_offset > count)
      count = prompt.size();
    // Capture the aligned boundary at or before each later target instead:
    // only it continues the prompt exactly (prefill_alignment). A reused
    // frontier is already the state this request continues. The complete
    // prompt stays exact: an unchanged retry continues it without prefill,
    // and a longer prompt never restores it (ComponentTextCache::Acquire).
    if (alignment > 1) {
      stable_prefix_position = Aligned(stable_prefix_position);
      if (stable_prefix_position <= prefill_offset)
        stable_prefix_position = 0;
      // Raw completions have no earlier stable chat boundary. Retain the
      // aligned prompt tail too, or a longer request loses all reuse when
      // Acquire rejects the exact unaligned prompt checkpoint. Advancing this
      // target still captures the complete prompt for unchanged retries.
      if (count > prefill_offset && count < prompt.size()) {
        count = std::max(Aligned(count), prefill_offset);
      } else if (const auto aligned = Aligned(count);
                 aligned > prefill_offset && aligned < count &&
                 KeepsAlignedTail(aligned)) {
        // A disabled cache (or a refused disk-only capture) must not prepare
        // checkpoint scratch or split a pass for a fallback it cannot keep.
        count = aligned;
      }
    }
    snapshot_tokens.reserve(prompt.size());
    snapshot_tokens.assign(prompt.begin(), prompt.begin() + count);
    // A live continuation can already be beyond the desired snapshot point.
    // Keep its existing immutable checkpoint; never snapshot mismatched state.
    prompt_snapshot_attempted = prefill_offset > count;
    auto& state = dynamic_cast<TextRunnerState&>(lease->state());
    if (lease->cache_hit()) {
      runner->PreparePrefixReuse(
          state,
          std::span<const TextRunnerToken>(prompt).first(prefill_offset));
    }
    ngram_baseline = runner->NgramRows(state);
  }

  [[nodiscard]] std::size_t Aligned(std::size_t position) const noexcept {
    return position - position % alignment;
  }

  /// Whether to capture the aligned prompt tail `aligned` as well. A state
  /// that checkpoints inside the pass reserves it now. If the adapter cannot
  /// predict an in-pass checkpoint, splitting the pass there costs a pass
  /// over the whole context and moves the complete prompt capture to the
  /// aligned tail (an unchanged retry then re-prefills its last rows). A chat
  /// turn keeps the complete prompt instead: a longer prompt restores the
  /// live frontier copies (kGenerated) or this turn's aligned stable
  /// boundary, at most kNearbyStableTokens back. A raw completion has no
  /// stable boundary, so it still splits rather than lose all reuse.
  [[nodiscard]] bool KeepsAlignedTail(std::size_t aligned) {
    std::size_t bytes;
    try {
      bytes = lease->CaptureBytes(aligned);
    } catch (const std::invalid_argument&) {
      return !retain_fallback && !lease->CaptureRefused(aligned);
    }
    return lease->TryReserveSnapshot(
        bytes, aligned, retain_fallback, SnapshotPurpose::kContinuation,
        std::span<const TextRunnerToken>(prompt).first(aligned));
  }

  ~Impl() {
    // The worker borrows this lease's state; join before any field is
    // destroyed.
    if (snapshot_future.valid())
      snapshot_future.wait();
    ReleaseRows();
  }

  // Before the lease hands the state to another request.
  void ReleaseRows() noexcept {
    if (!rows_reserved)
      return;
    rows_reserved = false;
    runner->ReleaseRowBlocks(dynamic_cast<TextRunnerState&>(lease->state()));
  }

  void CapturePromptSnapshot(bool wait = true) noexcept {
    if (boundary_capture) {
      if (!wait && snapshot_future.wait_for(std::chrono::seconds(0)) !=
                       std::future_status::ready)
        return;
      FinishSnapshot();
    }
    if (!prompt_snapshot_attempted)
      StartPromptSnapshot(wait);
    if (snapshot_future.valid()) {
      if (!wait && snapshot_future.wait_for(std::chrono::seconds(0)) !=
                       std::future_status::ready)
        return;
      FinishSnapshot();
    }
    if (prompt_snapshot_attempted && prefill_offset == snapshot_tokens.size() &&
        snapshot_tokens.size() < prompt.size()) {
      AdvancePromptTarget();
    }
  }

  void AdvancePromptTarget() noexcept {
    // Keep both the branching fallback and the complete prompt. The latter
    // is captured after first-token publication, as for ordinary requests.
    // Admission may refuse it without discarding the fallback.
    if (prompt_snapshot && retain_snapshot) {
      try {
        snapshot_metrics.snapshot_bytes +=
            lease->PublishSnapshot(snapshot_tokens, std::move(prompt_snapshot),
                                   fallback_position != 0);
      } catch (...) {
        lease->SkipSnapshot(SnapshotEventReason::kCaptureFailure,
                            snapshot_bytes, snapshot_tokens.size());
      }
    }
    prompt_snapshot.reset();
    retain_snapshot = false;
    fallback_position = snapshot_tokens.size();
    // Take this turn's stable boundary next, before the complete prompt.
    // The boundary is a prefix of whatever the client sends next, while the
    // complete prompt ends in assistant framing the client may rewrite.
    if (stable_prefix_position > snapshot_tokens.size() &&
        stable_prefix_position < prompt.size()) {
      snapshot_tokens.assign(prompt.begin(),
                             prompt.begin() + stable_prefix_position);
      stable_prefix_position = 0;
    } else {
      snapshot_tokens = prompt;
    }
    prompt_snapshot_attempted = false;
  }

  void StartPromptSnapshot(bool wait) noexcept {
    if (prompt_snapshot_attempted || prefill_offset != snapshot_tokens.size()) {
      return;
    }
    prompt_snapshot_attempted = true;

    TextRunnerCapabilities capabilities;
    try {
      capabilities = runner->Descriptor().capabilities;
    } catch (...) {
      return;
    }
    if (!capabilities.prefix_reuse || !capabilities.snapshot ||
        !capabilities.fork) {
      return;
    }
    if (lease->cache_hit() && !lease->restored_from_disk() &&
        lease->cached_tokens() == snapshot_tokens.size() &&
        lease->HasSnapshotFor(snapshot_tokens)) {
      return;
    }

    const TextRunnerState* state = nullptr;
    try {
      state = &dynamic_cast<const TextRunnerState&>(lease->state());
    } catch (...) {
      return;
    }
    snapshot_bytes = 0;
    try {
      if (state->CheckpointPosition() != snapshot_tokens.size()) {
        lease->SkipSnapshot(SnapshotEventReason::kCaptureFailure, 0,
                            snapshot_tokens.size());
        return;
      }
      snapshot_bytes = lease->CaptureBytes();
    } catch (...) {
      lease->SkipSnapshot(SnapshotEventReason::kCaptureFailure, 0,
                          snapshot_tokens.size());
      return;
    }

    retain_snapshot = false;
    try {
      retain_snapshot = lease->TryReserveSnapshot(
          snapshot_bytes, snapshot_tokens.size(),
          retain_fallback && (fallback_position == 0 ||
                              snapshot_tokens.size() == prompt.size()),
          retain_fallback && snapshot_tokens.size() == prompt.size()
              ? SnapshotPurpose::kRetry
              : SnapshotPurpose::kContinuation,
          snapshot_tokens);
    } catch (...) {
      return;
    }
    if (!retain_snapshot)
      return;

    snapshot_start = std::chrono::steady_clock::now();
    try {
      // A warm prefill must await its fallback before mutating recurrent
      // state. Run that copy on this worker instead of starting a thread
      // only to join it. Post-token captures remain asynchronous.
      snapshot_future =
          std::async(wait ? std::launch::deferred : std::launch::async, [this] {
            // Report the capture's own time, not how long the
            // scheduler took to look at it (a peer's prefill pass).
            const struct Done {
              std::chrono::steady_clock::time_point& at;
              ~Done() { at = std::chrono::steady_clock::now(); }
            } done{snapshot_done};
            return lease->Capture();
          });
    } catch (...) {
      if (retain_snapshot)
        lease->SkipSnapshot(SnapshotEventReason::kCaptureFailure,
                            snapshot_bytes, snapshot_tokens.size());
    }
  }

  void FinishPromptSnapshot() noexcept {
    try {
      prompt_snapshot = snapshot_future.get();
    } catch (...) {
      prompt_snapshot.reset();
    }
    // The worker's completion time is visible after get().
    snapshot_metrics.snapshot_ms +=
        std::chrono::duration<double, std::milli>(
            std::max(snapshot_done, snapshot_start) - snapshot_start)
            .count();
    if (prompt_snapshot == nullptr) {
      if (retain_snapshot) {
        lease->SkipSnapshot(SnapshotEventReason::kCaptureFailure,
                            snapshot_bytes, snapshot_tokens.size());
      }
      return;
    }

    if (retain_snapshot && prompt_snapshot->PayloadBytes() != snapshot_bytes) {
      lease->SkipSnapshot(SnapshotEventReason::kReservationMismatch,
                          prompt_snapshot->PayloadBytes(),
                          snapshot_tokens.size());
      retain_snapshot = false;
    }
    if (!retain_snapshot)
      prompt_snapshot.reset();
  }

  void FinishSnapshot() noexcept {
    if (!boundary_capture) {
      FinishPromptSnapshot();
      return;
    }
    try {
      (void)snapshot_future.get();
    } catch (...) {
      // The boundary worker handles failed capture/admission internally.
    }
    boundary_capture = false;
  }

  void CaptureBoundarySnapshot(
      std::size_t position,
      SnapshotPurpose purpose = SnapshotPurpose::kHistory) noexcept {
    if (!overlap_snapshots) {
      // A single execution slot has no peer work to overlap with the copy.
      CaptureBoundarySnapshotNow(position, purpose);
      return;
    }
    // The scheduler already parks leases with a pending snapshot. Reuse that
    // path so allocation, eviction and copying do not stall unrelated users.
    // Direct callers and cancellation join before touching this lease again.
    try {
      snapshot_future =
          std::async(std::launch::async, [this, position, purpose] {
            CaptureBoundarySnapshotNow(position, purpose);
            return std::unique_ptr<TextRunnerSnapshot>{};
          });
      boundary_capture = true;
    } catch (...) {
      // Optional caching must not fail the request if a worker cannot start.
    }
  }

  void CaptureBoundarySnapshotNow(
      std::size_t position,
      SnapshotPurpose purpose = SnapshotPurpose::kHistory) noexcept {
    const auto started = std::chrono::steady_clock::now();
    std::size_t bytes = 0;
    bool reserved = false;
    try {
      const auto capabilities = runner->Descriptor().capabilities;
      if (!capabilities.prefix_reuse || !capabilities.snapshot ||
          !capabilities.fork)
        return;
      const auto& state = dynamic_cast<const TextRunnerState&>(lease->state());
      if (state.CheckpointPosition() != position)
        return;
      const auto prefix =
          std::span<const TextRunnerToken>(prompt).first(position);
      bytes = lease->CaptureBytes();
      // Intermediate copies must not displace the frontier this request
      // branched from, including its stable image/reasoning fallback.
      // Copies other requests depend on compete like continuation
      // boundaries; the rest give way under pressure.
      if (!lease->HasSnapshotFor(prefix))
        reserved = lease->TryReserveSnapshot(bytes, position, true, purpose);
      if (!reserved)
        return;
      auto snapshot = lease->Capture();
      if (snapshot) {
        snapshot_metrics.snapshot_bytes += lease->PublishSnapshot(
            {prefix.begin(), prefix.end()}, std::move(snapshot), true);
        reserved = false;
      }
    } catch (...) {
    }
    if (reserved)
      lease->SkipSnapshot(SnapshotEventReason::kCaptureFailure, bytes,
                          position);
    const auto elapsed = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - started)
                             .count();
    snapshot_metrics.snapshot_ms += elapsed;
  }

  std::shared_ptr<TextModelRunner> runner;
  std::unique_ptr<ComponentTextCache::Lease> lease;
  std::vector<TextRunnerToken> prompt;
  std::vector<TextRunnerToken> snapshot_tokens;
  /// Requested checkpoint positions inside the prompt.
  std::vector<std::size_t> checkpoints;
  /// Checkpoints shared with other requests, retained like continuations.
  std::vector<std::size_t> shared_checkpoints;
  bool boundary_capture{false};
  std::vector<TextRunnerToken> generated;
  std::size_t prefill_offset{0};
  bool decode_ready{false};
  /// The leased state's cumulative n-gram rows before this request ran.
  TextRunnerNgramRows ngram_baseline;
  // A throwing model call may have partially mutated device state. Never
  // publish that state as a live continuation, even if its position is stale.
  bool state_reusable{true};
  // The caller's cancellation poll. Checked before each prefill step, and
  // re-armed after a step that runs to completion (see Request::Prefill), so
  // a request cancelled between steps keeps the frontier it reached.
  CancellationCheck cancelled;
  bool stopped{false};
  std::optional<TextDecodeSelection> pending_selection;
  sampling::SamplerState sampler;
  std::shared_ptr<void> request_memory;
  std::shared_ptr<const TextPromptContext> context;
  bool retain_fallback{false};
  bool overlap_snapshots{false};
  // ReserveRows holds row blocks on this lease's state.
  bool rows_reserved{false};
  std::size_t reserved_rows{0};
  mutable std::chrono::steady_clock::time_point memory_logged{};
  std::size_t fallback_position{0};
  /// TextRunnerCapabilities::prefill_alignment.
  std::size_t alignment{1};
  /// This turn's stable boundary when the reused frontier sits before it, so
  /// the boundary is checkpointed after the frozen fallback instead of being
  /// skipped. Zero once taken, or when the two positions coincide.
  std::size_t stable_prefix_position{0};
  [[nodiscard]] std::span<const std::uint8_t> InputIdentity(
      std::size_t token_count) const {
    return context ? context->CacheIdentity(token_count)
                   : std::span<const std::uint8_t>{};
  }
  bool prompt_snapshot_attempted{false};
  std::shared_ptr<const TextRunnerSnapshot> prompt_snapshot;
  TextRunnerPool::Request::CommitMetrics snapshot_metrics;
  std::size_t snapshot_bytes{0};
  bool retain_snapshot{false};
  std::chrono::steady_clock::time_point snapshot_start;
  // Written by the capture worker; read only after its future settles.
  std::chrono::steady_clock::time_point snapshot_done;
  std::future<std::unique_ptr<TextRunnerSnapshot>> snapshot_future;
};

TextRunnerPool::Request::Request() = default;

TextRunnerPool::Request::Request(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

void TextRunnerPool::Request::CapturePromptSnapshot() {
  if (impl_)
    impl_->CapturePromptSnapshot();
}

bool TextRunnerPool::Request::PreparePromptSnapshot() {
  if (impl_)
    impl_->CapturePromptSnapshot(false);
  return !impl_ || !impl_->snapshot_future.valid();
}

bool TextRunnerPool::Request::SnapshotPending() const {
  return impl_ && impl_->snapshot_future.valid() &&
         impl_->snapshot_future.wait_for(std::chrono::seconds(0)) !=
             std::future_status::ready;
}

bool TextRunnerPool::Request::SnapshotPendingUntil(
    std::chrono::steady_clock::time_point deadline) const {
  return impl_ && impl_->snapshot_future.valid() &&
         impl_->snapshot_future.wait_until(deadline) !=
             std::future_status::ready;
}

std::optional<TextDecodeSelection>
TextRunnerPool::Request::PreviewFirstToken() {
  if (!impl_ || !impl_->decode_ready || !impl_->generated.empty() ||
      impl_->pending_selection || impl_->stopped)
    return std::nullopt;
  auto sampler = impl_->sampler;
  return impl_->runner->PreviewFirstToken(
      dynamic_cast<TextRunnerState&>(impl_->lease->state()), sampler);
}

TextRunnerPool::Request::~Request() = default;

TextRunnerPool::Request::Request(Request&&) noexcept = default;

TextRunnerPool::Request& TextRunnerPool::Request::operator=(
    Request&&) noexcept = default;

TextRunnerPool::Request::operator bool() const noexcept {
  return impl_ != nullptr && static_cast<bool>(impl_->lease);
}

bool TextRunnerPool::Request::cache_hit() const noexcept {
  return impl_ != nullptr && impl_->lease->cache_hit();
}

std::size_t TextRunnerPool::Request::cached_prompt_tokens() const noexcept {
  return impl_ != nullptr ? impl_->lease->cached_tokens() : 0;
}

ContinuationLookup TextRunnerPool::Request::cache_lookup() const noexcept {
  return impl_ != nullptr ? impl_->lease->lookup() : ContinuationLookup{};
}

std::size_t TextRunnerPool::Request::cache_restore_bytes() const noexcept {
  return impl_ != nullptr ? impl_->lease->restored_snapshot_bytes() : 0;
}

double TextRunnerPool::Request::cache_restore_ms() const noexcept {
  return impl_ != nullptr ? impl_->lease->restore_ms() : 0.0;
}

std::string TextRunnerPool::Request::HeldText() const {
  if (impl_ == nullptr)
    return {};
  return impl_->runner->HeldText(
      dynamic_cast<const TextRunnerState&>(impl_->lease->state()),
      impl_->pending_selection ? std::optional(impl_->pending_selection->token)
                               : std::nullopt);
}

TextRunnerNgramRows TextRunnerPool::Request::ngram_rows() const {
  if (impl_ == nullptr)
    return {};
  const auto now = impl_->runner->NgramRows(
      dynamic_cast<const TextRunnerState&>(impl_->lease->state()));
  const auto& base = impl_->ngram_baseline;
  return {now.rows - base.rows, now.dedup_rows - base.dedup_rows,
          now.cache_hits - base.cache_hits, now.disk_reads - base.disk_reads};
}

std::shared_ptr<const TextPromptContext> TextRunnerPool::Request::readmission()
    const {
  if (impl_ == nullptr || !impl_->decode_ready || !impl_->generated.empty())
    return nullptr;
  return impl_->runner->PrefillReadmission(
      dynamic_cast<TextRunnerState&>(impl_->lease->state()), impl_->context);
}

std::optional<AbliterationReport> TextRunnerPool::Request::abliteration_report()
    const {
  if (impl_ == nullptr)
    return std::nullopt;
  return impl_->runner->DynamicAbliteration(
      dynamic_cast<TextRunnerState&>(impl_->lease->state()));
}

bool TextRunnerPool::Request::cache_disk_hit() const noexcept {
  return impl_ != nullptr && impl_->lease->restored_from_disk();
}

std::optional<ComponentCacheMetrics>
TextRunnerPool::Request::component_cache_metrics() const {
  auto report = impl_ ? std::optional(impl_->lease->Metrics()) : std::nullopt;
  if (report)
    report->prefilled = impl_->prefill_offset - impl_->lease->cached_tokens();
  return report;
}

std::size_t TextRunnerPool::Request::prompt_tokens() const noexcept {
  return impl_ != nullptr ? impl_->prompt.size() : 0;
}

bool TextRunnerPool::Request::prefill_complete() const noexcept {
  return impl_ != nullptr && impl_->decode_ready;
}

std::shared_ptr<const TextPromptContext> TextRunnerPool::Request::context()
    const noexcept {
  return impl_ ? impl_->context : nullptr;
}

std::span<const TextRunnerToken> TextRunnerPool::Request::prompt()
    const noexcept {
  return impl_ != nullptr ? std::span<const TextRunnerToken>(impl_->prompt)
                          : std::span<const TextRunnerToken>{};
}

std::size_t TextRunnerPool::Request::prefill_position() const noexcept {
  return impl_ != nullptr ? impl_->prefill_offset : 0;
}

std::span<const std::uint8_t> TextRunnerPool::Request::input_identity(
    std::size_t token_count) const {
  return impl_ != nullptr ? impl_->InputIdentity(token_count)
                          : std::span<const std::uint8_t>{};
}

std::size_t TextRunnerPool::Request::ShareCheckpoint(
    std::size_t common_tokens) {
  if (!*this || impl_->decode_ready || impl_->stopped)
    return 0;
  const auto capabilities = impl_->runner->Descriptor().capabilities;
  if (!capabilities.incremental_prefill || !capabilities.prefix_reuse ||
      !capabilities.snapshot || !capabilities.fork)
    return 0;
  // A component cache keeps a shared checkpoint only on its disk. Without
  // one, a peer would wait for a capture that is never kept and then
  // prefill cold anyway, and the split pass would buy nothing.
  if (!impl_->lease->KeepsBranchPoints())
    return 0;
  // The complete prompt is retained only after decoding starts; share the
  // last prefill position instead so peers can start sooner.
  const auto target =
      impl_->Aligned(std::min(common_tokens, impl_->prompt.size() - 1));
  const auto offset = impl_->prefill_offset;
  if (target < offset)
    return 0;
  // A peer can arrive while the stable-boundary copy is pending, or just
  // after it was published. Reuse that nearby frontier instead of inserting
  // another pass a few tokens later (for example, splitting framing 6 + 1).
  // That includes a frontier at the target itself: a peer whose prompt ends
  // one token past the leader's stable boundary arrives while the leader
  // waits there for the copy.
  // A peer restores only an aligned prompt checkpoint below its prompt end
  // (ComponentTextCache::Acquire): an unaligned reused frontier gains it
  // nothing to wait for.
  if (offset && offset % impl_->alignment == 0 &&
      target - offset <= kSharedCheckpointSlack) {
    const bool capturing =
        impl_->snapshot_future.valid() &&
        (impl_->boundary_capture || impl_->snapshot_tokens.size() == offset);
    const bool published =
        impl_->fallback_position == offset &&
        impl_->lease->HasSnapshotFor(
            std::span<const TextRunnerToken>(impl_->prompt).first(offset));
    if (capturing || published)
      return offset;
  }
  if (target == offset)
    return 0;
  // Prefill already publishes the fallback, this turn's stable boundary and
  // intermediate checkpoints before advancing past them.
  std::size_t planned = 0;
  const auto consider = [&](std::size_t position) {
    if (position > offset && position <= target && position > planned)
      planned = position;
  };
  if (impl_->snapshot_tokens.size() < impl_->prompt.size())
    consider(impl_->snapshot_tokens.size());
  consider(impl_->stable_prefix_position);
  for (const auto position : impl_->checkpoints)
    consider(position);
  auto& checkpoints = impl_->checkpoints;
  const auto position =
      planned != 0 && target - planned <= kSharedCheckpointSlack ? planned
                                                                 : target;
  if (position == target && !std::ranges::binary_search(checkpoints, target))
    checkpoints.insert(std::ranges::upper_bound(checkpoints, target), target);
  // Prompt snapshots are retained as continuation boundaries already.
  if (std::ranges::binary_search(checkpoints, position))
    impl_->shared_checkpoints.push_back(position);
  return position;
}

TextPrefillStep TextRunnerPool::Request::Prefill(std::size_t max_input_tokens,
                                                 bool lone) {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (impl_->pending_selection.has_value()) {
    throw std::logic_error(
        "text runner cannot prefill with a pending decode token");
  }
  if (impl_->stopped) {
    throw std::logic_error("text runner request already stopped");
  }
  if (impl_->decode_ready) {
    return {
        .consumed_tokens = 0,
        .decode_ready = true,
    };
  }
  if (max_input_tokens == 0) {
    throw std::invalid_argument(
        "text runner prefill budget must be at least one token");
  }

  // A step after this request's own steps starts on the alignment: a pass
  // continuing an unaligned prompt pass would not match one pass over the
  // prompt when sparse tiles group queries from the pass start.
  assert(impl_->prefill_offset == impl_->lease->cached_tokens() ||
         impl_->prefill_offset % impl_->alignment == 0);
  // Stop exactly on the next shared-prefix boundary so it can be persisted.
  // Direct callers join any capture before mutating its borrowed state.
  impl_->CapturePromptSnapshot();
  const auto snapshot_position = impl_->snapshot_tokens.size();
  while (!impl_->checkpoints.empty() &&
         impl_->checkpoints.front() <= impl_->prefill_offset)
    impl_->checkpoints.erase(impl_->checkpoints.begin());
  if (!impl_->checkpoints.empty())
    max_input_tokens = std::min(
        max_input_tokens, impl_->checkpoints.front() - impl_->prefill_offset);
  // A budget-limited pass ends on an aligned position, so the next pass
  // continues the prompt exactly: shorter, or a budget below the alignment
  // runs to the next one. Every capture boundary is aligned already, so
  // neither crosses one.
  if (const auto end = impl_->prefill_offset + max_input_tokens;
      end < impl_->prompt.size() && end % impl_->alignment != 0) {
    const auto over = end % impl_->alignment;
    max_input_tokens =
        max_input_tokens > over
            ? max_input_tokens - over
            : std::min(max_input_tokens + impl_->alignment - over,
                       impl_->prompt.size() - impl_->prefill_offset);
  }

  auto& state = dynamic_cast<TextRunnerState&>(impl_->lease->state());
  state.SetLonePrefill(lone);
  bool in_pass = false;
  if (!impl_->prompt_snapshot_attempted &&
      impl_->prefill_offset < snapshot_position &&
      snapshot_position < impl_->prompt.size() &&
      impl_->runner->Descriptor().capabilities.in_pass_checkpoint) {
    auto bytes = impl_->runner->PrefillCheckpointBytes(
        state, impl_->prompt, impl_->prefill_offset, max_input_tokens,
        snapshot_position);
    if (bytes) {
      bytes = impl_->lease->CaptureBytes(snapshot_position);
      in_pass = impl_->lease->TryReserveSnapshot(
          *bytes, snapshot_position,
          impl_->retain_fallback && impl_->fallback_position == 0,
          SnapshotPurpose::kContinuation, impl_->snapshot_tokens);
      if (in_pass) {
        impl_->snapshot_bytes = *bytes;
        impl_->retain_snapshot = true;
        impl_->prompt_snapshot_attempted = true;
      }
    }
  }
  if (!in_pass && impl_->prefill_offset < snapshot_position)
    max_input_tokens =
        std::min(max_input_tokens, snapshot_position - impl_->prefill_offset);

  const std::size_t remaining = impl_->prompt.size() - impl_->prefill_offset;
  if (impl_->cancelled && impl_->cancelled())
    throw std::runtime_error("generation cancelled");
  impl_->state_reusable = false;
  // Complete the model frontier at the cache boundary, including logits and
  // draft catch-up. Its snapshot can then be restored independently.
  auto frontier = !in_pass && impl_->prefill_offset < snapshot_position
                      ? snapshot_position
                      : impl_->prompt.size();
  if (!impl_->checkpoints.empty())
    frontier = std::min(frontier, impl_->checkpoints.front());
  const auto model_prompt =
      std::span<const TextRunnerToken>(impl_->prompt).first(frontier);
  std::unique_ptr<TextRunnerSnapshot> captured;
  double capture_ms = 0;
  TextModelRunner::PrefillCheckpoint checkpoint{snapshot_position, {}};
  if (in_pass)
    checkpoint.capture = [&] {
      const auto start = std::chrono::steady_clock::now();
      try {
        captured = impl_->lease->Capture();
      } catch (...) {
        // Refusing optional retention does not invalidate the live pass.
        captured.reset();
      }
      capture_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count();
    };
  // A runner must either roll back an interrupted step or finish it before
  // cancellation can retain the completed conversation frontier.
  const auto capabilities = impl_->runner->Descriptor().capabilities;
  const bool finish_step = capabilities.partial_prefill_retention &&
                           !capabilities.prefill_rollback && impl_->cancelled;
  struct Rearm {
    TextRunnerState* state;
    const CancellationCheck* check;
    ~Rearm() {
      if (state != nullptr)
        state->SetCancellationCheck(*check);
    }
  } rearm{finish_step ? &state : nullptr, &impl_->cancelled};
  if (finish_step)
    state.SetCancellationCheck({});
  // The following step starts at this frontier and stops at the next one, so
  // a runner may read its inputs during this step.
  auto lookahead_end = impl_->prompt.size();
  for (const auto point : impl_->checkpoints)
    if (point > frontier)
      lookahead_end = std::min(lookahead_end, point);
  if (snapshot_position > frontier)
    lookahead_end = std::min(lookahead_end, snapshot_position);
  struct ClearLookahead {
    TextRunnerState& state;
    ~ClearLookahead() { state.SetPrefillLookahead({}); }
  } clear_lookahead{state};
  state.SetPrefillLookahead(std::span<const TextRunnerToken>(impl_->prompt)
                                .subspan(frontier, lookahead_end - frontier));
  auto step =
      impl_->runner->Prefill(state, model_prompt, impl_->prefill_offset,
                             max_input_tokens, in_pass ? &checkpoint : nullptr);
  step.checkpoint_ms += capture_ms;
  if (step.interrupted) {
    if (!capabilities.prefill_rollback || step.consumed_tokens ||
        step.decode_ready || !impl_->cancelled || !impl_->cancelled() ||
        state.CheckpointPosition() != impl_->prefill_offset)
      throw std::runtime_error("invalid interrupted prefill frontier");
    impl_->state_reusable = true;
    throw std::runtime_error("generation cancelled");
  }
  const std::size_t maximum_consumed = std::min(remaining, max_input_tokens);
  if (step.consumed_tokens == 0 || step.consumed_tokens > maximum_consumed) {
    throw std::runtime_error(
        "text runner returned an invalid prefill token count");
  }

  impl_->prefill_offset += step.consumed_tokens;
  const bool reached_frontier = impl_->prefill_offset == impl_->prompt.size();
  if (step.decode_ready != (impl_->prefill_offset == model_prompt.size())) {
    throw std::runtime_error(
        "text runner returned an inconsistent prefill boundary");
  }
  impl_->decode_ready = reached_frontier;
  step.decode_ready = reached_frontier;
  impl_->state_reusable = true;
  if (in_pass) {
    impl_->snapshot_metrics.snapshot_ms += step.checkpoint_ms;
    if (!captured || impl_->prefill_offset <= snapshot_position ||
        captured->PayloadBytes() != impl_->snapshot_bytes) {
      impl_->lease->SkipSnapshot(SnapshotEventReason::kReservationMismatch,
                                 captured ? captured->PayloadBytes() : 0,
                                 snapshot_position);
      impl_->retain_snapshot = false;
    } else {
      impl_->prompt_snapshot = std::move(captured);
    }
    impl_->AdvancePromptTarget();
  }
  if (!reached_frontier && impl_->prefill_offset == snapshot_position)
    impl_->CapturePromptSnapshot(false);
  const bool history = !impl_->checkpoints.empty() &&
                       impl_->checkpoints.front() == impl_->prefill_offset;
  if (history)
    impl_->checkpoints.erase(impl_->checkpoints.begin());
  // A prompt/fallback capture also persists this boundary. Do not start a
  // second worker over the same state or replace its pending result.
  const bool shared_with_peers =
      history &&
      std::ranges::find(impl_->shared_checkpoints, impl_->prefill_offset) !=
          impl_->shared_checkpoints.end();
  if (history && impl_->prefill_offset != snapshot_position)
    impl_->CaptureBoundarySnapshot(
        impl_->prefill_offset, shared_with_peers ? SnapshotPurpose::kBranchPoint
                                                 : SnapshotPurpose::kHistory);
  return step;
}

TextDecodeSelection TextRunnerPool::Request::SelectNext() {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (!impl_->decode_ready) {
    throw std::logic_error(
        "text runner cannot decode before prefill completes");
  }
  if (impl_->pending_selection.has_value()) {
    throw std::logic_error(
        "text runner decode token must be advanced before selecting another");
  }
  if (impl_->stopped) {
    throw std::logic_error("text runner request already stopped");
  }

  impl_->state_reusable = false;
  auto selection = impl_->runner->SelectNext(
      dynamic_cast<TextRunnerState&>(impl_->lease->state()), impl_->sampler);
  impl_->state_reusable = true;
  if (selection.stop) {
    impl_->stopped = true;
    return selection;
  }
  impl_->sampler.Accept(selection.token);
  impl_->generated.push_back(selection.token);
  impl_->pending_selection = selection;
  return selection;
}

bool TextRunnerPool::Request::ForceReasoningEnd() {
  if (!*this || impl_->stopped)
    return false;
  const std::optional<sampling::TokenId> last =
      impl_->generated.empty()
          ? std::nullopt
          : std::optional<sampling::TokenId>(impl_->generated.back());
  return impl_->sampler.ForceReasoningEnd(last);
}

bool TextRunnerPool::Request::ReasoningOpen() const noexcept {
  return *this && impl_->sampler.InReasoning();
}

void TextRunnerPool::Request::Advance() {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (!impl_->pending_selection.has_value()) {
    throw std::logic_error(
        "text runner request has no selected token to advance");
  }
  impl_->CapturePromptSnapshot();
  impl_->state_reusable = false;
  impl_->runner->Advance(dynamic_cast<TextRunnerState&>(impl_->lease->state()),
                         impl_->pending_selection->token);
  impl_->pending_selection.reset();
  impl_->state_reusable = true;
}

TextDecodeStep TextRunnerPool::Request::DecodeStep(
    std::size_t max_tokens, std::size_t resident_requests) {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (!impl_->decode_ready) {
    throw std::logic_error(
        "text runner cannot decode before prefill completes");
  }
  if (impl_->pending_selection.has_value()) {
    throw std::logic_error(
        "text runner cannot decode a step with a pending token");
  }
  if (impl_->stopped) {
    throw std::logic_error("text runner request already stopped");
  }
  if (max_tokens == 0) {
    throw std::invalid_argument(
        "text runner decode step budget must be at least one token");
  }

  impl_->CapturePromptSnapshot();
  impl_->state_reusable = false;
  auto& state = dynamic_cast<TextRunnerState&>(impl_->lease->state());
  state.SetResidentRequests(std::max<std::size_t>(resident_requests, 1));
  auto step = impl_->runner->DecodeStep(state, max_tokens, impl_->sampler);
  if (step.selections.size() > max_tokens ||
      (step.selections.empty() && !step.stop)) {
    throw std::runtime_error("text runner returned an invalid decode step");
  }
  for (const auto& selection : step.selections) {
    if (selection.stop) {
      throw std::runtime_error(
          "text runner decode step contains an embedded stop selection");
    }
    impl_->sampler.Accept(selection.token);
    impl_->generated.push_back(selection.token);
  }
  impl_->stopped = step.stop;
  impl_->state_reusable = true;
  return step;
}

TextRunnerState& TextRunnerPool::Request::PrepareScore(
    std::span<const TextRunnerToken> tokens) {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (impl_->pending_selection.has_value() || !impl_->generated.empty() ||
      impl_->stopped) {
    throw std::logic_error("text runner can score only an undecoded prompt");
  }
  if (tokens.empty()) {
    throw std::invalid_argument("text runner has no tokens to score");
  }
  // The last token is scored, not written.
  if (tokens.size() - 1 > ReservedDecodeTokens()) {
    throw std::length_error("scored tokens exceed the reserved rows");
  }
  // Join any capture still copying this state. A complete prompt then takes
  // its remaining targets (fallback, stable prefix, complete prompt): each
  // call captures the current one and advances to the next. A partly fed
  // prompt is completed by the scoring passes themselves, so it keeps only
  // what its prefill steps captured.
  for (int target = 0; target < (impl_->decode_ready ? 3 : 1); ++target)
    impl_->CapturePromptSnapshot();
  // The scored tail is not prompt state: nothing may publish it.
  impl_->stopped = true;
  impl_->state_reusable = false;
  auto& state = dynamic_cast<TextRunnerState&>(impl_->lease->state());
  state.SetResidentRequests(1);
  return state;
}

void TextRunnerPool::Request::CheckScores(
    std::span<const TextRunnerToken> tokens,
    std::span<const sampling::TokenLogprobs> scored) {
  if (scored.size() != tokens.size()) {
    throw std::runtime_error("text runner returned an invalid score count");
  }
  for (std::size_t index = 0; index < tokens.size(); ++index) {
    if (scored[index].selected.token != tokens[index])
      throw std::runtime_error("text runner scored a different token");
  }
}

std::vector<sampling::TokenLogprobs> TextRunnerPool::Request::Score(
    std::span<const TextRunnerToken> tokens) {
  auto& state = PrepareScore(tokens);
  auto scored = impl_->runner->ScoreTokens(state, impl_->prompt, tokens);
  CheckScores(tokens, scored);
  return scored;
}

TextRunnerPool::Request::CommitMetrics TextRunnerPool::Request::Commit() {
  if (!*this) {
    throw std::logic_error("text runner request is empty");
  }
  if (!impl_->decode_ready) {
    throw std::logic_error(
        "text runner cannot commit before prefill completes");
  }
  if (impl_->pending_selection.has_value()) {
    if (impl_->runner->Descriptor().capabilities.final_token_advance_required) {
      throw std::logic_error(
          "text runner cannot commit an unadvanced decode token");
    }
    impl_->pending_selection.reset();
  }

  impl_->CapturePromptSnapshot();
  auto& state = dynamic_cast<TextRunnerState&>(impl_->lease->state());
  state.SetCancellationCheck({});
  LogMemory("release", true);
  impl_->ReleaseRows();
  if (!impl_->runner->Descriptor().capabilities.prefix_reuse) {
    impl_->lease->Invalidate();
    impl_.reset();
    return {};
  }
  const auto capabilities = impl_->runner->Descriptor().capabilities;
  std::vector<ContinuationToken> checkpoint = impl_->prompt;
  checkpoint.insert(checkpoint.end(), impl_->generated.begin(),
                    impl_->generated.end());
  const std::size_t position = state.CheckpointPosition();
  if (position < impl_->lease->cached_tokens() ||
      position > checkpoint.size()) {
    throw std::runtime_error(
        "text runner checkpoint is outside executed token history: position=" +
        std::to_string(position) +
        " cached=" + std::to_string(impl_->lease->cached_tokens()) +
        " prompt=" + std::to_string(impl_->prompt.size()) +
        " generated=" + std::to_string(impl_->generated.size()));
  }
  checkpoint.resize(position);
  // As in Cancel: an unaligned prefill frontier is not kept live. The lease
  // drops a component state after publishing the prompt snapshot, which
  // reads its positions. A state that switched dynamic profiles is also
  // discarded (LiveStateReusable).
  if ((position % impl_->alignment != 0 &&
       position > impl_->lease->cached_tokens() &&
       position <= impl_->prefill_offset) ||
      !impl_->runner->LiveStateReusable(state)) {
    checkpoint.clear();
  }
  // Caching the finished request is optional: a cache failure here (no
  // metadata room, a refused publication) leaves it uncached, and the
  // request, whose output is complete, still succeeds.
  const auto commit_failed = [&](const std::exception& error) noexcept {
    try {
      Logger::Info("cache",
                   std::string("event=commit_failed reason=") + error.what());
    } catch (...) {
    }
    impl_->lease->Invalidate();
  };
  if (capabilities.snapshot && capabilities.fork) {
    CommitMetrics metrics = impl_->snapshot_metrics;
    try {
      metrics.snapshot_bytes += impl_->lease->Commit(
          std::move(impl_->snapshot_tokens), std::move(impl_->prompt_snapshot),
          std::move(checkpoint));
    } catch (const std::exception& error) {
      commit_failed(error);
    }
    metrics.component_cache = component_cache_metrics();
    if (metrics.component_cache) {
      metrics.disk_queued_bytes = metrics.component_cache->disk_queued_bytes;
      metrics.disk_enqueue_ms = metrics.component_cache->disk_enqueue_ms;
    }
    impl_.reset();
    return metrics;
  }

  CommitMetrics metrics;
  try {
    metrics.snapshot_bytes =
        impl_->lease->Commit({}, {}, std::move(checkpoint));
  } catch (const std::exception& error) {
    commit_failed(error);
  }
  impl_.reset();
  return metrics;
}

TextRunnerPool::Request::CommitMetrics
TextRunnerPool::Request::Cancel() noexcept {
  if (!*this)
    return {};
  try {
    // Join only an existing capture; cancellation must not start a new copy
    // or execute the pending selected token merely to retain the session.
    if (impl_->snapshot_future.valid())
      impl_->FinishSnapshot();
    auto& state = dynamic_cast<TextRunnerState&>(impl_->lease->state());
    state.SetCancellationCheck({});
    LogMemory("release", true);
    impl_->ReleaseRows();
    const auto capabilities = impl_->runner->Descriptor().capabilities;
    if (!capabilities.prefix_reuse) {
      Invalidate();
      return {};
    }
    std::vector<ContinuationToken> checkpoint;
    if (impl_->state_reusable &&
        (impl_->decode_ready ||
         impl_->prefill_offset == impl_->snapshot_tokens.size() ||
         impl_->prefill_offset == impl_->fallback_position ||
         // A retry cancelled before its first new chunk still holds the
         // previous request's complete, reusable prefix.
         (capabilities.partial_prefill_retention && impl_->prefill_offset))) {
      if (impl_->decode_ready)
        impl_->runner->PrepareCancellation(state);
      checkpoint.assign(impl_->prompt.begin(),
                        impl_->prompt.begin() + impl_->prefill_offset);
      if (impl_->decode_ready)
        checkpoint.insert(checkpoint.end(), impl_->generated.begin(),
                          impl_->generated.end());
      const auto position = state.CheckpointPosition();
      if (position < impl_->lease->cached_tokens() ||
          position > checkpoint.size())
        throw std::runtime_error(
            "cancelled checkpoint is outside completed work");
      checkpoint.resize(position);
      // This request's prefill frontier off the alignment cannot continue the
      // prompt exactly; a decoded or reused frontier is kept there. As in
      // Commit, the lease drops a component state after publishing, and a
      // state a dynamic profile turned ON in is never kept live.
      if ((position % impl_->alignment != 0 &&
           position > impl_->lease->cached_tokens() &&
           position <= impl_->prefill_offset) ||
          !impl_->runner->LiveStateReusable(state)) {
        checkpoint.clear();
      }
    }
    // An interrupted decode may leave the live state unusable, but its
    // earlier prompt captures still borrow valid prefix rows. Let the
    // component lease host those rows before resetting the slot in Commit.
    CommitMetrics metrics = impl_->snapshot_metrics;
    if (capabilities.snapshot && capabilities.fork) {
      metrics.snapshot_bytes += impl_->lease->Commit(
          std::move(impl_->snapshot_tokens), std::move(impl_->prompt_snapshot),
          std::move(checkpoint));
    } else {
      metrics.snapshot_bytes =
          impl_->lease->Commit({}, {}, std::move(checkpoint));
    }
    metrics.component_cache = component_cache_metrics();
    if (metrics.component_cache) {
      metrics.disk_queued_bytes = metrics.component_cache->disk_queued_bytes;
      metrics.disk_enqueue_ms = metrics.component_cache->disk_enqueue_ms;
    }
    impl_.reset();
    return metrics;
  } catch (...) {
    Invalidate();
    return {};
  }
}

void TextRunnerPool::Request::Invalidate() noexcept {
  if (impl_ != nullptr) {
    if (impl_->snapshot_future.valid())
      impl_->snapshot_future.wait();
    dynamic_cast<TextRunnerState&>(impl_->lease->state())
        .SetCancellationCheck({});
    LogMemory("release", true);
    impl_->ReleaseRows();
    impl_->lease->Invalidate();
    impl_.reset();
  }
}

TextRunnerPool::TextRunnerPool(
    std::shared_ptr<TextModelRunner> runner, std::size_t state_count,
    std::optional<TextRunnerDiskCacheOptions> disk_cache,
    std::size_t* pending_device_bytes)
    : impl_(std::make_unique<Impl>(std::move(runner), state_count,
                                   std::move(disk_cache),
                                   pending_device_bytes)) {}

TextRunnerPool::~TextRunnerPool() = default;

const TextModelRunner& TextRunnerPool::runner() const noexcept {
  return *impl_->validated.runner;
}

std::size_t TextRunnerPool::AdmissionRowBlocks(std::size_t rows) const {
  const auto pool = impl_->validated.runner->RowBlocks();
  if (pool.block_rows == 0)
    return 0;
  const std::size_t context = impl_->validated.descriptor.max_context;
  // Runners with row blocks retain only complete blocks behind every
  // writable frontier (a draft or pooled-indexer frontier included), and a
  // restore copies the block it splits: later captures add no copy-on-write
  // debt after a growing request has reserved its rows.
  return pool.AdmissionBlocks(rows, context, TextModelRunner::kRowBlockMargin);
}

bool TextRunnerPool::SlotReady(std::span<const TextRunnerToken> prompt,
                               const TextPromptContext* context,
                               bool reuse_prompt,
                               std::size_t cache_prefix_tokens) {
  return impl_->component_cache->PrepareAdmission(prompt, context, reuse_prompt,
                                                  cache_prefix_tokens);
}

bool TextRunnerPool::AdmissionReady(std::span<const TextRunnerToken> prompt,
                                    std::size_t max_new_tokens,
                                    const TextPromptContext* context,
                                    bool reuse_prompt,
                                    std::size_t cache_prefix_tokens) {
  const auto& runner = *impl_->validated.runner;
  std::size_t need = AdmissionRowBlocks(std::min<std::size_t>(
      impl_->validated.descriptor.max_context, prompt.size() + max_new_tokens));
  if (need == 0 || runner.RowBlocks().free_blocks >= need)
    return true;
  // A continued session's slot already maps the rows of its frontier, and a
  // restore maps the complete device blocks of its checkpoint;
  // Request::ReserveRows reserves only the blocks past them.
  const auto block_rows = runner.RowBlocks().block_rows;
  const auto continued = impl_->component_cache->ContinuedTokens(
      prompt, context, reuse_prompt, cache_prefix_tokens);
  const auto held = continued.live
                        ? runner.RowBlocks().MappedBlocks(continued.tokens)
                    : runner.RowBlocks().checkpoint_blocks_retained
                        ? continued.tokens / block_rows
                        : 0;
  need -= std::min(need, held);
  if (runner.RowBlocks().free_blocks >= need)
    return true;
  // kExhausted: nothing more will free; admit, and ReserveRows refuses.
  return impl_->component_cache->ReclaimRows(
             prompt, reuse_prompt,
             [&] { return runner.RowBlocks().free_blocks >= need; }, context,
             cache_prefix_tokens) != ComponentTextCache::RowReclaim::kWaiting;
}

std::size_t TextRunnerPool::WriteBackIdle(
    std::chrono::milliseconds idle_for) noexcept {
  return impl_->component_cache->WriteBackIdle(idle_for);
}

std::size_t TextRunnerPool::ReleaseIdleRewinds(
    std::chrono::milliseconds idle_for) {
  return impl_->component_cache->ReleaseIdleRewinds(idle_for);
}

bool TextRunnerPool::HostWritesPending() const {
  return impl_->component_cache->HostWritesPending();
}

bool TextRunnerPool::WriteBackDeferred() const noexcept {
  return impl_->component_cache->WriteBackDeferred();
}

void TextRunnerPool::Request::ReserveRows(std::size_t max_new_tokens) {
  if (!*this)
    throw std::logic_error("text runner request is empty");
  const auto& runner = *impl_->runner;
  if (runner.RowBlocks().block_rows == 0)
    return;
  const std::size_t limit = runner.Descriptor().max_context;
  const std::size_t rows =
      impl_->prompt.size() +
      std::min(max_new_tokens, limit - impl_->prompt.size());
  runner.ReserveRowBlocks(dynamic_cast<TextRunnerState&>(impl_->lease->state()),
                          rows);
  impl_->rows_reserved = true;
  impl_->reserved_rows = rows;
}

void TextRunnerPool::Request::LogMemory(std::string_view reason,
                                        bool force) const noexcept {
  if (!*this || !Logger::Enabled(LogLevel::kInfo))
    return;
  try {
    const auto now = std::chrono::steady_clock::now();
    if (!force && now - impl_->memory_logged < std::chrono::seconds(10))
      return;
    const auto details = impl_->runner->MemoryReport(
        dynamic_cast<TextRunnerState&>(impl_->lease->state()));
    if (details.empty())
      return;
    impl_->memory_logged = now;
    std::ostringstream line;
    line << "event=usage reason=" << reason << " request_state=" << impl_.get()
         << " prompt_tokens=" << impl_->prompt.size()
         << " generated_tokens=" << impl_->generated.size()
         << " kv_reserved_rows=" << impl_->reserved_rows
         << " request_token_capacity_bytes="
         << (impl_->prompt.capacity() + impl_->generated.capacity() +
             impl_->snapshot_tokens.capacity()) *
                sizeof(TextRunnerToken)
         << ' ' << details << ' ' << Logger::MemoryStatus();
    if (const auto metrics = component_cache_metrics()) {
      line << " cache_ledger_total_bytes=" << metrics->ledger.total_bytes;
      constexpr const char* names[]{
          "backing_free",  "backing_assigned", "backing_materialized",
          "private_state", "private_tail",     "metadata",
          "staging"};
      static_assert(std::size(names) == cache::kResourceCategoryCount);
      for (std::size_t i = 0; i < cache::kResourceCategoryCount; ++i)
        line << " cache_" << names[i] << "_bytes=" << metrics->ledger.bytes[i]
             << " cache_" << names[i]
             << "_reserved_bytes=" << metrics->ledger.reserved_bytes[i];
    }
    Logger::Info("memory", line.str());
  } catch (...) {
    // Observability cannot fail or change inference.
  }
}

std::size_t TextRunnerPool::Request::ReservedDecodeTokens() const noexcept {
  if (!impl_ || !impl_->rows_reserved)
    return std::numeric_limits<std::size_t>::max();
  const auto used = impl_->prompt.size() + impl_->generated.size();
  return impl_->reserved_rows > used ? impl_->reserved_rows - used : 0;
}

bool TextRunnerPool::TryGrowRows(Request& request, std::size_t max_new_tokens) {
  if (!request || request.impl_->runner != impl_->validated.runner)
    throw std::invalid_argument("row growth needs a live request of this pool");
  const auto& runner = *impl_->validated.runner;
  if (runner.RowBlocks().block_rows == 0)
    return true;
  const auto context = runner.Descriptor().max_context;
  const auto rows =
      request.impl_->prompt.size() +
      std::min(max_new_tokens, context - request.impl_->prompt.size());
  if (rows <= request.impl_->reserved_rows)
    return true;
  const auto extra = AdmissionRowBlocks(rows) -
                     AdmissionRowBlocks(request.impl_->reserved_rows);
  const auto fits = [&] { return runner.RowBlocks().free_blocks >= extra; };
  if (!fits())
    (void)impl_->component_cache->ReclaimRows(request.prompt(), false, fits);
  if (!fits())
    return false;
  // The scheduler is the only reservation writer. Reclaim/capture workers
  // can return rows but cannot take this unreserved capacity. The runner
  // may still need blocks `extra` does not count (copies of shared blocks):
  // its reservation then keeps what it held and the request waits.
  try {
    request.ReserveRows(max_new_tokens);
  } catch (const std::length_error&) {
    return false;
  }
  return true;
}

std::size_t TextRunnerPool::capacity() const noexcept {
  return impl_->component_cache->capacity();
}

TextExecutionPlan TextRunnerPool::SelectDecodePlan(
    std::size_t ready_requests) const {
  if (ready_requests == 0) {
    throw std::invalid_argument(
        "decode plan requires at least one ready request");
  }

  const auto serial =
      std::find_if(impl_->validated.plans.begin(), impl_->validated.plans.end(),
                   [](const TextExecutionPlan& plan) {
                     return plan.kind == TextExecutionPlanKind::kSerial &&
                            plan.physical_width == 1;
                   });
  if (ready_requests == 1) {
    return *serial;
  }

  const TextExecutionPlan* smallest_covering = nullptr;
  const TextExecutionPlan* widest_available = nullptr;
  for (const auto& plan : impl_->validated.plans) {
    if (plan.kind != TextExecutionPlanKind::kBatched) {
      continue;
    }
    if (widest_available == nullptr ||
        plan.physical_width > widest_available->physical_width) {
      widest_available = &plan;
    }
    if (plan.physical_width >= ready_requests &&
        (smallest_covering == nullptr ||
         plan.physical_width < smallest_covering->physical_width)) {
      smallest_covering = &plan;
    }
  }
  if (smallest_covering != nullptr) {
    return *smallest_covering;
  }
  if (widest_available != nullptr) {
    return *widest_available;
  }
  return *serial;
}

std::size_t TextRunnerPool::ScoringPackRows() const {
  return impl_->validated.runner->ScoringPackRows();
}

std::vector<std::exception_ptr> TextRunnerPool::ScoreBatch(
    std::span<Request*> requests,
    std::span<const std::span<const TextRunnerToken>> tokens,
    std::vector<std::vector<sampling::TokenLogprobs>>* scored) {
  if (requests.size() != tokens.size() || scored == nullptr)
    throw std::invalid_argument("scoring batch sizes differ");
  std::vector<std::exception_ptr> failures(requests.size());
  scored->assign(requests.size(), {});
  std::vector<TextRunnerScoring> items;
  std::vector<std::size_t> owners;
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto* request = requests[index];
    if (request == nullptr || !*request ||
        request->impl_->runner != impl_->validated.runner ||
        std::find(requests.begin(), requests.begin() + index, request) !=
            requests.begin() + index)
      throw std::logic_error("invalid request in a scoring batch");
    try {
      auto& state = request->PrepareScore(tokens[index]);
      items.push_back({.state = state,
                       .prompt = request->impl_->prompt,
                       .tokens = tokens[index],
                       .scored = &(*scored)[index],
                       .failure = &failures[index]});
      owners.push_back(index);
    } catch (...) {
      failures[index] = std::current_exception();
    }
  }
  if (!items.empty())
    impl_->validated.runner->ScoreBatch(items);
  for (const auto index : owners) {
    if (failures[index])
      continue;
    try {
      Request::CheckScores(tokens[index], (*scored)[index]);
    } catch (...) {
      failures[index] = std::current_exception();
    }
  }
  return failures;
}

std::vector<std::exception_ptr> TextRunnerPool::AdvanceBatch(
    std::span<Request*> requests, const TextExecutionPlan& plan) {
  if (plan.kind != TextExecutionPlanKind::kBatched || requests.size() < 2 ||
      requests.size() > plan.physical_width) {
    throw std::invalid_argument("invalid batched text execution plan");
  }
  if (std::find(impl_->validated.plans.begin(), impl_->validated.plans.end(),
                plan) == impl_->validated.plans.end()) {
    throw std::invalid_argument(
        "text runner does not support the requested batched plan");
  }

  std::vector<std::exception_ptr> failures(requests.size());
  std::vector<TextRunnerAdvance> advances;
  advances.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto* request = requests[index];
    if (request == nullptr || !*request ||
        request->impl_->runner != impl_->validated.runner ||
        !request->impl_->pending_selection.has_value()) {
      throw std::logic_error("invalid request in batched text advance");
    }
    const auto previous_requests = requests.first(index);
    if (std::find(previous_requests.begin(), previous_requests.end(),
                  request) != previous_requests.end()) {
      throw std::invalid_argument(
          "batched text advance contains a duplicate request");
    }
    advances.push_back({
        .state = dynamic_cast<TextRunnerState&>(request->impl_->lease->state()),
        .token = request->impl_->pending_selection->token,
        .failure = &failures[index],
    });
  }

  for (auto* request : requests) {
    request->CapturePromptSnapshot();
    request->impl_->state_reusable = false;
  }
  impl_->validated.runner->AdvanceBatch(advances);
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!failures[i]) {
      requests[i]->impl_->pending_selection.reset();
      requests[i]->impl_->state_reusable = true;
    }
  }
  return failures;
}

namespace {

/// Why a runner's batched decode step for one lane cannot be committed, or
/// null when it can.
[[nodiscard]] const char* DecodeStepDefect(const TextDecodeStep& step,
                                           std::size_t max_tokens,
                                           std::size_t lanes) noexcept {
  if (step.execution_plan.physical_width == 0 ||
      step.execution_plan.physical_width > lanes ||
      (step.execution_plan.kind == TextExecutionPlanKind::kSerial &&
       step.execution_plan.physical_width != 1))
    return "text runner returned an invalid execution width";
  if (step.selections.size() > max_tokens ||
      (step.selections.empty() && !step.stop))
    return "text runner returned an invalid batched decode step";
  if (std::ranges::any_of(step.selections,
                          [](const auto& selection) { return selection.stop; }))
    return "text runner batched decode contains an embedded stop selection";
  return nullptr;
}

}  // namespace

std::vector<TextDecodeStep> TextRunnerPool::DecodeBatch(
    std::span<Request*> requests, std::span<const std::size_t> max_tokens,
    const TextExecutionPlan& plan) {
  if (plan.kind != TextExecutionPlanKind::kBatched || requests.size() < 2 ||
      requests.size() > plan.physical_width ||
      max_tokens.size() != requests.size()) {
    throw std::invalid_argument("invalid batched text decode plan");
  }
  if (std::find(impl_->validated.plans.begin(), impl_->validated.plans.end(),
                plan) == impl_->validated.plans.end()) {
    throw std::invalid_argument(
        "text runner does not support the requested batched plan");
  }

  std::vector<TextRunnerDecode> decodes;
  decodes.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto* request = requests[index];
    if (request == nullptr || !*request ||
        request->impl_->runner != impl_->validated.runner ||
        !request->impl_->decode_ready || request->impl_->stopped ||
        request->impl_->pending_selection.has_value() ||
        max_tokens[index] == 0) {
      throw std::logic_error("invalid request in batched text decode");
    }
    const auto previous_requests = requests.first(index);
    if (std::find(previous_requests.begin(), previous_requests.end(),
                  request) != previous_requests.end()) {
      throw std::invalid_argument(
          "batched text decode contains a duplicate request");
    }
    decodes.push_back({
        .state = dynamic_cast<TextRunnerState&>(request->impl_->lease->state()),
        .max_tokens = max_tokens[index],
        .sampler = request->impl_->sampler,
    });
  }

  for (auto* request : requests) {
    request->CapturePromptSnapshot();
    request->impl_->state_reusable = false;
  }
  auto steps = impl_->validated.runner->DecodeBatch(decodes);
  if (steps.size() != requests.size()) {
    throw std::runtime_error(
        "text runner returned an invalid decode batch size");
  }
  // A malformed lane fails alone: its peers keep the tokens they decoded
  // (one session's failure never fails its batch peers). The failed lane
  // commits nothing and stays non-reusable; the scheduler invalidates it.
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto& step = steps[index];
    if (step.failure)
      continue;
    if (const char* defect =
            DecodeStepDefect(step, max_tokens[index], requests.size())) {
      step.failure = std::make_exception_ptr(std::runtime_error(defect));
      continue;
    }
    auto& request = *requests[index]->impl_;
    for (const auto& selection : step.selections) {
      request.sampler.Accept(selection.token);
      request.generated.push_back(selection.token);
    }
    request.stopped = step.stop;
    request.state_reusable = true;
  }
  return steps;
}

TextRunnerPool::Request TextRunnerPool::Acquire(
    std::vector<TextRunnerToken> prompt,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled,
    std::shared_ptr<const TextPromptContext> context, bool reuse_prompt,
    std::size_t cache_prefix_tokens, bool stop_at_eos,
    std::size_t system_prefix_tokens, bool persist) {
  sampling_config.Validate();
  if (prompt.empty()) {
    throw std::invalid_argument("text runner prompt must not be empty");
  }
  if (prompt.size() > impl_->validated.descriptor.max_context) {
    throw std::length_error("text runner prompt exceeds model context");
  }
  if (cache_prefix_tokens > prompt.size())
    throw std::invalid_argument("cache prefix exceeds prompt length");

  std::unique_lock admission(impl_->admission_mutex, std::defer_lock);
  while (!admission.try_lock_for(std::chrono::milliseconds(10))) {
    if (is_cancelled && is_cancelled())
      return {};
  }

  auto request_memory =
      impl_->validated.runner->ReserveRequestMemory(context.get());
  auto lease = impl_->component_cache->Acquire(
      prompt, is_cancelled, context, reuse_prompt, cache_prefix_tokens,
      stop_at_eos, persist);
  if (!lease)
    return {};
  Request request(std::make_unique<Request::Impl>(
      impl_->validated.runner, std::move(lease), std::move(prompt),
      sampling_config, std::move(context), cache_prefix_tokens,
      capacity() > 1));
  request.impl_->request_memory = std::move(request_memory);
  request.impl_->cancelled = is_cancelled;
  if (!impl_->disk || !persist)
    return request;
  const auto& disk = *impl_->disk;
  // The next conversation under the same system prompt restores this
  // one's checkpoint where they diverge, from a live slot or disk; shorter
  // system prompts prefill faster than they restore. A request that reuses
  // nothing still writes it when it persists to a disk, so a later
  // conversation under the same system prompt can restore it, unless its
  // own prompt checkpoint lies within the shared checkpoint slack: a
  // follow-up then restores that one, and a system-prefix capture queued
  // ahead of it would publish first and end the follow-up's publication
  // wait on the shallower boundary (functional text-cancel).
  const std::size_t own_checkpoint =
      cache_prefix_tokens != 0 ? cache_prefix_tokens : request.prompt_tokens();
  const bool share_system =
      reuse_prompt ||
      system_prefix_tokens + Request::kSharedCheckpointSlack < own_checkpoint;
  if (share_system && system_prefix_tokens >= disk.shared_prefix_min_tokens)
    (void)request.ShareCheckpoint(system_prefix_tokens);
  if (reuse_prompt) {
    const auto common = impl_->component_cache->CachedPrefixTokens(
        request.prompt(), request.impl_->context.get(), true);
    if (common >=
            request.prefill_position() + Request::kSharedBranchMinTokens &&
        (common + Request::kSharedCheckpointSlack < request.prompt_tokens() ||
         (disk.shared_prefix_max_boundaries &&
          common >= disk.shared_prefix_min_tokens &&
          common < request.prompt_tokens())))
      (void)request.ShareCheckpoint(common);
    // Two long user turns may differ just before the stable boundary.
    // Leave one fallback at the preceding disk step when no known
    // prefix reaches that region. The normal prompt end still serves
    // retries, and a later turn can learn the exact divergence.
    const auto step = disk.min_checkpoint_step_tokens;
    if (cache_prefix_tokens && step &&
        request.impl_->shared_checkpoints.size() <
            disk.shared_prefix_max_boundaries) {
      const auto tail =
          request.impl_->Aligned(own_checkpoint - own_checkpoint % step);
      const auto known =
          std::max({request.prefill_position(), system_prefix_tokens, common});
      if (tail > known &&
          tail - known >= std::max(step, Request::kSharedPrefixMinTokens) &&
          tail >= disk.shared_prefix_min_tokens &&
          own_checkpoint - tail > Request::kSharedCheckpointSlack)
        (void)request.ShareCheckpoint(tail);
    }
  }
  return request;
}

TextRunnerPool::Request TextRunnerPool::Acquire(
    std::vector<TextRunnerToken> prompt,
    const CancellationCheck& is_cancelled) {
  return Acquire(std::move(prompt), sampling::SamplingConfig{}, is_cancelled);
}

std::optional<TextPendingPublication> TextRunnerPool::PendingPublication(
    std::span<const TextRunnerToken> prompt, const TextPromptContext* context,
    std::uint64_t checkpoint_id, std::size_t stable) const {
  return impl_->component_cache->PendingPublication(prompt, context,
                                                    checkpoint_id, stable);
}

std::size_t TextRunnerPool::CachedPrefixTokens(
    std::span<const TextRunnerToken> prompt,
    const TextPromptContext* context) const {
  return impl_->component_cache->CachedPrefixTokens(prompt, context);
}

bool TextRunnerPool::AlignToLiveFrontier(std::vector<TextRunnerToken>& prompt,
                                         std::size_t& cache_prefix_tokens,
                                         std::size_t keep_tokens,
                                         bool chat_template) const {
  return impl_->component_cache->AlignToLiveFrontier(
      prompt, cache_prefix_tokens, keep_tokens,
      impl_->validated.descriptor.max_context, chat_template);
}

}  // namespace gufo::server
