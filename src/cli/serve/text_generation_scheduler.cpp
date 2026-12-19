#include "src/cli/serve/text_generation_scheduler.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "src/cli/serve/generation_metrics.hpp"
#include "src/cli/serve/loop_detector.hpp"
#include "src/cli/serve/stop_sequences.hpp"
#include "src/cli/serve/trace.hpp"
#include "src/core/logging.hpp"

namespace gufo::server {
/// Streamed output buffered for consumers, server-wide. The total is shared
/// by every streaming request, but a full total charges only the lagging
/// streams: a request whose own backlog stays within its fair share (the
/// total over the sessions) is never refused because others lag. Its piece
/// is then reserved beyond the total, up to one fair share per session over
/// it (`hard_limit`, twice the total): memory stays bounded however many
/// unread streams a client leaves open.
struct TextServerBudget {
  explicit TextServerBudget(std::size_t byte_limit)
      : limit(byte_limit), fair_share(byte_limit), hard_limit(byte_limit) {}

  /// Sets the fair share for `sessions`; before any request is submitted.
  void SetSessions(std::size_t sessions) noexcept {
    sessions = std::max<std::size_t>(1, sessions);
    fair_share = std::max<std::size_t>(1, limit / sessions);
    const auto extra = std::min(limit, fair_share * sessions);
    hard_limit =
        limit +
        std::min(extra, std::numeric_limits<std::size_t>::max() - limit);
  }

  [[nodiscard]] bool TryReserve(std::size_t bytes) noexcept {
    std::size_t current = buffered_bytes.load(std::memory_order_relaxed);
    while (current <= limit && bytes <= limit - current) {
      const std::size_t updated = current + bytes;
      if (buffered_bytes.compare_exchange_weak(current, updated,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
        RecordHighWater(updated);
        return true;
      }
    }
    return false;
  }

  /// The total is full: reserve anyway for a request whose backlog `own`
  /// stays within its fair share with this piece.
  [[nodiscard]] bool TryReserveFairShare(std::size_t own,
                                         std::size_t bytes) noexcept {
    if (own > fair_share || bytes > fair_share - own)
      return false;
    std::size_t current = buffered_bytes.load(std::memory_order_relaxed);
    while (current <= hard_limit && bytes <= hard_limit - current) {
      const std::size_t updated = current + bytes;
      if (buffered_bytes.compare_exchange_weak(current, updated,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
        RecordHighWater(updated);
        return true;
      }
    }
    return false;
  }

  void Release(std::size_t bytes) noexcept {
    if (bytes > 0) {
      buffered_bytes.fetch_sub(bytes, std::memory_order_acq_rel);
    }
  }

  void RecordHighWater(std::size_t updated) noexcept {
    std::size_t high_water = max_buffered_bytes.load(std::memory_order_relaxed);
    while (high_water < updated &&
           !max_buffered_bytes.compare_exchange_weak(
               high_water, updated, std::memory_order_relaxed,
               std::memory_order_relaxed)) {
    }
  }

  // Queue mutations take the owning scheduler's mutex before this mutex.
  std::mutex queue_mutex;
  std::size_t pending{};
  std::map<std::string, std::size_t> clients;
  void Dequeue(const std::string& id, std::size_t count = 1) {
    const std::lock_guard lock(queue_mutex);
    auto client = clients.find(id);
    pending -= count;
    if ((client->second -= count) == 0)
      clients.erase(client);
  }

  const std::size_t limit;
  /// The total over the sessions, and the most the total may reach through
  /// fair shares; set once before any request is submitted.
  std::size_t fair_share;
  std::size_t hard_limit;
  std::atomic<std::size_t> buffered_bytes{0};
  std::atomic<std::size_t> max_buffered_bytes{0};
};

std::shared_ptr<TextServerBudget> MakeTextServerBudget(std::size_t output_bytes,
                                                       std::size_t sessions) {
  auto budget = std::make_shared<TextServerBudget>(output_bytes);
  budget->SetSessions(sessions);
  return budget;
}

namespace {

constexpr std::size_t kDecodeProgressInterval = 50;
constexpr std::size_t kKvDecodeWindow = 4096;
/// Prompt tokens a scoring request leaves for its scoring passes.
constexpr std::size_t kScoringPromptTailTokens = 1024;
/// Scoring requests one work unit takes at most.
constexpr std::size_t kScoringBatchRequests = 32;
constexpr std::size_t kNoSession = std::numeric_limits<std::size_t>::max();

struct ScheduledRequest;

/// Requests holding each execution session, for `/slots`. No other mutex is
/// acquired while this table's mutex is held.
struct SessionTable {
  explicit SessionTable(std::size_t count) : requests(count) {}

  std::mutex mutex;
  std::vector<std::shared_ptr<const ScheduledRequest>> requests;
};

struct OutputPiece {
  std::string text;
  std::optional<DecodedLogprobs> logprobs;
};

struct ScheduledRequest {
  std::uint64_t id{0};
  /// The last lone step had more work than fits in one resident pass
  /// within the admission interval.
  bool after_extended_prefill{false};
  std::string client_id{"anonymous"};
  std::vector<TextRunnerToken> prompt;
  std::shared_ptr<const TextPromptContext> prompt_context;
  bool cache_prompt{true};
  bool cache_persist{true};
  std::size_t cache_prefix_tokens{0};
  std::size_t system_prefix_tokens{0};
  bool stop_at_eos{true};
  std::vector<TextRunnerToken> score_tokens;
  std::size_t token_limit{1};
  sampling::SamplingConfig sampling;
  TextGenerationScheduler::CancellationCheck external_cancellation;
  bool publish_token_pieces{false};
  bool publish_prompt_progress{false};
  TextGenerationScheduler::Clock::time_point request_start;
  TextGenerationScheduler::Clock::time_point stream_start_deadline;
  std::optional<TextGenerationScheduler::Clock::time_point> deadline;
  std::size_t max_output_bytes{0};
  std::size_t max_buffered_output_bytes{0};
  std::shared_ptr<TextServerBudget> output_budget;
  std::shared_ptr<SessionTable> sessions;

  std::atomic<bool> cancellation_requested{false};
  std::atomic<TextRequestPhase> phase{TextRequestPhase::kQueued};

  TextRunnerPool::Request runner_request;
  /// R2 A2: the OFF detection that sent the request back to admission under
  /// the ON context (`prompt_context`), or that the re-prefill cap refused
  /// (`skipped`); set before the request leaves its lease.
  std::optional<AbliterationReport> readmitted_abliteration;
  /// Waiting for its ON admission; cleared once admitted.
  bool readmitting{false};
  /// prefill_tokens before the ON admission: prompt progress restarts there.
  std::size_t progress_base{0};
  TextGenerationScheduler::Result result;
  std::optional<TextGenerationScheduler::Clock::time_point> previous_token;
  std::chrono::duration<double, std::milli> inter_token_total{0};
  std::size_t inter_token_samples{0};
  std::size_t last_decode_progress_tokens{0};
  double last_decode_progress_ms{0.0};
  std::optional<TextGenerationScheduler::Clock::time_point> prefill_start;
  bool decode_due{false};
  std::optional<TextRunnerToken> preview_token;
  bool advance_pending{false};
  bool preview_stops{false};
  std::size_t generated_output_bytes{0};
  StopSequenceFilter stop_filter;
  LogprobDecoder logprob_decoder;
  OutputPhase initial_phase{OutputPhase::kContent};
  /// Loop detection over published tokens; created with the first one.
  /// Only the scheduler thread touches it.
  std::optional<GenerationLoopMonitor> loop_monitor;
  /// A reasoning loop the guard acts on once its step is published.
  std::optional<LoopDetection> loop_pending;
  /// The guard ends the reply at the token that completed an answer loop.
  bool loop_stop{false};

  std::mutex output_mutex;
  std::condition_variable output_condition;
  std::deque<OutputPiece> output_pieces;
  std::optional<TextGenerationBackend::PromptProgress> pending_progress;
  // Set at admission for streams; the consumer reports its start at most once.
  bool admitted{false};
  std::size_t buffered_output_bytes{0};
  // A stalled consumer trips backpressure on every token, so the debug line is
  // written once per request. Only the scheduler thread touches this.
  bool backpressure_logged{false};
  // Only the scheduler worker changes this, from admission through cleanup.
  bool counted_processing{false};
  // Admission waits at most once for a resident request to publish the
  // prompt prefix both share. Only the scheduler thread touches these.
  std::shared_ptr<ScheduledRequest> prefix_leader;
  std::size_t prefix_position{0};
  bool prefix_considered{false};
  std::optional<TextGenerationScheduler::Clock::time_point> prefix_wait_start;
  // Admission also waits, once and bounded, for a disk job writing a much
  // deeper prefix of the prompt (a conversation larger than the RAM budget).
  std::optional<TextGenerationScheduler::Clock::time_point>
      publication_wait_start;
  bool publication_waiting{false};
  // Released from that wait by state only one request can continue in place
  // (TextPendingPublication::shared_tokens); see UpdateWaiting.
  bool released_in_place{false};
  // Request-specific memory (image input): the claim, computed once, and a
  // bounded wait while memory others hold may be released.
  std::optional<RequestMemoryClaim> memory_claim;
  std::optional<TextGenerationScheduler::Clock::time_point> memory_wait_start;
  TextGenerationScheduler::Clock::time_point memory_checked{};
  TextPendingPublication publication;
  detail::PublicationWaitEstimate::Milliseconds publication_wait_limit{};
  // The held `/slots` session while counted_processing is set. Only the
  // scheduler worker changes it.
  std::size_t session{kNoSession};
  // Copies of result counters for `/slots`, which reads them from another
  // thread while the scheduler worker updates `result`.
  std::atomic<std::size_t> live_cached_prompt_tokens{0};
  std::atomic<std::size_t> live_prefill_tokens{0};
  std::atomic<std::size_t> live_generated_tokens{0};
  std::exception_ptr failure;
  bool terminal{false};

  ~ScheduledRequest() {
    // A completed stream may be discarded without ever consuming its output.
    // Return any remaining charge when the last request owner releases it.
    if (output_budget != nullptr)
      output_budget->Release(buffered_output_bytes);
  }
};

struct PendingClient {
  std::string client_id;
  std::deque<std::shared_ptr<ScheduledRequest>> requests;
};

void LogPublicationWait(const std::shared_ptr<ScheduledRequest>& request,
                        std::string_view stage, std::string_view release = {}) {
  if (!Logger::Enabled(LogLevel::kInfo))
    return;
  std::ostringstream line;
  line << "event=publication_wait request=" << request->id << " stage=" << stage
       << " checkpoint_id=" << request->publication.checkpoint_id
       << " pending_tokens=" << request->publication.pending_tokens
       << " available_tokens=" << request->publication.available_tokens
       << " limit_ms=" << request->publication_wait_limit.count();
  if (request->publication_wait_start)
    line << " wait_ms="
         << std::chrono::duration<double, std::milli>(
                TextGenerationScheduler::Clock::now() -
                *request->publication_wait_start)
                .count();
  if (!release.empty())
    line << " release=" << release;
  line << " shared_tokens=" << request->publication.shared_tokens;
  Logger::Info("cache", line.str());
}

// An image whose memory may be released waits at most this long, and
// queries host/device free memory at most once per kMemoryRecheck meanwhile.
constexpr std::chrono::seconds kMemoryWaitLimit{30};
constexpr std::chrono::seconds kMemoryRecheck{1};

void LogMemoryWait(const ScheduledRequest& request, std::string_view stage,
                   const MemoryCheck& check) noexcept {
  try {
    std::ostringstream line;
    line << "event=image_memory_wait request=" << request.id
         << " stage=" << stage;
    if (request.memory_wait_start)
      line << " wait_ms="
           << std::chrono::duration<double, std::milli>(
                  TextGenerationScheduler::Clock::now() -
                  *request.memory_wait_start)
                  .count();
    line << ' ' << DescribeMemoryCheck(check);
    if (check.fit == MemoryFit::kFits || stage == "start")
      Logger::Info("memory", line.str());
    else
      Logger::Warn("memory", line.str());
  } catch (...) {
    // Observability cannot prevent admission or failure completion.
  }
}

void EndPublicationWait(const std::shared_ptr<ScheduledRequest>& request,
                        std::string_view reason) noexcept {
  if (!std::exchange(request->publication_waiting, false))
    return;
  request->publication.priority.reset();
  try {
    LogPublicationWait(request, "release", reason);
  } catch (...) {
    // Observability cannot prevent cancellation or failure completion.
  }
}

bool IsTerminal(const std::shared_ptr<ScheduledRequest>& request) noexcept {
  return request->phase.load(std::memory_order_acquire) ==
         TextRequestPhase::kTerminal;
}

void ReleaseBufferedOutputLocked(
    const std::shared_ptr<ScheduledRequest>& request) noexcept {
  request->output_pieces.clear();
  request->output_budget->Release(request->buffered_output_bytes);
  request->buffered_output_bytes = 0;
}

void PublishTerminal(GenerationCounters& counters,
                     const std::shared_ptr<ScheduledRequest>& request,
                     std::exception_ptr failure = {},
                     bool discard_pending_output = false) noexcept {
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    if (discard_pending_output) {
      ReleaseBufferedOutputLocked(request);
    }
    request->failure = std::move(failure);
    request->terminal = true;
    if (std::exchange(request->counted_processing, false)) {
      if (request->session != kNoSession) {
        const std::lock_guard<std::mutex> sessions_lock(
            request->sessions->mutex);
        request->sessions->requests[std::exchange(request->session, kNoSession)]
            .reset();
      }
      counters.requests_processing.fetch_sub(1, std::memory_order_relaxed);
    }
    request->phase.store(TextRequestPhase::kTerminal,
                         std::memory_order_release);
  }
  request->output_condition.notify_all();
}

/// Queue cost of one streamed piece. A token whose decoded text is empty still
/// occupies a queue slot, so it is charged one byte: a zero cost would let an
/// unbounded number of them accumulate behind a slow consumer.
[[nodiscard]] std::size_t QueuedPieceCost(const OutputPiece& piece) noexcept {
  return std::max<std::size_t>(piece.text.size(), 1) +
         (piece.logprobs ? piece.logprobs->StorageBytes() : 0);
}

// Debug-only backpressure line, extracted from the publish path: the fast
// path needs the `reason.empty()` branch, not fifteen lines of formatting.
// The once-per-request flag lives on the request; the budgets read here are
// only ever loaded, never taken, so this runs unlocked after PublishPiece
// releases output_mutex.
void LogBackpressure(const std::shared_ptr<ScheduledRequest>& request,
                     std::string_view reason, std::size_t buffered_bytes,
                     std::size_t piece_bytes) {
  if (!Logger::Enabled(LogLevel::kDebug) || request->backpressure_logged) {
    return;
  }
  request->backpressure_logged = true;
  Logger::Debug("scheduler",
                "event=backpressure request=" + std::to_string(request->id) +
                    " reason=" + std::string(reason) +
                    " buffered_bytes=" + std::to_string(buffered_bytes) +
                    " piece_bytes=" + std::to_string(piece_bytes) +
                    " request_limit_bytes=" +
                    std::to_string(request->max_buffered_output_bytes) +
                    " total_bytes=" +
                    std::to_string(request->output_budget->buffered_bytes.load(
                        std::memory_order_relaxed)) +
                    " total_limit_bytes=" +
                    std::to_string(request->output_budget->limit));
}

[[nodiscard]] bool PublishPiece(
    const std::shared_ptr<ScheduledRequest>& request, std::string text,
    const DecodedLogprobs* logprobs = nullptr) {
  if (!request->publish_token_pieces) {
    return true;
  }
  OutputPiece piece{std::move(text),
                    logprobs ? std::optional(*logprobs) : std::nullopt};
  const std::size_t piece_bytes = QueuedPieceCost(piece);
  std::string_view reason;
  std::size_t buffered = 0;
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    if (request->buffered_output_bytes > request->max_buffered_output_bytes ||
        piece_bytes > request->max_buffered_output_bytes -
                          request->buffered_output_bytes) {
      reason = "request_buffer";
      buffered = request->buffered_output_bytes;
    } else if (!request->output_budget->TryReserve(piece_bytes) &&
               !request->output_budget->TryReserveFairShare(
                   request->buffered_output_bytes, piece_bytes)) {
      reason = "total_buffer";
      buffered = request->buffered_output_bytes;
    } else {
      try {
        request->buffered_output_bytes += piece_bytes;
        request->result.max_buffered_output_bytes =
            std::max(request->result.max_buffered_output_bytes,
                     request->buffered_output_bytes);
        request->output_pieces.push_back(std::move(piece));
      } catch (...) {
        request->output_budget->Release(piece_bytes);
        request->buffered_output_bytes -= piece_bytes;
        throw;
      }
    }
  }
  if (reason.empty()) {
    request->output_condition.notify_one();
    return true;
  }
  // Reported after releasing output_mutex: the line names which budget refused
  // the piece, which is the question an operator asks when a stream stalls.
  LogBackpressure(request, reason, buffered, piece_bytes);
  return false;
}

/// Lets a streaming consumer commit its response before prompt processing.
void PublishAdmission(const std::shared_ptr<ScheduledRequest>& request) {
  if (!request->publish_token_pieces) {
    return;
  }
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    request->admitted = true;
  }
  request->output_condition.notify_one();
}

/// Replaces unread progress, so a slow consumer holds at most one update.
void PublishPromptProgress(const std::shared_ptr<ScheduledRequest>& request) {
  if (!request->publish_prompt_progress) {
    return;
  }
  const auto now = TextGenerationScheduler::Clock::now();
  if (!request->prefill_start.has_value()) {
    request->prefill_start = now;
  }
  const std::size_t total = request->result.prompt_tokens;
  const std::size_t cache =
      std::min(request->result.cached_prompt_tokens, total);
  const TextGenerationBackend::PromptProgress progress{
      .total = total,
      .cache = cache,
      // A readmitted request (R2 A2) restarts at its ON admission.
      .processed = std::min(
          cache + request->result.prefill_tokens - request->progress_base,
          total),
      .time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                     now - *request->prefill_start)
                     .count(),
  };
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    request->pending_progress = progress;
  }
  request->output_condition.notify_one();
}

bool CancellationRequested(const std::shared_ptr<ScheduledRequest>& request) {
  if (request->cancellation_requested.load(std::memory_order_acquire)) {
    return true;
  }
  return request->external_cancellation && request->external_cancellation();
}

bool DeadlineExceeded(const std::shared_ptr<ScheduledRequest>& request) {
  return request->deadline.has_value() &&
         TextGenerationScheduler::Clock::now() >= *request->deadline;
}

/// The `--trace` generation record as known at submission: the effective
/// limits and sampling, and the prompt as the model reads it. Captured on the
/// submitting thread before the scheduler takes the prompt over.
struct GenerationTrace {
  json::Value record;
  std::string prompt;
};

// The shortest decimal that round-trips the float, so a configured 0.7 reads
// 0.7 rather than its widened 0.699999988.
double TraceFloat(float value) {
  std::array<char, 32> buffer{};
  const auto [end, error] =
      std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  if (error != std::errc{}) {
    return value;
  }
  return std::strtod(std::string(buffer.data(), end).c_str(), nullptr);
}

GenerationTrace StartGenerationTrace(const ScheduledRequest& request,
                                     const TextModelRunner& runner) {
  GenerationTrace trace{
      .record = Trace::Record("generation", Trace::CurrentRequest()),
      // Special tokens decode to their spelling, so this is the rendered
      // template for every model without a per-model hook.
      .prompt = Trace::Text(runner.Decode(request.prompt)),
  };
  trace.record["generation"] = request.id;
  trace.record["max_tokens"] = request.token_limit;
  json::Value sampling = json::Value::object();
  sampling["temperature"] = TraceFloat(request.sampling.temperature);
  sampling["top_k"] = request.sampling.top_k;
  sampling["top_p"] = TraceFloat(request.sampling.top_p);
  sampling["min_p"] = TraceFloat(request.sampling.min_p);
  sampling["seed"] = request.sampling.seed;
  sampling["repeat_penalty"] = TraceFloat(request.sampling.repeat_penalty);
  sampling["repeat_last_n"] = request.sampling.repeat_last_n;
  sampling["frequency_penalty"] =
      TraceFloat(request.sampling.frequency_penalty);
  sampling["presence_penalty"] = TraceFloat(request.sampling.presence_penalty);
  // The applied rule: greedy requests never relax.
  sampling["typical_acceptance"] = request.sampling.typical_acceptance &&
                                   request.sampling.uses_random_sampling();
  sampling["loop_guard"] = request.sampling.loop_guard;
  // The applied scale: 1 when no Han set makes it active.
  sampling["han_scale"] = TraceFloat(
      request.sampling.han_bias() != 0 ? request.sampling.han_scale : 1.0F);
  // The applied scope: answer only when the request tracks a reasoning
  // phase for it; otherwise every token is answer.
  sampling["han_scale_scope"] = std::string(gufo::sampling::HanScaleScopeName(
      request.sampling.han_bias() != 0 &&
              request.sampling.reasoning_budget != nullptr
          ? request.sampling.han_scale_scope
          : gufo::sampling::HanScaleScope::kAll));
  // The selected logit-bias combination (profile=bias, then the OpenAI
  // map); absent without one.
  if (request.sampling.logit_bias_active())
    sampling["logit_bias"] = request.sampling.logit_bias->key;
  sampling["constrained"] = request.sampling.constraint != nullptr;
  trace.record["sampling"] = std::move(sampling);
  return trace;
}

const char* FinishName(const TextGenerationScheduler::Result& result) {
  if (result.cancelled) {
    return "cancelled";
  }
  switch (result.finish_reason) {
    case TextGenerationBackend::FinishReason::kStop:
      return "stop";
    case TextGenerationBackend::FinishReason::kStopSequence:
      return "stop_sequence";
    case TextGenerationBackend::FinishReason::kLength:
      return "length";
    case TextGenerationBackend::FinishReason::kCancelled:
      return "cancelled";
    case TextGenerationBackend::FinishReason::kLoopDetected:
      return "loop_detected";
  }
  return "stop";
}

void WriteGenerationTrace(GenerationTrace trace,
                          const TextGenerationScheduler::Result& result,
                          const std::exception_ptr& failure) {
  auto& record = trace.record;
  if (result.component_cache)
    record["component_cache"] = ComponentCacheJson(*result.component_cache);
  record["prompt_tokens"] = result.prompt_tokens;
  record["cache"] = result.cache_disk_hit ? "disk"
                    : result.cache_hit    ? "memory"
                                          : "miss";
  record["cached_tokens"] = result.cached_prompt_tokens;
  if (!result.cache_hit && !result.cache_miss_reason.empty()) {
    record["cache_miss_reason"] = result.cache_miss_reason;
    record["common_prefix_tokens"] = result.cache_common_prefix_tokens;
    record["nearest_checkpoint_tokens"] = result.cache_checkpoint_tokens;
  }
  record["generated_tokens"] = result.tokens.size();
  record["finish"] = FinishName(result);
  if (result.loop_detected) {
    record["loop_detected"] = true;
    record["loop_closed_reasoning"] = result.loop_closed_reasoning;
  }
  if (!result.stop_sequence.empty()) {
    record["stop_sequence"] = Trace::Text(result.stop_sequence);
  }
  if (failure != nullptr) {
    try {
      std::rethrow_exception(failure);
    } catch (const std::exception& error) {
      record["error"] = Trace::Text(error.what());
    } catch (...) {
      record["error"] = "unknown";
    }
  }
  record["prompt"] = std::move(trace.prompt);
  record["output"] = Trace::Text(result.text);
  Trace::Write(record);
}

std::size_t ResidentKiB() {
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);) {
    if (line.starts_with("VmRSS:")) {
      std::istringstream value(line.substr(6));
      std::size_t kib = 0;
      if (value >> kib)
        return kib;
    }
  }
  return 0;
}

// The first constrained request would otherwise build the vocabulary inside
// its queue time (about 30 ms for a 248,320-token vocabulary).
void PrepareStructuredOutput(const TextModelRunner& runner) {
  const auto resident = ResidentKiB();
  const auto started = std::chrono::steady_clock::now();
  const auto tokens = runner.PrepareConstraintVocabulary();
  if (tokens == 0)
    return;
  const std::chrono::duration<double, std::milli> elapsed =
      std::chrono::steady_clock::now() - started;
  std::ostringstream line;
  line << "event=structured_output_prepared vocabulary_tokens=" << tokens
       << " prepare_ms=" << std::fixed << std::setprecision(1)
       << elapsed.count() << " rss_delta_kib="
       << static_cast<long long>(ResidentKiB()) -
              static_cast<long long>(resident)
       << ' ' << Logger::MemoryStatus();
  Logger::Info("loader", line.str());
}

}  // namespace

struct TextGenerationScheduler::Request::Impl {
  explicit Impl(std::shared_ptr<ScheduledRequest> scheduled_request)
      : request(std::move(scheduled_request)) {}

  std::shared_ptr<ScheduledRequest> request;
  bool waited{false};
  /// Present only while `--trace` is armed; touched only by the consumer.
  std::optional<GenerationTrace> trace;
};

struct TextGenerationScheduler::Impl {
  Impl(std::shared_ptr<TextRunnerPool> model_runner_pool,
       TextPrefillPolicy model_prefill_policy,
       TextSchedulerPolicy model_scheduler_policy,
       std::shared_ptr<GenerationCounters> generation_counters)
      : counters(generation_counters ? std::move(generation_counters)
                                     : std::make_shared<GenerationCounters>()),
        runner_pool(std::move(model_runner_pool)),
        prefill_policy(model_prefill_policy),
        scheduler_policy(model_scheduler_policy),
        output_budget(model_scheduler_policy.server_budget) {
    if (runner_pool == nullptr) {
      throw std::invalid_argument(
          "text generation scheduler runner pool must not be null");
    }
    sessions = std::make_shared<SessionTable>(runner_pool->capacity());
    if (!output_budget)
      output_budget =
          MakeTextServerBudget(scheduler_policy.max_buffered_output_bytes_total,
                               runner_pool->capacity());
    if (prefill_policy.decode_active_tokens == 0) {
      throw std::invalid_argument(
          "active-decode prefill budget must be at least one token");
    }
    if (scheduler_policy.max_pending_requests == 0 ||
        scheduler_policy.max_pending_requests_per_client == 0 ||
        scheduler_policy.max_pending_requests_per_client >
            scheduler_policy.max_pending_requests ||
        scheduler_policy.max_output_bytes_per_request == 0 ||
        scheduler_policy.max_buffered_output_bytes_per_request == 0 ||
        scheduler_policy.max_buffered_output_bytes_total == 0 ||
        scheduler_policy.request_timeout.count() < 0 ||
        scheduler_policy.stall_timeout.count() < 0) {
      throw std::invalid_argument("invalid text scheduler limits");
    }
    capabilities = runner_pool->runner().Descriptor().capabilities;
    device_lost_requests.reserve(runner_pool->capacity());
    PrepareStructuredOutput(runner_pool->runner());
    worker = std::jthread(
        [this](const std::stop_token& stop_token) { Run(stop_token); });
    if (scheduler_policy.stall_timeout.count() > 0) {
      stall_monitor = std::jthread([this](const std::stop_token& stop_token) {
        MonitorStalls(stop_token);
      });
    }
  }

  ~Impl() {
    stall_monitor.request_stop();
    if (stall_monitor.joinable()) {
      stall_monitor.join();
    }
    {
      const std::lock_guard<std::mutex> lock(queue_mutex);
      stopping = true;
    }
    worker.request_stop();
    queue_condition.notify_all();
    if (worker.joinable()) {
      worker.join();
    }
  }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;

  static double TokensPerSecond(std::size_t tokens, double elapsed_ms) {
    return elapsed_ms > 0.0 ? static_cast<double>(tokens) * 1000.0 / elapsed_ms
                            : 0.0;
  }

  void LogPrefillProgress(const std::shared_ptr<ScheduledRequest>& request,
                          std::size_t chunk_tokens,
                          double chunk_ms) const noexcept {
    if (!scheduler_policy.log_progress || !Logger::Enabled(LogLevel::kInfo)) {
      return;
    }
    try {
      const std::size_t cached = std::min(request->result.cached_prompt_tokens,
                                          request->result.prompt_tokens);
      const std::size_t total = request->result.prompt_tokens - cached;
      const std::size_t processed =
          std::min(request->result.prefill_tokens, total);
      const double percentage =
          total > 0 ? static_cast<double>(processed) * 100.0 / total : 100.0;
      std::ostringstream message;
      message << "request=" << request->id
              << " phase=prefill tokens=" << processed << '/' << total
              << " percentage=" << std::fixed << std::setprecision(1)
              << percentage
              << " chunk_tps=" << TokensPerSecond(chunk_tokens, chunk_ms)
              << " avg_tps="
              << TokensPerSecond(request->result.prefill_tokens,
                                 request->result.prefill_ms);
      Logger::Info("progress", message.str());
    } catch (...) {
    }
  }

  void LogDecodeProgress(const std::shared_ptr<ScheduledRequest>& request,
                         bool final = false) const noexcept {
    request->runner_request.LogMemory("decode");
    if (!scheduler_policy.log_progress || !Logger::Enabled(LogLevel::kInfo)) {
      return;
    }
    const std::size_t generated = request->result.tokens.size();
    if (generated == 0 || generated == request->last_decode_progress_tokens ||
        (!final &&
         generated / kDecodeProgressInterval ==
             request->last_decode_progress_tokens / kDecodeProgressInterval)) {
      return;
    }
    try {
      const std::size_t chunk_tokens =
          generated - request->last_decode_progress_tokens;
      const double chunk_ms =
          request->result.decode_ms - request->last_decode_progress_ms;
      const double percentage =
          request->token_limit > 0
              ? static_cast<double>(generated) * 100.0 / request->token_limit
              : 100.0;
      std::ostringstream message;
      message << "request=" << request->id
              << " phase=decode tokens=" << generated << '/'
              << request->token_limit << " percentage=" << std::fixed
              << std::setprecision(1) << percentage
              << " chunk_tps=" << TokensPerSecond(chunk_tokens, chunk_ms)
              << " avg_tps="
              << TokensPerSecond(generated, request->result.decode_ms);
      if (request->result.draft_tokens > 0) {
        message << " draft_accepted=" << request->result.draft_accepted_tokens
                << " draft_proposed=" << request->result.draft_tokens
                << " acceptance_percentage="
                << static_cast<double>(request->result.draft_accepted_tokens) *
                       100.0 / request->result.draft_tokens;
      }
      Logger::Info("progress", message.str());
      request->last_decode_progress_tokens = generated;
      request->last_decode_progress_ms = request->result.decode_ms;
    } catch (...) {
    }
  }

  /// Keeps the backend deferred gauge in step. Requires queue_mutex.
  void SetQueuedCountLocked(std::size_t count) {
    counters->requests_deferred.fetch_add(
        static_cast<std::int64_t>(count) -
            static_cast<std::int64_t>(queued_count),
        std::memory_order_relaxed);
    queued_count = count;
  }

  [[nodiscard]] std::shared_ptr<ScheduledRequest> PopQueued() {
    const std::lock_guard<std::mutex> lock(queue_mutex);
    if (queued_clients.empty()) {
      return {};
    }
    auto client = std::move(queued_clients.front());
    queued_clients.pop_front();
    auto request = std::move(client.requests.front());
    client.requests.pop_front();
    // Admission reserves a session before potentially slow cache preparation.
    // Publish the transfer before removing it from the deferred count. Admit
    // holds fewer than capacity requests here, so a session is always free.
    {
      const std::lock_guard<std::mutex> sessions_lock(sessions->mutex);
      const auto free = std::find(sessions->requests.begin(),
                                  sessions->requests.end(), nullptr);
      if (free != sessions->requests.end()) {
        request->session =
            static_cast<std::size_t>(free - sessions->requests.begin());
        *free = request;
      }
    }
    request->counted_processing = true;
    counters->requests_processing.fetch_add(1, std::memory_order_relaxed);
    output_budget->Dequeue(request->client_id);
    SetQueuedCountLocked(queued_count - 1);
    if (!client.requests.empty()) {
      queued_clients.push_back(std::move(client));
    }
    return request;
  }

  [[nodiscard]] bool RemoveQueued(
      const std::shared_ptr<ScheduledRequest>& request) {
    const std::lock_guard<std::mutex> lock(queue_mutex);
    for (auto client = queued_clients.begin(); client != queued_clients.end();
         ++client) {
      const auto queued =
          std::find(client->requests.begin(), client->requests.end(), request);
      if (queued == client->requests.end()) {
        continue;
      }
      output_budget->Dequeue(request->client_id);
      client->requests.erase(queued);
      SetQueuedCountLocked(queued_count - 1);
      if (client->requests.empty()) {
        queued_clients.erase(client);
      }
      return true;
    }
    return false;
  }

  [[nodiscard]] std::vector<TextGenerationBackend::SessionState>
  SessionSnapshot() const {
    std::vector<TextGenerationBackend::SessionState> states(
        runner_pool->capacity());
    const std::lock_guard<std::mutex> lock(sessions->mutex);
    for (std::size_t index = 0; index < states.size(); ++index) {
      auto& state = states[index];
      state.speculative = capabilities.multi_token_decode;
      const auto& request = sessions->requests[index];
      if (request == nullptr) {
        continue;
      }
      // Identity, prompt size and limit are fixed before admission.
      const std::size_t generated =
          request->live_generated_tokens.load(std::memory_order_relaxed);
      state.processing = true;
      state.request_id = request->id;
      state.prompt_tokens = request->result.prompt_tokens;
      state.cached_prompt_tokens =
          request->live_cached_prompt_tokens.load(std::memory_order_relaxed);
      state.processed_prompt_tokens =
          request->live_prefill_tokens.load(std::memory_order_relaxed);
      state.generated_tokens = generated;
      state.remaining_tokens =
          request->token_limit - std::min(generated, request->token_limit);
    }
    return states;
  }

  [[nodiscard]] std::vector<std::shared_ptr<ScheduledRequest>> QueuedSnapshot()
      const {
    const std::lock_guard<std::mutex> lock(queue_mutex);
    std::vector<std::shared_ptr<ScheduledRequest>> snapshot;
    snapshot.reserve(queued_count);
    for (const auto& client : queued_clients) {
      snapshot.insert(snapshot.end(), client.requests.begin(),
                      client.requests.end());
    }
    return snapshot;
  }

  void FinalizeResult(const std::shared_ptr<ScheduledRequest>& request,
                      TextGenerationBackend::FinishReason finish_reason) {
    request->result.completion_tokens = request->result.tokens.size();
    request->result.finish_reason = finish_reason;
    FlushPendingLoop(request);
    request->loop_monitor.reset();  // its tables are no longer needed
    if (request->inter_token_samples > 0) {
      request->result.mean_inter_token_ms =
          request->inter_token_total.count() /
          static_cast<double>(request->inter_token_samples);
    }
    if (!capabilities.incremental_text_is_exact) {
      request->result.text =
          runner_pool->runner().Decode(request->result.tokens);
    }
  }

  void CompleteCancelled(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    EndPublicationWait(request, "cancelled");
    if (device_lost.load(std::memory_order_acquire)) {
      CompleteFailure(request, device_lost_failure);
      return;
    }
    try {
      if (request->runner_request) {
        const auto retained = request->runner_request.Cancel();
        request->result.component_cache = retained.component_cache;
        request->result.cache_snapshot_bytes = retained.snapshot_bytes;
        request->result.cache_snapshot_ms = retained.snapshot_ms;
        request->result.cache_disk_queued_bytes = retained.disk_queued_bytes;
        request->result.cache_disk_enqueue_ms = retained.disk_enqueue_ms;
      }
      request->result.cancelled = true;
      FinalizeResult(request, TextGenerationBackend::FinishReason::kCancelled);
      LogDecodeProgress(request, true);
      RecordRequestMetrics(*counters, request->result);
      PublishTerminal(*counters, request, {}, true);
    } catch (...) {
      PublishTerminal(*counters, request, std::current_exception(), true);
    }
  }

  void CompleteFailure(const std::shared_ptr<ScheduledRequest>& request,
                       std::exception_ptr failure,
                       bool classified = false) noexcept {
    EndPublicationWait(request, "failed");
    if (IsTerminal(request))
      return;
    FlushPendingLoop(request);
    request->loop_monitor.reset();
    if (!classified)
      failure = ClassifyFailure(request, std::move(failure));
    if (request->runner_request) {
      if (device_lost.load(std::memory_order_acquire)) {
        // Retain the lease, snapshots and their workers until process exit.
        // Resetting state, freeing snapshots or joining transfers on the dead
        // context can block or crash before the supervisor can restart us.
        device_lost_requests.push_back(request);
      } else {
        request->runner_request.Invalidate();
      }
    }
    request->result.completion_tokens = request->result.tokens.size();
    LogDecodeProgress(request, true);
    PublishTerminal(*counters, request, std::move(failure), true);
  }

  void MarkDeviceLost(std::string_view reason) noexcept {
    if (device_lost.exchange(true, std::memory_order_acq_rel))
      return;
    counters->device_lost_total.fetch_add(1, std::memory_order_relaxed);
    try {
      Logger::Error("scheduler", "event=device_lost remedy=restart reason=" +
                                     std::string(reason));
    } catch (...) {
      // Loss remains observable even if logging fails.
    }
  }

  // A device call that never returns blocks its thread, so nothing on that
  // thread can report it. This thread only reads atomics; it never touches
  // the device or the scheduler's queues.
  void MonitorStalls(const std::stop_token& stop_token) noexcept {
    const auto timeout = scheduler_policy.stall_timeout;
    const auto interval = std::clamp<std::chrono::milliseconds>(
        timeout / 4, std::chrono::milliseconds(1), std::chrono::minutes(1));
    std::mutex mutex;
    std::condition_variable_any condition;
    std::unique_lock<std::mutex> lock(mutex);
    std::uint64_t seen = progress.load(std::memory_order_relaxed);
    // Stalled time is counted in wake-ups, not read from the clock, so a
    // process paused as a whole (SIGSTOP, a cgroup freeze) is credited one
    // interval for the pause however long it lasted.
    std::chrono::milliseconds stalled{0};
    while (!stop_token.stop_requested()) {
      condition.wait_for(lock, stop_token, interval, [] { return false; });
      if (stop_token.stop_requested() ||
          device_lost.load(std::memory_order_acquire))
        return;
      const std::uint64_t now = progress.load(std::memory_order_relaxed);
      if (now != seen || !loop_working.load(std::memory_order_relaxed)) {
        seen = now;
        stalled = std::chrono::milliseconds(0);
        continue;
      }
      stalled += interval;
      if (stalled < timeout)
        continue;
      try {
        MarkDeviceLost("scheduler made no progress for " +
                       std::to_string(timeout.count()) + " ms");
      } catch (...) {
        MarkDeviceLost("scheduler made no progress");
      }
      return;
    }
  }

  // A GPU reset leaves this process's device context permanently unusable,
  // and every later work unit then fails with a raw driver message. Probe the
  // device only after a model failure, on this thread between work units, so
  // the probe never overlaps this scheduler's own GPU work.
  [[nodiscard]] std::exception_ptr ClassifyFailure(
      std::exception_ptr failure) noexcept {
    if (failure == nullptr)
      return failure;
    if (device_lost.load(std::memory_order_acquire))
      return device_lost_failure;
    try {
      std::string reason = "unknown failure";
      try {
        std::rethrow_exception(failure);
      } catch (const TextGenerationError&) {
        return failure;
      } catch (const std::exception& error) {
        reason = error.what();
      } catch (...) {
        // A non-standard exception keeps the generic reason.
      }
      if (!device_lost.load(std::memory_order_acquire)) {
        if (runner_pool->runner().DeviceUsable())
          return failure;
        MarkDeviceLost(reason);
      }
      return device_lost_failure;
    } catch (...) {
      return failure;
    }
  }

  // The failure of a request its client cancelled or whose deadline passed
  // (a runner reports a cancellation as one) is not taken as a sign of a
  // lost device: no probe for it. A real loss shows at the next failure.
  [[nodiscard]] std::exception_ptr ClassifyFailure(
      const std::shared_ptr<ScheduledRequest>& request,
      std::exception_ptr failure) noexcept {
    bool stopping = false;
    try {
      stopping = DeadlineExceeded(request) || CancellationRequested(request);
    } catch (...) {
      // An unreadable cancellation check classifies the failure as usual.
    }
    if (stopping && !device_lost.load(std::memory_order_acquire))
      return failure;
    return ClassifyFailure(std::move(failure));
  }

  void CompleteDeadline(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    EndPublicationWait(request, "deadline");
    CompleteFailure(request, std::make_exception_ptr(TextGenerationError(
                                 TextGenerationErrorCode::kDeadlineExceeded,
                                 "text generation request deadline exceeded")));
  }

  [[nodiscard]] bool CompleteIfStopped(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    if (IsTerminal(request))
      return true;
    if (device_lost.load(std::memory_order_acquire)) {
      CompleteFailure(request, device_lost_failure);
      return true;
    }
    try {
      if (DeadlineExceeded(request)) {
        CompleteDeadline(request);
        return true;
      }
      if (CancellationRequested(request)) {
        CompleteCancelled(request);
        return true;
      }
      return false;
    } catch (...) {
      CompleteFailure(request, std::current_exception());
      return true;
    }
  }

  /// Generation ended before a token showed what the runner's held-back text
  /// is (TextModelRunner::HeldText): it is the reply's last text, after the
  /// last token's piece (upstream #1451). False once the request failed.
  [[nodiscard]] bool PublishHeldText(
      const std::shared_ptr<ScheduledRequest>& request,
      TextGenerationBackend::FinishReason& finish_reason) {
    auto held = request->runner_request.HeldText();
    if (held.empty())
      return true;
    if (held.size() >
        request->max_output_bytes - request->generated_output_bytes) {
      CompleteFailure(request,
                      std::make_exception_ptr(TextGenerationError(
                          TextGenerationErrorCode::kOutputLimit,
                          "text generation output byte limit exceeded")));
      return false;
    }
    request->generated_output_bytes += held.size();
    auto piece = request->stop_filter.enabled()
                     ? request->stop_filter.Push(held)
                     : std::move(held);
    if (capabilities.incremental_text_is_exact)
      request->result.text += piece;
    if (!piece.empty() && !PublishPiece(request, std::move(piece))) {
      CompleteFailure(request,
                      std::make_exception_ptr(TextGenerationError(
                          TextGenerationErrorCode::kOutputBackpressure,
                          "text generation buffered output limit exceeded")));
      return false;
    }
    if (request->stop_filter.stopped()) {
      request->result.stop_sequence = request->stop_filter.matched_sequence();
      finish_reason = TextGenerationBackend::FinishReason::kStopSequence;
    }
    return true;
  }

  void CompleteSuccess(const std::shared_ptr<ScheduledRequest>& request,
                       TextGenerationBackend::FinishReason finish_reason) {
    if ((finish_reason == TextGenerationBackend::FinishReason::kStop ||
         finish_reason == TextGenerationBackend::FinishReason::kLength) &&
        !PublishHeldText(request, finish_reason))
      return;
    if (request->stop_filter.enabled()) {
      auto tail = request->stop_filter.Finish();
      request->result.text += tail;
      if (!tail.empty() && !PublishPiece(request, std::move(tail)))
        throw TextGenerationError(
            TextGenerationErrorCode::kOutputBackpressure,
            "text generation buffered output limit exceeded");
    }
    // A stop may land on a preview, an unadvanced AR token, or inside an
    // accepted speculative block. Retain only correctly labelled executed
    // state, using the same cache reconciliation as an interrupted request.
    // Read before the commit returns the leased state.
    const auto ngram = request->runner_request.ngram_rows();
    request->result.ngram_rows = ngram.rows;
    request->result.ngram_dedup_rows = ngram.dedup_rows;
    request->result.ngram_cache_hits = ngram.cache_hits;
    request->result.ngram_disk_reads = ngram.disk_reads;
    request->result.abliteration =
        request->runner_request.abliteration_report();
    if (request->readmitted_abliteration &&
        (!request->result.abliteration ||
         request->readmitted_abliteration->skipped.empty()))
      // Readmitted: the ON lease detects nothing; report the OFF detection.
      request->result.abliteration = request->readmitted_abliteration;
    else if (request->readmitted_abliteration) {
      // Capped: the OFF run's own report (with its generated-row scores).
      request->result.abliteration->position.reset();
      request->result.abliteration->skipped =
          request->readmitted_abliteration->skipped;
    }
    // A stop sequence or loop stop may cut inside an executed step.
    const auto cache_commit =
        finish_reason == TextGenerationBackend::FinishReason::kStopSequence ||
                finish_reason ==
                    TextGenerationBackend::FinishReason::kLoopDetected
            ? request->runner_request.Cancel()
            : request->runner_request.Commit();
    request->result.component_cache = cache_commit.component_cache;
    request->result.cache_snapshot_bytes = cache_commit.snapshot_bytes;
    request->result.cache_snapshot_ms = cache_commit.snapshot_ms;
    request->result.cache_disk_queued_bytes = cache_commit.disk_queued_bytes;
    request->result.cache_disk_enqueue_ms = cache_commit.disk_enqueue_ms;
    request->result.cache_shared_prefix_snapshots =
        cache_commit.shared_prefix_snapshots;
    request->result.cache_shared_prefix_bytes =
        cache_commit.shared_prefix_bytes;
    request->result.cache_shared_prefix_ms = cache_commit.shared_prefix_ms;
    FinalizeResult(request, finish_reason);
    LogDecodeProgress(request, true);
    // Recorded here rather than by the HTTP adapter, so a client that leaves
    // before reading the result still counts.
    RecordRequestMetrics(*counters, request->result);
    PublishTerminal(*counters, request);
  }

  void ProcessQueuedCancellations() {
    for (const auto& request : QueuedSnapshot()) {
      try {
        const bool deadline_exceeded = DeadlineExceeded(request);
        const bool cancelled =
            !deadline_exceeded && CancellationRequested(request);
        if (!(deadline_exceeded || cancelled) || !RemoveQueued(request)) {
          continue;
        }
        if (deadline_exceeded) {
          CompleteDeadline(request);
        } else {
          CompleteCancelled(request);
        }
      } catch (...) {
        if (RemoveQueued(request)) {
          CompleteFailure(request, std::current_exception());
        }
      }
    }
  }

  /// Parks a cold request behind a resident one that is still prefilling the
  /// longest prefix both prompts share. That request publishes a checkpoint
  /// there, so this one restores it instead of prefilling the same tokens in
  /// lockstep. Prefill runs one request at a time, so waiting costs nothing.
  [[nodiscard]] bool WaitForSharedPrefix(
      const std::shared_ptr<ScheduledRequest>& request,
      std::span<const std::deque<std::shared_ptr<ScheduledRequest>>* const>
          residents,
      std::size_t waiting) {
    // Scoring requests neither wait for nor lead a shared prefix: a short
    // scoring prompt is never prefilled to the shared checkpoint, and
    // waiting would keep it out of the next scoring unit.
    if (std::exchange(request->prefix_considered, true) ||
        !request->cache_prompt || !request->score_tokens.empty() ||
        // Parked requests hold no runner lease; bound their reservations like
        // admitted ones.
        waiting + 1 >= runner_pool->capacity())
      return false;
    std::shared_ptr<ScheduledRequest> leader;
    std::size_t common = 0;
    const std::span<const TextRunnerToken> prompt(request->prompt);
    for (const auto* list : residents) {
      for (const auto& resident : *list) {
        // A leader that reuses nothing keeps the passes of an identical cold
        // request: a peer's shared checkpoint would split them.
        if (IsTerminal(resident) || !resident->runner_request ||
            resident->runner_request.prefill_complete() ||
            !resident->score_tokens.empty() || !resident->cache_prompt)
          continue;
        const auto other = resident->runner_request.prompt();
        const auto shared = static_cast<std::size_t>(
            std::ranges::mismatch(prompt, other).in1 - prompt.begin());
        if (shared <= common ||
            shared <= resident->runner_request.prefill_position())
          continue;
        const auto identity =
            request->prompt_context
                ? request->prompt_context->CacheIdentity(shared)
                : std::span<const std::uint8_t>{};
        if (!std::ranges::equal(
                identity, resident->runner_request.input_identity(shared)))
          continue;
        leader = resident;
        common = shared;
      }
    }
    if (leader == nullptr)
      return false;
    // A longer retained prefix, such as this conversation's previous turn,
    // already beats waiting for a peer.
    const auto cached =
        runner_pool->CachedPrefixTokens(prompt, request->prompt_context.get());
    // A leader may have leased a deeper native frontier than a sibling can
    // restore. Share its next planned checkpoint even for a short suffix:
    // replaying generated tokens through prefill can change recurrent state.
    // Ordinary cold-prefix sharing retains its minimum-work threshold.
    const auto minimum_gain =
        leader->runner_request.cached_prompt_tokens() > cached
            ? std::size_t{1}
            : TextRunnerPool::Request::kSharedPrefixMinTokens;
    if (common < cached + minimum_gain)
      return false;
    const auto position = leader->runner_request.ShareCheckpoint(common);
    if (position < cached + minimum_gain)
      return false;
    request->prefix_leader = std::move(leader);
    request->prefix_position = position;
    request->prefix_wait_start = Clock::now();
    if (Logger::Enabled(LogLevel::kDebug)) {
      std::ostringstream line;
      line << "event=shared_prefix_wait id=" << request->id
           << " leader=" << request->prefix_leader->id << " tokens=" << position
           << " cached=" << cached << " prompt_tokens=" << prompt.size();
      Logger::Debug("cache", line.str());
    }
    return true;
  }

  /// A parked request resumes once its leader's checkpoint is retained, or
  /// once the leader can no longer publish it.
  [[nodiscard]] bool SharedPrefixSettled(
      const std::shared_ptr<ScheduledRequest>& request) const {
    const auto& leader = request->prefix_leader;
    if (IsTerminal(leader) || !leader->runner_request ||
        leader->runner_request.prefill_complete() ||
        leader->runner_request.prefill_position() > request->prefix_position)
      return true;
    return leader->runner_request.prefill_position() ==
               request->prefix_position &&
           runner_pool->CachedPrefixTokens(request->prompt,
                                           request->prompt_context.get()) >=
               request->prefix_position;
  }

  [[nodiscard]] std::optional<detail::PublicationWaitEstimate::Milliseconds>
  PublicationLimit(const TextPendingPublication& pending) const {
    // An unchanged retry waits up to the short-replay cap for its own
    // queued prompt end, which restores the request it retries exactly (a
    // shorter boundary would prefill its last tokens in other passes); its
    // write does not yield meanwhile (ComponentTextCache::PendingPublication).
    if (pending.exact_retry)
      return detail::PublicationWaitEstimate::Milliseconds(
          detail::PublicationWaitEstimate::kShortReplayMaximumWait);
    // A short retry must not wait behind a large active disk write longer
    // than cold prefill would cost (or two seconds without a timing sample).
    if (pending.short_replay)
      return publication_prefill.ShortReplayLimit(pending.Gain());
    return publication_prefill.Limit(pending.Gain());
  }

  /// Drops stopped parked requests and releases settled ones in arrival
  /// order. Released requests are admitted before newer queued ones.
  void UpdateWaiting(std::deque<std::shared_ptr<ScheduledRequest>>& waiting) {
    // What makes a write no longer worth waiting for may serve one request
    // only: an idle slot's live frontier, rewind point or held prompt end is
    // continued in place. While a request released for one is not admitted
    // yet, no other is released for one; they look again once it holds the
    // slot, and keep waiting for the write when nothing else serves them.
    bool in_place_pending =
        std::ranges::any_of(waiting, [](const auto& request) {
          return request->released_in_place && !request->publication_waiting &&
                 !request->prefix_leader;
        });
    for (auto it = waiting.begin(); it != waiting.end();) {
      const auto& request = *it;
      if (CompleteIfStopped(request)) {
        it = waiting.erase(it);
        continue;
      }
      if (request->prefix_leader && SharedPrefixSettled(request)) {
        const double wait_ms = std::chrono::duration<double, std::milli>(
                                   Clock::now() - *request->prefix_wait_start)
                                   .count();
        request->result.shared_prefix_wait_ms = wait_ms;
        if (Logger::Enabled(LogLevel::kDebug)) {
          std::ostringstream line;
          line << "event=shared_prefix_ready id=" << request->id
               << " leader=" << request->prefix_leader->id
               << " tokens=" << request->prefix_position
               << " wait_ms=" << wait_ms;
          Logger::Debug("cache", line.str());
        }
        request->prefix_leader.reset();
      }
      if (request->publication_waiting) {
        const auto pending = runner_pool->PendingPublication(
            request->prompt, request->prompt_context.get(),
            request->publication.checkpoint_id, request->cache_prefix_tokens);
        if (!pending) {
          // Published, failed or superseded: the matching job is no longer
          // pending. Its completion log carries this same checkpoint ID.
          EndPublicationWait(request, "not_pending");
        } else {
          request->publication = *pending;
          // Held back by another in-place release: it still waits for the
          // write, bounded as if only the shared state were available.
          // Without a timing estimate (a server that has seen only short
          // prompts) it waits up to the short-replay cap rather than leaving
          // at once for the state another request takes.
          auto waited = *pending;
          bool held_back = false;
          if (!pending->WorthWaiting()) {
            const auto shared = pending->ForShared();
            const bool in_place = shared.WorthWaiting();
            if (!in_place || !std::exchange(in_place_pending, true)) {
              request->released_in_place = in_place;
              EndPublicationWait(request, "available");
            } else {
              waited = shared;
              held_back = true;
            }
          }
          auto limit = request->publication_waiting ? PublicationLimit(waited)
                                                    : std::nullopt;
          if (!limit && held_back)
            limit = detail::PublicationWaitEstimate::Milliseconds(
                detail::PublicationWaitEstimate::kShortReplayMaximumWait);
          if (limit) {
            // Neither slower samples nor a new disk job may extend the
            // deadline or restart this request's one publication wait.
            request->publication_wait_limit = detail::UpdatedWaitLimit(
                request->publication_wait_limit, waited, *limit);
            if (Clock::now() - *request->publication_wait_start >=
                request->publication_wait_limit) {
              const auto cap =
                  waited.short_replay || waited.exact_retry
                      ? detail::PublicationWaitEstimate::kShortReplayMaximumWait
                      : detail::PublicationWaitEstimate::kMaximumWait;
              EndPublicationWait(request, request->publication_wait_limit == cap
                                              ? "cap"
                                              : "cost_bound");
            }
          } else {
            // Ends a wait still running; a released request is unchanged.
            EndPublicationWait(request, "no_estimate");
          }
        }
      }
      ++it;
    }
  }

  [[nodiscard]] static std::shared_ptr<ScheduledRequest> PopReleased(
      std::deque<std::shared_ptr<ScheduledRequest>>& waiting) {
    const auto released =
        std::ranges::find_if(waiting, [](const auto& request) {
          return request->prefix_leader == nullptr &&
                 !request->publication_waiting;
        });
    if (released == waiting.end())
      return {};
    auto request = std::move(*released);
    waiting.erase(released);
    return request;
  }

  void Admit(std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
             std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
             std::deque<std::shared_ptr<ScheduledRequest>>& capturing,
             std::deque<std::shared_ptr<ScheduledRequest>>& waiting,
             const std::stop_token& stop_token, std::size_t kv_waiting_count) {
    UpdateWaiting(waiting);
    const std::array<const std::deque<std::shared_ptr<ScheduledRequest>>*, 2>
        residents{&prefilling, &capturing};
    // A request whose session a queued disk write holds waits for it while
    // later ones are admitted. Each is tried once per pass and goes back to
    // the front of `waiting`, in its order, when the pass ends.
    struct SlotDeferred {
      std::deque<std::shared_ptr<ScheduledRequest>>& waiting;
      std::vector<std::shared_ptr<ScheduledRequest>> requests;
      ~SlotDeferred() {
        waiting.insert(waiting.begin(),
                       std::make_move_iterator(requests.begin()),
                       std::make_move_iterator(requests.end()));
      }
    } slot_deferred{waiting, {}};
    // Captures retain their runner lease until decoding resumes.
    while (!stop_token.stop_requested() && prefilling.size() + decoding.size() +
                                                   capturing.size() +
                                                   kv_waiting_count <
                                               runner_pool->capacity()) {
      auto request = PopReleased(waiting);
      if (request == nullptr) {
        // Parked followers already reserve a visible admission session. They
        // may resume in place, but new arrivals must respect those
        // reservations. Short publication waits reserve capacity too; their
        // non-extending deadline is at most two seconds, checked between work
        // units, so a busy writer cannot reserve admission indefinitely.
        if (prefilling.size() + decoding.size() + capturing.size() +
                kv_waiting_count + waiting.size() +
                slot_deferred.requests.size() >=
            runner_pool->capacity())
          return;
        request = PopQueued();
      }
      if (request == nullptr) {
        return;
      }
      try {
        if (CompleteIfStopped(request)) {
          continue;
        }
        if (WaitForSharedPrefix(request, residents, waiting.size())) {
          waiting.push_back(std::move(request));
          continue;
        }
        if (request->cache_prompt && !request->publication_wait_start) {
          if (const auto pending = runner_pool->PendingPublication(
                  request->prompt, request->prompt_context.get(), 0,
                  request->cache_prefix_tokens)) {
            request->publication = *pending;
            if (const auto limit = PublicationLimit(*pending)) {
              request->publication_wait_limit = *limit;
              request->publication_wait_start = Clock::now();
              request->publication_waiting = true;
              LogPublicationWait(request, "start");
              waiting.push_back(std::move(request));
              continue;
            }
            request->publication.priority.reset();
            LogPublicationWait(request, "skip", "no_estimate");
          }
        }

        if (!RequestMemoryReady(request)) {
          // Parked like a slot-deferred request: later ones are still
          // admitted, and it is tried again on the next pass.
          slot_deferred.requests.push_back(std::move(request));
          continue;
        }
        const auto guarantor = kv_guarantor.lock();
        const bool full_rows =
            !ProgressiveRows() || !guarantor || IsTerminal(guarantor);
        const auto row_limit =
            full_rows && ProgressiveRows()
                ? runner_pool->runner().Descriptor().max_context
            : ProgressiveRows()
                ? std::min(request->token_limit, kKvDecodeWindow)
                : request->token_limit;
        if (!runner_pool->SlotReady(
                request->prompt, request->prompt_context.get(),
                request->cache_prompt, request->cache_prefix_tokens)) {
          slot_deferred.requests.push_back(std::move(request));
          continue;
        }
        if (!runner_pool->AdmissionReady(
                request->prompt, row_limit, request->prompt_context.get(),
                request->cache_prompt, request->cache_prefix_tokens)) {
          // The row pool cannot hold this request until residents finish.
          // Retry on a later pass so they keep decoding meanwhile.
          waiting.push_front(std::move(request));
          return;
        }

        const std::weak_ptr<ScheduledRequest> weak_request = request;
        // A request claiming memory keeps its prompt until the claim is
        // reserved: live headroom read again there may have moved since the
        // check (a disk write started pinning host memory), and the request
        // then waits as a check that said kWait would have it.
        const bool claims_memory =
            request->memory_claim && (request->memory_claim->persistent_bytes ||
                                      request->memory_claim->scratch_bytes);
        try {
          request->runner_request = runner_pool->Acquire(
              claims_memory ? request->prompt : std::move(request->prompt),
              request->sampling,
              [weak_request, stop_token] {
                const auto request = weak_request.lock();
                return stop_token.stop_requested() || request == nullptr ||
                       CancellationRequested(request) ||
                       DeadlineExceeded(request);
              },
              claims_memory ? request->prompt_context
                            : std::move(request->prompt_context),
              request->cache_prompt, request->cache_prefix_tokens,
              request->stop_at_eos, request->system_prefix_tokens,
              request->cache_persist);
        } catch (const RequestMemoryRefused&) {
          if (!claims_memory)
            throw;
          const auto now = Clock::now();
          if (request->memory_wait_start &&
              now - *request->memory_wait_start >= kMemoryWaitLimit)
            throw;
          if (!request->memory_wait_start)
            request->memory_wait_start = now;
          request->memory_checked = now;
          slot_deferred.requests.push_back(std::move(request));
          continue;
        }
        // Each admission may restore or capture a checkpoint of its own.
        progress.fetch_add(1, std::memory_order_relaxed);
        if (!request->runner_request) {
          CompleteCancelled(request);
          continue;
        }
        try {
          request->runner_request.ReserveRows(row_limit);
        } catch (const std::length_error&) {
          // AdmissionReady counts the blocks the request maps, not the copy
          // of a shared block its restored frontier splits. With residents
          // that will return rows, wait for them as row growth does
          // (TryGrowRows); alone, the pool cannot hold the request.
          if (decoding.empty() && prefilling.empty() && capturing.empty())
            throw;
          ReturnToQueue(request);
          waiting.push_front(std::move(request));
          return;
        }
        if (ProgressiveRows() && full_rows)
          kv_guarantor = request;

        request->result.component_cache =
            request->runner_request.component_cache_metrics();
        request->result.cache_hit = request->runner_request.cache_hit();
        const auto lookup = request->runner_request.cache_lookup();
        request->result.cache_miss_reason = lookup.miss_reason;
        request->result.cache_common_prefix_tokens =
            lookup.common_prefix_tokens;
        request->result.cache_checkpoint_tokens = lookup.checkpoint_tokens;
        request->result.cached_prompt_tokens =
            request->runner_request.cached_prompt_tokens();
        request->live_cached_prompt_tokens.store(
            request->result.cached_prompt_tokens, std::memory_order_relaxed);
        request->result.cache_restore_bytes =
            request->runner_request.cache_restore_bytes();
        request->result.cache_restore_ms =
            request->runner_request.cache_restore_ms();
        request->result.cache_disk_hit =
            request->runner_request.cache_disk_hit();
        request->result.incremental_prefill_supported =
            capabilities.incremental_prefill;
        if (request->readmitting) {
          // The cache fields above now describe the ON lease; queue time and
          // residency stay those of the first admission.
          request->readmitting = false;
          request->readmitted_abliteration->reprefill_tokens =
              request->runner_request.prompt_tokens() -
              request->runner_request.cached_prompt_tokens();
          Logger::Info(
              "abliteration",
              "event=readmitted request=" + std::to_string(request->id) +
                  " cached_tokens=" +
                  std::to_string(request->result.cached_prompt_tokens) +
                  " reprefill_tokens=" +
                  std::to_string(
                      request->readmitted_abliteration->reprefill_tokens));
        } else {
          request->result.queue_ms = std::chrono::duration<double, std::milli>(
                                         Clock::now() - request->request_start)
                                         .count();
          request->result.resident_requests_at_admission =
              prefilling.size() + decoding.size() + capturing.size() +
              kv_waiting_count + 1;
        }
        request->runner_request.LogMemory("admission", true);
        PublishAdmission(request);
        PublishPromptProgress(request);
        request->phase.store(TextRequestPhase::kAdmitted,
                             std::memory_order_release);
        request->phase.store(DecodeReady(request)
                                 ? TextRequestPhase::kDecodeReady
                                 : TextRequestPhase::kPrefilling,
                             std::memory_order_release);
        if (DecodeReady(request)) {
          request->decode_due = true;
          decoding.push_back(std::move(request));
        } else {
          // The last-served prefill just moved to the back of its round.
          // Give an arrival its first turn before repeating that work, while
          // retaining the order of peers that have already been waiting.
          auto next = prefilling.end();
          if (!prefilling.empty() &&
              prefilling.back()->id == last_prefill_request_id) {
            --next;
          }
          prefilling.insert(next, std::move(request));
        }
      } catch (const RequestMemoryRefused& error) {
        // The client gets the short message; the numbers stay in this log.
        if (!error.logged())
          Logger::Warn("memory", "event=image_memory_wait request=" +
                                     std::to_string(request->id) + " " +
                                     error.detail());
        CompleteFailure(request, std::current_exception());
      } catch (...) {
        CompleteFailure(request, std::current_exception());
      }
    }
  }

  /// Request-specific memory (image input). True when its claim fits now.
  /// False parks it while memory that can actually be released is held
  /// (other image claims, pending disk writes' pinned host memory), checked
  /// at most every kMemoryRecheck for at most kMemoryWaitLimit. Otherwise
  /// throws RequestMemoryRefused; each start/proceed/failure is logged.
  bool RequestMemoryReady(const std::shared_ptr<ScheduledRequest>& request) {
    const auto& runner = runner_pool->runner();
    if (!request->memory_claim)
      request->memory_claim =
          runner.RequestMemoryClaimFor(request->prompt_context.get());
    const auto claim = *request->memory_claim;
    if (claim.persistent_bytes == 0 && claim.scratch_bytes == 0)
      return true;
    const auto now = Clock::now();
    if (request->memory_wait_start &&
        now - request->memory_checked < kMemoryRecheck)
      return false;
    const auto check =
        runner.CheckRequestMemory(claim, runner_pool->HostWritesPending());
    request->memory_checked = now;
    if (check.fit == MemoryFit::kFits) {
      if (request->memory_wait_start) {
        LogMemoryWait(*request, "proceed", check);
        request->memory_wait_start.reset();
      }
      return true;
    }
    if (check.fit == MemoryFit::kWait) {
      if (!request->memory_wait_start) {
        request->memory_wait_start = now;
        LogMemoryWait(*request, "start", check);
        return false;
      }
      if (now - *request->memory_wait_start < kMemoryWaitLimit)
        return false;
    }
    LogMemoryWait(*request, request->memory_wait_start ? "failed" : "refused",
                  check);
    throw RequestMemoryRefused(DescribeMemoryCheck(check), true);
  }

  using PrefillQueue = std::deque<std::shared_ptr<ScheduledRequest>>;

  [[nodiscard]] bool FitsResidentPass(std::size_t tokens,
                                      std::size_t limit) const {
    return tokens <= limit && tokens <= capabilities.resident_prefill_through;
  }

  [[nodiscard]] static std::size_t RemainingPrefill(
      const std::shared_ptr<ScheduledRequest>& request) {
    return request->runner_request.prompt_tokens() -
           request->runner_request.prefill_position();
  }

  // A scoring request leaves at most kScoringPromptTailTokens of its prompt
  // unfed: the scoring work unit feeds them in the same passes as the scored
  // tokens (TextModelRunner::ScoreTokens), so a short prompt costs no pass of
  // its own. Longer prompts prefill down to that tail in ordinary chunks,
  // between other requests' work.
  [[nodiscard]] static bool ScoringReady(
      const std::shared_ptr<ScheduledRequest>& request) {
    return !request->score_tokens.empty() &&
           RemainingPrefill(request) <= kScoringPromptTailTokens;
  }
  [[nodiscard]] static bool DecodeReady(
      const std::shared_ptr<ScheduledRequest>& request) {
    return request->runner_request.prefill_complete() || ScoringReady(request);
  }

  [[nodiscard]] bool ShortPrefill(
      const std::shared_ptr<ScheduledRequest>& request) const {
    const std::size_t limit = scheduler_policy.short_prefill_priority_tokens;
    return limit != 0 && RemainingPrefill(request) <= limit;
  }

  // Round-robin order, except that a long front yields its turn to the peer
  // with the fewest tokens left at or under the priority limit (queue order
  // breaks ties) until that many tokens have bypassed it since its last turn.
  // Short peers keep round-robin order except for the tail at admission.
  [[nodiscard]] PrefillQueue::iterator SelectPrefill(
      PrefillQueue& prefilling, bool may_finish_tail) const {
    const std::size_t limit = scheduler_policy.short_prefill_priority_tokens;
    const auto front = prefilling.begin();
    if (limit == 0 || short_priority_bypassed_tokens >= limit)
      return front;
    if (ShortPrefill(*front)) {
      // A group of arrivals goes before the previous turn. Finish a
      // bounded resident tail first only when it is strictly shorter
      // than every arrival. Ties keep admission order.
      if (!may_finish_tail || prefilling.size() == 1)
        return front;
      const auto last = std::prev(prefilling.end());
      const auto tail = RemainingPrefill(*last);
      if ((*last)->id == last_prefill_request_id &&
          !(*last)->after_extended_prefill &&
          FitsResidentPass(
              tail, std::min(limit, prefill_policy.decode_active_tokens)) &&
          std::all_of(front, last, [tail](const auto& arrival) {
            return tail < RemainingPrefill(arrival);
          }))
        return last;
      return front;
    }
    auto selected = front;
    for (auto peer = std::next(front); peer != prefilling.end(); ++peer) {
      if (ShortPrefill(*peer) &&
          (selected == front ||
           RemainingPrefill(*peer) < RemainingPrefill(*selected)))
        selected = peer;
    }
    return selected;
  }

  // Steps the selected prefill and accounts for the long front it bypassed.
  // A long step starts a new bypass window, and so does any step while no
  // long prefill is queued (one that was cancelled, failed or became short).
  // A cancelled out-of-turn pick bypassed nothing.
  // `others_resident`: a decoder or a waiting request is held beside the
  // prefill queues, so no step is lone.
  std::shared_ptr<ScheduledRequest> StepSelectedPrefill(
      PrefillQueue& prefilling, PrefillQueue::iterator selected,
      bool decoder_runnable, const PrefillQueue& capturing,
      bool others_resident) {
    const bool priority_pick = selected != prefilling.begin();
    const bool long_step = !ShortPrefill(*selected);
    auto request = std::move(*selected);
    prefilling.erase(selected);
    const std::size_t prefilled = request->result.prefill_tokens;
    if (decoder_runnable) {
      StepPrefill(request, true);
    } else {
      // A short peer bounds the step; so does any prioritized peer when the
      // step is a long prefill's turn, so its turn costs one bounded chunk.
      const bool short_peer_waiting = std::any_of(
          prefilling.begin(), prefilling.end(), [&](const auto& peer) {
            return RemainingPrefill(peer) <=
                       prefill_policy.decode_active_tokens ||
                   (long_step && ShortPrefill(peer));
          });
      // Requests can arrive during the step, so an empty queue does not
      // keep the whole pass.
      // Lone: nothing else prefills, captures, decodes or waits. Decided per
      // step, so a request admitted meanwhile bounds the next one.
      const bool lone =
          !others_resident && prefilling.empty() && capturing.empty();
      StepPrefill(
          request, false, !capturing.empty() || short_peer_waiting,
          prefilling.size() + capturing.size() + 1 < runner_pool->capacity(),
          lone);
    }
    if (long_step ||
        std::all_of(prefilling.begin(), prefilling.end(),
                    [&](const auto& peer) { return ShortPrefill(peer); }))
      short_priority_bypassed_tokens = 0;
    else if (priority_pick && !IsTerminal(request))
      short_priority_bypassed_tokens +=
          request->result.prefill_tokens - prefilled;
    return request;
  }

  void StepPrefill(const std::shared_ptr<ScheduledRequest>& request,
                   bool decoder_runnable, bool peer_waiting = false,
                   bool session_free = false, bool lone = false) {
    try {
      if (CompleteIfStopped(request)) {
        return;
      }

      request->phase.store(TextRequestPhase::kPrefilling,
                           std::memory_order_release);
      last_prefill_request_id = request->id;
      // Bound work for short waiting prefills and captures as well as decoders.
      // Long prefills alone retain the model's efficient chunk size, up to
      // the admission interval while an arrival could take a free session.
      const bool bounded_prefill = capabilities.incremental_prefill &&
                                   (decoder_runnable || peer_waiting);
      std::size_t budget = bounded_prefill
                               ? prefill_policy.decode_active_tokens
                               : request->runner_request.prompt_tokens();
      // A lone prompt may take the runner's lone step instead: an arrival
      // then waits for that one step, and the next step is bounded again.
      // The first step after an extended lone pass runs to the next interval
      // multiple plus one interval (at most a narrow pass), rather than a
      // sliver up to that multiple.
      // The runner sees the same request budget at checkpoint planning,
      // prefill and lookahead, even when a checkpoint shortens the step.
      const bool can_admit =
          !bounded_prefill && capabilities.incremental_prefill && session_free;
      const auto lone_prefill_tokens =
          can_admit && lone
              ? capabilities.LonePrefillBudget(
                    request->runner_request.cached_prompt_tokens(),
                    request->runner_request.prompt_tokens())
              : 0;
      const bool lone_step = lone_prefill_tokens > kAdmissionPrefillTokens;
      if (lone_step) {
        budget = std::min(budget, lone_prefill_tokens);
      } else if (can_admit) {
        budget = kAdmissionPrefillTokens -
                 request->runner_request.prefill_position() %
                     kAdmissionPrefillTokens;
        if (request->after_extended_prefill && budget < kAdmissionPrefillTokens)
          budget += kAdmissionPrefillTokens;
        // A live frontier or checkpoint can stop just before the grid.
        // Finish a resident suffix within one admission interval instead
        // of making it wait another round. The runner still stops at
        // every mandatory checkpoint.
        const auto remaining = RemainingPrefill(request);
        if (remaining > budget &&
            FitsResidentPass(remaining, kAdmissionPrefillTokens))
          budget = remaining;
      }
      // A checkpoint can split a resident suffix that already fit in
      // one interval. Keep its runner budget and allow the short tail.
      request->after_extended_prefill =
          lone_step &&
          !FitsResidentPass(RemainingPrefill(request), kAdmissionPrefillTokens);
      // A scoring prompt stops at its tail (ScoringReady).
      if (!request->score_tokens.empty())
        budget = std::min(budget,
                          RemainingPrefill(request) - kScoringPromptTailTokens);
      if ((decoder_runnable || runner_pool->capacity() > 1) &&
          !capabilities.incremental_prefill) {
        request->result.prefill_fallback_reason =
            "incremental_prefill_unavailable";
      }
      const bool cold_short = request->runner_request.prefill_position() == 0 &&
                              request->runner_request.prompt_tokens() < 256;
      const auto start = Clock::now();
      const auto step = request->runner_request.Prefill(budget, lone);
      const double step_ms =
          std::chrono::duration<double, std::milli>(Clock::now() - start)
              .count();
      request->result.prefill_ms += step_ms;
      request->result.prefill_tokens += step.consumed_tokens;
      if (!decoder_runnable && !peer_waiting) {
        publication_prefill.Observe(step.consumed_tokens, step_ms);
        if (cold_short)
          publication_prefill.ObserveColdShort(step.consumed_tokens, step_ms);
      }
      request->live_prefill_tokens.store(request->result.prefill_tokens,
                                         std::memory_order_relaxed);
      counters->total_prompt_tokens.fetch_add(step.consumed_tokens,
                                              std::memory_order_relaxed);
      ++request->result.prefill_chunks;
      request->result.max_prefill_chunk_tokens = std::max(
          request->result.max_prefill_chunk_tokens, step.consumed_tokens);
      request->runner_request.LogMemory("prefill");
      LogPrefillProgress(request, step.consumed_tokens, step_ms);
      PublishPromptProgress(request);

      if (decoder_runnable) {
        ++request->result.active_decode_prefill_chunks;
        ++consecutive_active_prefill_chunks;
        request->result.max_consecutive_active_prefill_chunks =
            std::max(request->result.max_consecutive_active_prefill_chunks,
                     consecutive_active_prefill_chunks);
      } else {
        consecutive_active_prefill_chunks = 0;
      }

      if (CompleteIfStopped(request)) {
        return;
      }
      if (step.decode_ready && Readmit(request))
        return;

      request->phase.store(step.decode_ready ? TextRequestPhase::kDecodeReady
                                             : TextRequestPhase::kPrefilling,
                           std::memory_order_release);
    } catch (...) {
      const auto failure = std::current_exception();
      if (!CompleteIfStopped(request)) {
        CompleteFailure(request, failure);
      }
    }
  }

  // R2 A2: a dynamic abliteration profile detected on the last prompt row
  // (TextModelRunner::PrefillReadmission) runs the request again as an
  // explicit ON request. This is the only path for a prompt-row detection:
  // the engine never switches it mid-request (DynamicAbliteration::Engage
  // refuses one). The OFF lease is committed (its prompt state stays cached
  // for OFF requests; Commit joins the prompt checkpoint's capture, one
  // component copy, on this step) and the request goes back to the front of
  // admission with the ON context, where the usual readiness checks (rows,
  // memory, publication waits) and cancellation apply; it then restores the
  // longest ON checkpoint and prefills the rest ON in ordinary bounded steps.
  // Returns whether the request left its lease.
  bool Readmit(const std::shared_ptr<ScheduledRequest>& request) {
    std::shared_ptr<const TextPromptContext> context;
    try {
      context = request->runner_request.readmission();
    } catch (const std::invalid_argument& error) {
      // The detected set cannot run together (PlanAbliteration): stay OFF
      // and report it, as the re-prefill cap does.
      auto report = request->runner_request.abliteration_report();
      if (!report)
        report.emplace();
      report->position.reset();
      report->skipped = "union";
      request->readmitted_abliteration = std::move(report);
      Logger::Warn(
          "abliteration",
          "event=readmit_skipped request=" + std::to_string(request->id) +
              " reason=union detail=\"" + error.what() + "\"");
      return false;
    }
    if (!context)
      return false;
    auto report = request->runner_request.abliteration_report();
    if (!report)
      report.emplace();
    const auto prompt = request->runner_request.prompt();
    const auto cached = std::min(
        runner_pool->CachedPrefixTokens(prompt, context.get()), prompt.size());
    const auto remaining = prompt.size() - cached;
    if (remaining > kMaxAbliterationReprefillTokens) {
      // The request stays OFF; the detection is still reported.
      report->position.reset();
      report->skipped = "reprefill_cap";
      request->readmitted_abliteration = std::move(report);
      Logger::Info(
          "abliteration",
          "event=readmit_skipped request=" + std::to_string(request->id) +
              " reprefill_tokens=" + std::to_string(remaining));
      return false;
    }
    report->position = 0;
    report->reprefill_tokens = remaining;
    request->readmitted_abliteration = std::move(report);
    std::vector<TextRunnerToken> tokens(prompt.begin(), prompt.end());
    const auto committed = request->runner_request.Commit();
    request->result.cache_snapshot_bytes += committed.snapshot_bytes;
    // Without its lease the request can guarantee no pool rows: drop the
    // guarantee so RenewRows promotes a resident and the request is
    // re-admitted as an ordinary borrower.
    if (kv_guarantor.lock() == request)
      kv_guarantor.reset();
    request->prompt = std::move(tokens);
    request->prompt_context = std::move(context);
    request->readmitting = true;
    // Prompt progress restarts for the ON pass; prefill_tokens and
    // prefill_ms keep both passes (their rate stays one rate of real work).
    request->progress_base = request->result.prefill_tokens;
    request->prefill_start.reset();
    request->phase.store(TextRequestPhase::kQueued, std::memory_order_release);
    progress.fetch_add(1, std::memory_order_relaxed);
    Logger::Info(
        "abliteration",
        "event=readmit request=" + std::to_string(request->id) + " profile=" +
            (request->readmitted_abliteration->triggered.empty()
                 ? std::string("none")
                 : request->readmitted_abliteration->triggered[0]) +
            " estimated_reprefill_tokens=" + std::to_string(remaining));
    return true;
  }

  /// Releases an admitted request's lease before any of its work ran, so it
  /// can be admitted again: its prompt and context return to the request.
  void ReturnToQueue(const std::shared_ptr<ScheduledRequest>& request) {
    const auto prompt = request->runner_request.prompt();
    std::vector<TextRunnerToken> tokens(prompt.begin(), prompt.end());
    auto context = request->runner_request.context();
    (void)request->runner_request.Cancel();
    request->runner_request = {};
    request->prompt = std::move(tokens);
    request->prompt_context = std::move(context);
  }

  // A capture the last step started copies device state on a transfer stream
  // while no device work is queued. Parked at once, it waited behind a peer's
  // whole prefill pass (C4): the copy can share a capped hardware queue with
  // the executor stream, and the scheduler polls captures only between passes.
  // A brief wait finishes the usual capture first; slower ones still park.
  [[nodiscard]] Clock::time_point CaptureSettleDeadline() const {
    return Clock::now() + scheduler_policy.capture_settle_wait;
  }
  [[nodiscard]] static bool CapturePending(
      const std::shared_ptr<ScheduledRequest>& request,
      Clock::time_point deadline) {
    return request->runner_request.SnapshotPendingUntil(deadline);
  }

  [[nodiscard]] std::optional<Clock::time_point> PrepareDecode(
      const std::shared_ptr<ScheduledRequest>& request) {
    if (CompleteIfStopped(request)) {
      return std::nullopt;
    }

    if (request->advance_pending) {
      if (!request->runner_request.PreparePromptSnapshot())
        return std::nullopt;
      request->advance_pending = false;
      if (!capabilities.final_token_advance_required &&
          request->result.tokens.size() >= request->token_limit) {
        CompleteSuccess(request, TextGenerationBackend::FinishReason::kLength);
        return std::nullopt;
      }
      // Snapshot capture and work for other requests are outside this step.
      return Clock::now();
    }
    request->phase.store(TextRequestPhase::kDecoding,
                         std::memory_order_release);
    const auto decode_start = Clock::now();
    const auto selection = request->runner_request.SelectNext();
    if (selection.stop) {
      PublishTerminalLogprobs(request, selection.logprobs);
      request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
              .count();
      CompleteSuccess(request, TextGenerationBackend::FinishReason::kStop);
      return std::nullopt;
    }

    if (!PublishSelection(request, selection)) {
      return std::nullopt;
    }
    request->result.decode_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
            .count();
    if (request->stop_filter.stopped()) {
      CompleteSuccess(request,
                      TextGenerationBackend::FinishReason::kStopSequence);
      return std::nullopt;
    }
    ResolveLoop(request);
    if (request->loop_stop) {
      CompleteSuccess(request,
                      TextGenerationBackend::FinishReason::kLoopDetected);
      return std::nullopt;
    }
    request->advance_pending = true;
    return PrepareDecode(request);
  }

  const DecodedLogprobs* RetainLogprobs(
      const std::shared_ptr<ScheduledRequest>& request,
      const std::optional<sampling::TokenLogprobs>& values) {
    if (!values)
      return nullptr;
    auto decoded =
        request->logprob_decoder.DecodeToken(*values, [&](auto token) {
          return runner_pool->runner().Decode(std::span(&token, 1));
        });
    // Metadata is bounded by the token budget, not the text byte limit: at
    // top_logprobs 20 that limit would end a default request near 600 tokens.
    request->result.logprobs.push_back(std::move(decoded));
    return &request->result.logprobs.back();
  }

  void PublishTerminalLogprobs(
      const std::shared_ptr<ScheduledRequest>& request,
      const std::optional<sampling::TokenLogprobs>& values) {
    if (const auto* decoded = RetainLogprobs(request, values))
      if (!PublishPiece(request, {}, decoded))
        throw TextGenerationError(TextGenerationErrorCode::kOutputBackpressure,
                                  "logprobs exceed buffered output limit");
  }

  [[nodiscard]] bool PublishSelection(
      const std::shared_ptr<ScheduledRequest>& request,
      const TextDecodeSelection& selection) {
    const auto now = Clock::now();
    if (!request->previous_token.has_value()) {
      request->result.ttft_ms = std::chrono::duration<double, std::milli>(
                                    now - request->request_start)
                                    .count();
    } else {
      const auto inter_token = now - *request->previous_token;
      request->inter_token_total += inter_token;
      request->result.max_inter_token_ms = std::max(
          request->result.max_inter_token_ms,
          std::chrono::duration<double, std::milli>(inter_token).count());
      ++request->inter_token_samples;
    }
    request->previous_token = now;
    if (selection.piece.size() >
        request->max_output_bytes - request->generated_output_bytes) {
      CompleteFailure(request,
                      std::make_exception_ptr(TextGenerationError(
                          TextGenerationErrorCode::kOutputLimit,
                          "text generation output byte limit exceeded")));
      return false;
    }
    request->generated_output_bytes += selection.piece.size();
    const auto* logprobs = RetainLogprobs(request, selection.logprobs);
    request->result.tokens.push_back(selection.token);
    request->live_generated_tokens.store(request->result.tokens.size(),
                                         std::memory_order_relaxed);
    counters->total_gen_tokens.fetch_add(1, std::memory_order_relaxed);
    const auto piece = request->stop_filter.enabled()
                           ? request->stop_filter.Push(selection.piece)
                           : selection.piece;
    if ((!piece.empty() || !request->stop_filter.enabled() || logprobs) &&
        !PublishPiece(request, piece, logprobs)) {
      CompleteFailure(request,
                      std::make_exception_ptr(TextGenerationError(
                          TextGenerationErrorCode::kOutputBackpressure,
                          "text generation buffered output limit exceeded")));
      return false;
    }
    if (capabilities.incremental_text_is_exact) {
      request->result.text += piece;
    }
    if (request->stop_filter.stopped())
      request->result.stop_sequence = request->stop_filter.matched_sequence();
    else
      ObserveLoop(request, selection);
    if (CompleteIfStopped(request)) {
      return false;
    }
    return true;
  }

  struct LoopMarkers {
    std::optional<TextRunnerToken> opener;
    std::vector<TextRunnerToken> ends;
  };

  const LoopMarkers& ReasoningMarkers() {
    if (!loop_markers) {
      LoopMarkers markers;
      try {
        const auto& runner = runner_pool->runner();
        const auto tags = runner.ReasoningBudgetTags();
        for (const auto end : tags.ends)
          if (const auto ids = runner.TokenizeMarkup(end); ids.size() == 1)
            markers.ends.push_back(ids.front());
        if (const auto ids = runner.TokenizeMarkup(tags.start); ids.size() == 1)
          markers.opener = ids.front();
      } catch (const std::exception&) {
        // Unknown tags cannot change the monitor's phase.
      }
      loop_markers = std::move(markers);
    }
    return *loop_markers;
  }

  // Feeds a published token to the request's loop monitor. A detection is
  // always logged. With the loop guard on, an answer loop sets loop_stop: the
  // caller stops publishing at this token and completes the request after
  // its step's accounting. A reasoning loop waits for ResolveLoop, after the
  // whole step is published: an accepted step may itself close reasoning
  // later on, and a forced end can only follow the accepted step.
  void ObserveLoop(const std::shared_ptr<ScheduledRequest>& request,
                   const TextDecodeSelection& selection) {
    if (!request->loop_monitor) {
      const auto initial = request->initial_phase;
      const bool reasoning = initial == OutputPhase::kReasoning ||
                             (initial == OutputPhase::kAuto &&
                              ReasoningMarkers().opener == selection.token);
      request->loop_monitor.emplace(
          request->prompt, reasoning,
          reasoning ? ReasoningMarkers().ends : std::vector<TextRunnerToken>{});
      if (reasoning && ReasoningMarkers().ends.empty() &&
          !reasoning_ends_warned) {
        reasoning_ends_warned = true;
        Logger::Warn("loop",
                     "event=reasoning_end_unknown detail=the runner's "
                     "reasoning end tags are not single tokens; loop "
                     "detection treats whole replies as reasoning");
      }
    }
    const auto found =
        request->loop_monitor->Observe(selection.token, selection.piece);
    if (!found)
      return;
    request->result.loop_detected = true;
    // A first-token preview is not accepted yet; one token cannot complete
    // a loop, so nothing acts there.
    if (!request->sampling.loop_guard || request->result.tokens.size() <= 1) {
      LogLoop(request, *found, "none");
    } else if (!found->reasoning) {
      LogLoop(request, *found, "stop");
      request->loop_stop = true;
    } else {
      request->loop_pending = *found;
    }
  }

  // Acts on a reasoning loop once its step is published; the pool's sampler
  // is then at the monitor's position.
  void ResolveLoop(const std::shared_ptr<ScheduledRequest>& request) {
    if (!request->loop_pending)
      return;
    const auto found = *request->loop_pending;
    request->loop_pending.reset();
    std::string_view action;
    if (request->loop_monitor && !request->loop_monitor->reasoning()) {
      action = "closed";  // the step itself ended reasoning
    } else if (request->runner_request.ForceReasoningEnd()) {
      action = "close";
      request->result.loop_closed_reasoning = true;
    } else if (request->runner_request.ReasoningOpen()) {
      action = "closing";  // the budget is already forcing its end
    } else {
      // No tracked phase to close (greedy, or reasoning already ended where
      // the monitor saw no end token): end the reply instead.
      action = "stop";
      request->loop_stop = true;
    }
    LogLoop(request, found, action);
  }

  // A reasoning loop still pending when the request ends (EOS, a stop
  // sequence, a limit, cancellation or failure in its step) is logged; the
  // reply has ended, so nothing is forced.
  static void FlushPendingLoop(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    if (!request->loop_pending)
      return;
    const auto found = *request->loop_pending;
    request->loop_pending.reset();
    try {
      LogLoop(request, found, "ended");
    } catch (...) {
      // Logging must not fail a completing request.
    }
  }

  // Each detection is logged once, from ObserveLoop, ResolveLoop or
  // FlushPendingLoop: at most once per phase.
  static void LogLoop(const std::shared_ptr<ScheduledRequest>& request,
                      const LoopDetection& found, std::string_view action) {
    Logger::Info("loop",
                 "event=loop_detected request=" + std::to_string(request->id) +
                     " phase=" + (found.reasoning ? "reasoning" : "answer") +
                     " rule=" + std::string(found.rule) +
                     " period=" + std::to_string(found.period) +
                     " repeats=" + std::to_string(found.repeats) +
                     " generated_tokens=" + std::to_string(found.tokens) +
                     " action=" + std::string(action));
  }

  // After a step's publication and accounting: stop sequences first, then a
  // loop stop, otherwise resolve a pending reasoning loop.
  [[nodiscard]] static bool PublicationStopped(
      const std::shared_ptr<ScheduledRequest>& request) {
    return request->stop_filter.stopped() || request->loop_stop;
  }

  void FinishAdvanced(const std::shared_ptr<ScheduledRequest>& request,
                      Clock::time_point decode_start) {
    request->result.decode_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
            .count();
    LogDecodeProgress(request);
    if (CompleteIfStopped(request)) {
      return;
    }
    if (request->result.tokens.size() >= request->token_limit) {
      CompleteSuccess(request, TextGenerationBackend::FinishReason::kLength);
    }
  }

  void StepDecode(const std::shared_ptr<ScheduledRequest>& request) {
    consecutive_active_prefill_chunks = 0;
    if (capabilities.multi_token_decode) {
      StepMultiTokenDecode(request);
      return;
    }
    try {
      const auto decode_start = PrepareDecode(request);
      if (!decode_start.has_value()) {
        return;
      }
      request->runner_request.Advance();
      FinishAdvanced(request, *decode_start);
    } catch (...) {
      const auto failure = std::current_exception();
      if (!CompleteIfStopped(request)) {
        CompleteFailure(request, failure);
      }
    }
  }

  void StepMultiTokenDecode(const std::shared_ptr<ScheduledRequest>& request) {
    consecutive_active_prefill_chunks = 0;
    try {
      if (CompleteIfStopped(request)) {
        return;
      }

      request->phase.store(TextRequestPhase::kDecoding,
                           std::memory_order_release);
      if (!PrepareFirstSnapshot(request))
        return;
      const auto decode_start = Clock::now();
      const std::size_t remaining =
          request->token_limit - request->result.tokens.size() +
          (request->preview_token.has_value() ? 1 : 0);
      const auto step = request->runner_request.DecodeStep(
          std::min(remaining, request->runner_request.ReservedDecodeTokens()),
          resident_requests);
      request->result.draft_rounds += step.draft_rounds;
      request->result.draft_tokens += step.draft_tokens;
      request->result.draft_accepted_tokens += step.draft_accepted_tokens;
      request->result.lookup_tokens += step.lookup_tokens;
      request->result.lookup_accepted_tokens += step.lookup_accepted_tokens;

      CheckPreviewResult(request, step);
      for (const auto& selection : step.selections) {
        if (!PublishDecodedSelection(request, selection)) {
          return;
        }
        if (PublicationStopped(request))
          break;
      }

      request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
              .count();
      LogDecodeProgress(request);
      if (request->stop_filter.stopped()) {
        CompleteSuccess(request,
                        TextGenerationBackend::FinishReason::kStopSequence);
        return;
      }
      if (!request->loop_stop && !step.stop)
        ResolveLoop(request);
      if (request->loop_stop) {
        CompleteSuccess(request,
                        TextGenerationBackend::FinishReason::kLoopDetected);
        return;
      }
      if (step.stop) {
        PublishTerminalLogprobs(request, step.terminal_logprobs);
        CompleteSuccess(request, TextGenerationBackend::FinishReason::kStop);
        return;
      }
      if (request->result.tokens.size() >= request->token_limit) {
        CompleteSuccess(request, TextGenerationBackend::FinishReason::kLength);
      }
    } catch (...) {
      const auto failure = std::current_exception();
      if (!CompleteIfStopped(request)) {
        CompleteFailure(request, failure);
      }
    }
  }

  bool PrepareFirstSnapshot(const std::shared_ptr<ScheduledRequest>& request) {
    if (request->result.tokens.empty() && !request->preview_stops) {
      const auto preview_start = Clock::now();
      const auto preview = request->runner_request.PreviewFirstToken();
      if (preview && !preview->stop) {
        if (!PublishSelection(request, *preview))
          return false;
        request->preview_token = preview->token;
      }
      if (preview && preview->stop)
        PublishTerminalLogprobs(request, preview->logprobs);
      request->preview_stops = preview && preview->stop;
      request->result.decode_ms += std::chrono::duration<double, std::milli>(
                                       Clock::now() - preview_start)
                                       .count();
      LogDecodeProgress(request);
    }
    if (request->stop_filter.stopped()) {
      CompleteSuccess(request,
                      TextGenerationBackend::FinishReason::kStopSequence);
      return false;
    }
    if (!request->runner_request.PreparePromptSnapshot())
      return false;
    if (request->preview_stops) {
      CompleteSuccess(request, TextGenerationBackend::FinishReason::kStop);
      return false;
    }
    return !CompleteIfStopped(request);
  }

  static void CheckPreviewResult(
      const std::shared_ptr<ScheduledRequest>& request,
      const TextDecodeStep& step) {
    if (request->preview_token &&
        (step.selections.empty() ||
         step.selections.front().token != *request->preview_token)) {
      throw std::runtime_error("first-token preview disagrees with decoding");
    }
  }

  bool PublishDecodedSelection(const std::shared_ptr<ScheduledRequest>& request,
                               const TextDecodeSelection& selection) {
    if (request->preview_token) {
      request->preview_token.reset();
      return true;
    }
    return PublishSelection(request, selection);
  }

  // Teacher-forced scoring runs as one work unit once at most
  // kScoringPromptTailTokens of the prompt remain; that unit feeds them with
  // the scored tokens. Any pending prompt capture finishes first, as before a
  // first decode step; the scored tail is never published.
  // Scoring requests ready together run as one work unit: the runner may
  // share passes between them (TextModelRunner::ScoreBatch). A request whose
  // prompt capture is still pending waits for a later unit.
  void StepScoreBatch(
      const std::vector<std::shared_ptr<ScheduledRequest>>& batch) {
    consecutive_active_prefill_chunks = 0;
    std::vector<std::shared_ptr<ScheduledRequest>> ready;
    for (const auto& request : batch) {
      try {
        if (CompleteIfStopped(request))
          continue;
        request->phase.store(TextRequestPhase::kDecoding,
                             std::memory_order_release);
        if (!request->runner_request.PreparePromptSnapshot() ||
            CompleteIfStopped(request))
          continue;
        ready.push_back(request);
      } catch (...) {
        const auto failure = std::current_exception();
        if (!CompleteIfStopped(request))
          CompleteFailure(request, failure);
      }
    }
    if (ready.empty())
      return;
    std::vector<TextRunnerPool::Request*> requests;
    std::vector<std::span<const TextRunnerToken>> tokens;
    for (const auto& request : ready) {
      requests.push_back(&request->runner_request);
      tokens.push_back(request->score_tokens);
    }
    std::vector<std::vector<sampling::TokenLogprobs>> scored;
    std::vector<std::exception_ptr> failures;
    const auto start = Clock::now();
    try {
      failures = runner_pool->ScoreBatch(requests, tokens, &scored);
    } catch (...) {
      failures.assign(ready.size(), std::current_exception());
      scored.assign(ready.size(), {});
    }
    const double ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    for (std::size_t i = 0; i < ready.size(); ++i) {
      const auto& request = ready[i];
      try {
        // Every request of the unit waited for all of it.
        request->result.decode_ms += ms;
        if (failures[i])
          std::rethrow_exception(failures[i]);
        if (CompleteIfStopped(request))
          continue;
        for (std::size_t index = 0; index < scored[i].size(); ++index) {
          RetainLogprobs(request, scored[i][index]);
          request->result.tokens.push_back(request->score_tokens[index]);
        }
        const auto ngram = request->runner_request.ngram_rows();
        request->result.ngram_rows = ngram.rows;
        request->result.ngram_dedup_rows = ngram.dedup_rows;
        request->result.ngram_cache_hits = ngram.cache_hits;
        request->result.ngram_disk_reads = ngram.disk_reads;
        // Keeps only the prompt checkpoint; the scored state is dropped.
        const auto retained = request->runner_request.Cancel();
        request->result.component_cache = retained.component_cache;
        request->result.cache_snapshot_bytes = retained.snapshot_bytes;
        request->result.cache_snapshot_ms = retained.snapshot_ms;
        request->result.finish_reason =
            TextGenerationBackend::FinishReason::kStop;
        request->result.completion_tokens = 0;
        LogDecodeProgress(request, true);
        RecordRequestMetrics(*counters, request->result);
        PublishTerminal(*counters, request);
      } catch (...) {
        const auto failure = std::current_exception();
        if (!CompleteIfStopped(request))
          CompleteFailure(request, failure);
      }
    }
  }

  // Takes the scoring requests in `decoding` that one scoring unit holds:
  // up to kScoringBatchRequests, and, when the runner shares passes, rows
  // (prompt rest and scored tokens) within its pack. A runner that shares
  // no passes scores one request per unit, between other requests' work.
  std::vector<std::shared_ptr<ScheduledRequest>> TakeScoring(
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding) const {
    std::vector<std::shared_ptr<ScheduledRequest>> taken;
    const std::size_t pack_rows = runner_pool->ScoringPackRows();
    std::size_t rows = 0;
    for (auto it = decoding.begin(); it != decoding.end();) {
      const auto& request = *it;
      if (request->score_tokens.empty() || IsTerminal(request)) {
        ++it;
        continue;
      }
      const auto request_rows =
          RemainingPrefill(request) + request->score_tokens.size() - 1;
      const bool fits =
          taken.empty() ||
          (pack_rows != 0 && taken.size() < kScoringBatchRequests &&
           rows + request_rows <= pack_rows);
      if (!fits) {
        ++it;
        continue;
      }
      rows += request_rows;
      taken.push_back(*it);
      it = decoding.erase(it);
    }
    return taken;
  }

  // Generators only (PopGenerator); scoring runs in StepScoreBatch.
  void StepDecodeBatch(
      const std::vector<std::shared_ptr<ScheduledRequest>>& requests) {
    if (requests.empty())
      return;
    const auto selected_plan = runner_pool->SelectDecodePlan(requests.size());
    if (capabilities.batched_multi_token_decode &&
        (capabilities.batched_multi_token_decode_max_width == 0 ||
         selected_plan.physical_width <=
             capabilities.batched_multi_token_decode_max_width)) {
      StepMultiTokenDecodeBatch(requests);
      return;
    }
    if (requests.size() == 1) {
      StepDecode(requests.front());
      return;
    }

    consecutive_active_prefill_chunks = 0;
    struct PreparedRequest {
      std::shared_ptr<ScheduledRequest> request;
      Clock::time_point decode_start;
    };
    std::vector<PreparedRequest> prepared;
    prepared.reserve(requests.size());
    for (const auto& request : requests) {
      try {
        const auto decode_start = PrepareDecode(request);
        if (decode_start.has_value()) {
          prepared.push_back({
              .request = request,
              .decode_start = *decode_start,
          });
        }
      } catch (...) {
        CompleteFailure(request, std::current_exception());
      }
    }
    if (prepared.empty()) {
      return;
    }
    if (device_lost.load(std::memory_order_acquire)) {
      for (const auto& item : prepared)
        CompleteFailure(item.request, device_lost_failure);
      return;
    }
    if (prepared.size() == 1) {
      try {
        prepared.front().request->runner_request.Advance();
        FinishAdvanced(prepared.front().request, prepared.front().decode_start);
      } catch (...) {
        CompleteFailure(prepared.front().request, std::current_exception());
      }
      return;
    }

    const auto plan = runner_pool->SelectDecodePlan(prepared.size());
    if (plan.kind != TextExecutionPlanKind::kBatched) {
      for (const auto& item : prepared) {
        if (CompleteIfStopped(item.request))
          continue;
        try {
          item.request->runner_request.Advance();
          FinishAdvanced(item.request, item.decode_start);
        } catch (...) {
          CompleteFailure(item.request, std::current_exception());
        }
      }
      return;
    }

    std::vector<TextRunnerPool::Request*> runner_requests;
    runner_requests.reserve(prepared.size());
    for (const auto& item : prepared) {
      runner_requests.push_back(&item.request->runner_request);
    }
    std::vector<std::exception_ptr> failures;
    try {
      failures = runner_pool->AdvanceBatch(runner_requests, plan);
    } catch (...) {
      // One failure for the whole batch: probe the device once for it.
      const auto failure = ClassifyFailure(std::current_exception());
      for (const auto& item : prepared) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failure, true);
      }
      return;
    }

    // Classify every failed lane before committing a successful peer: its
    // snapshot/commit may also touch the context that just failed.
    for (std::size_t i = 0; i < failures.size(); ++i) {
      auto& failure = failures[i];
      if (failure)
        failure = ClassifyFailure(prepared[i].request, std::move(failure));
      if (device_lost.load(std::memory_order_acquire)) {
        for (const auto& item : prepared)
          CompleteFailure(item.request, device_lost_failure);
        return;
      }
    }
    const std::string execution_plan =
        "batched-w" + std::to_string(plan.physical_width);
    for (std::size_t i = 0; i < prepared.size(); ++i) {
      const auto& item = prepared[i];
      if (failures[i]) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failures[i], true);
        continue;
      }
      item.request->result.physical_execution_width = std::max(
          item.request->result.physical_execution_width, plan.physical_width);
      item.request->result.execution_plan = execution_plan;
      FinishAdvanced(item.request, item.decode_start);
    }
  }

  void StepMultiTokenDecodeBatch(
      const std::vector<std::shared_ptr<ScheduledRequest>>& requests) {
    if (requests.size() == 1) {
      StepMultiTokenDecode(requests.front());
      return;
    }

    consecutive_active_prefill_chunks = 0;
    struct PreparedRequest {
      std::shared_ptr<ScheduledRequest> request;
      Clock::time_point decode_start;
      std::size_t remaining;
    };
    std::vector<PreparedRequest> prepared;
    prepared.reserve(requests.size());
    for (const auto& request : requests) {
      if (CompleteIfStopped(request)) {
        continue;
      }
      request->phase.store(TextRequestPhase::kDecoding,
                           std::memory_order_release);
      try {
        if (!PrepareFirstSnapshot(request))
          continue;
      } catch (...) {
        CompleteFailure(request, std::current_exception());
        continue;
      }
      prepared.push_back({
          .request = request,
          .decode_start = Clock::now(),
          .remaining = request->token_limit - request->result.tokens.size() +
                       (request->preview_token.has_value() ? 1 : 0),
      });
    }
    if (prepared.empty()) {
      return;
    }
    if (device_lost.load(std::memory_order_acquire)) {
      for (const auto& item : prepared)
        CompleteFailure(item.request, device_lost_failure);
      return;
    }
    if (prepared.size() == 1) {
      StepMultiTokenDecode(prepared.front().request);
      return;
    }

    const auto plan = runner_pool->SelectDecodePlan(prepared.size());
    if (plan.kind != TextExecutionPlanKind::kBatched) {
      for (const auto& item : prepared) {
        StepMultiTokenDecode(item.request);
      }
      return;
    }

    std::vector<TextRunnerPool::Request*> runner_requests;
    std::vector<std::size_t> max_tokens;
    runner_requests.reserve(prepared.size());
    max_tokens.reserve(prepared.size());
    for (const auto& item : prepared) {
      runner_requests.push_back(&item.request->runner_request);
      max_tokens.push_back(std::min(
          item.remaining, item.request->runner_request.ReservedDecodeTokens()));
    }

    std::vector<TextDecodeStep> steps;
    try {
      steps = runner_pool->DecodeBatch(runner_requests, max_tokens, plan);
    } catch (...) {
      // One failure for the whole batch: probe the device once for it.
      const auto failure = ClassifyFailure(std::current_exception());
      for (const auto& item : prepared) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failure, true);
      }
      return;
    }

    for (std::size_t index = 0; index < steps.size(); ++index) {
      auto& step = steps[index];
      if (step.failure)
        step.failure =
            ClassifyFailure(prepared[index].request, std::move(step.failure));
      if (device_lost.load(std::memory_order_acquire)) {
        for (const auto& item : prepared)
          CompleteFailure(item.request, device_lost_failure);
        return;
      }
    }
    for (std::size_t index = 0; index < prepared.size(); ++index) {
      const auto& item = prepared[index];
      if (CompleteIfStopped(item.request))
        continue;
      const auto& step = steps[index];
      if (step.failure) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, step.failure, true);
        continue;
      }
      if (step.execution_plan.physical_width >=
          item.request->result.physical_execution_width) {
        item.request->result.physical_execution_width =
            step.execution_plan.physical_width;
        item.request->result.execution_plan =
            step.execution_plan.kind == TextExecutionPlanKind::kBatched
                ? "batched-w" +
                      std::to_string(step.execution_plan.physical_width)
                : (runner_pool->capacity() == 1 ? "serial-c1"
                                                : "serial-fallback");
      }
      item.request->result.draft_rounds += step.draft_rounds;
      item.request->result.draft_tokens += step.draft_tokens;
      item.request->result.draft_accepted_tokens += step.draft_accepted_tokens;
      item.request->result.lookup_tokens += step.lookup_tokens;
      item.request->result.lookup_accepted_tokens +=
          step.lookup_accepted_tokens;

      bool published = true;
      try {
        CheckPreviewResult(item.request, step);
      } catch (...) {
        CompleteFailure(item.request, std::current_exception());
        continue;
      }
      for (const auto& selection : step.selections) {
        if (!PublishDecodedSelection(item.request, selection)) {
          published = false;
          break;
        }
        if (PublicationStopped(item.request))
          break;
      }
      // A failed publication already published the terminal result, which
      // its consumer may be reading: account only live requests.
      if (!published || IsTerminal(item.request)) {
        continue;
      }
      item.request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() -
                                                    item.decode_start)
              .count();
      LogDecodeProgress(item.request);
      try {
        if (!item.request->stop_filter.stopped() && !item.request->loop_stop &&
            !step.stop)
          ResolveLoop(item.request);
        if (item.request->stop_filter.stopped()) {
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kStopSequence);
        } else if (item.request->loop_stop) {
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kLoopDetected);
        } else if (step.stop) {
          PublishTerminalLogprobs(item.request, step.terminal_logprobs);
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kStop);
        } else if (item.request->result.tokens.size() >=
                   item.request->token_limit) {
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kLength);
        }
      } catch (...) {
        CompleteFailure(item.request, std::current_exception());
      }
    }
  }

  [[nodiscard]] static bool HasScoring(
      const std::deque<std::shared_ptr<ScheduledRequest>>& decoding) {
    return std::any_of(
        decoding.begin(), decoding.end(),
        [](const auto& request) { return !request->score_tokens.empty(); });
  }

  [[nodiscard]] static bool HasDueGenerator(
      const std::deque<std::shared_ptr<ScheduledRequest>>& decoding) {
    return std::any_of(
        decoding.begin(), decoding.end(), [](const auto& request) {
          return request->score_tokens.empty() && request->decode_due;
        });
  }

  // The first generating request, due if `require_due` and any is; at least
  // one must be queued.
  [[nodiscard]] static std::shared_ptr<ScheduledRequest> PopGenerator(
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      bool require_due) {
    for (const bool due : {require_due, false}) {
      for (auto it = decoding.begin(); it != decoding.end(); ++it) {
        if ((*it)->score_tokens.empty() && (!due || (*it)->decode_due)) {
          auto request = std::move(*it);
          decoding.erase(it);
          return request;
        }
      }
    }
    throw std::logic_error("no generating request to decode");
  }

  static void MarkAllDecodersDue(
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding) {
    for (const auto& request : decoding) {
      request->decode_due = true;
    }
  }

  void CancelRemaining(
      std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& waiting) noexcept {
    std::vector<std::shared_ptr<ScheduledRequest>> remaining_queued;
    {
      const std::lock_guard<std::mutex> lock(queue_mutex);
      remaining_queued.reserve(queued_count);
      for (auto& client : queued_clients) {
        output_budget->Dequeue(client.client_id, client.requests.size());
        std::move(client.requests.begin(), client.requests.end(),
                  std::back_inserter(remaining_queued));
      }
      queued_clients.clear();
      SetQueuedCountLocked(0);
    }
    for (const auto& request : remaining_queued) {
      CompleteCancelled(request);
    }
    for (const auto& request : prefilling) {
      CompleteCancelled(request);
    }
    for (const auto& request : decoding) {
      CompleteCancelled(request);
    }
    for (const auto& request : waiting) {
      CompleteCancelled(request);
    }
    prefilling.clear();
    decoding.clear();
    waiting.clear();
  }

  bool ProgressiveRows() const {
    const auto rows = runner_pool->runner().RowBlocks();
    return rows.block_rows != 0 &&
           (!rows.checkpoint_blocks_retained || rows.progressive_row_admission);
  }

  void RenewRows(std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
                 std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
                 std::deque<std::shared_ptr<ScheduledRequest>>& capturing,
                 std::deque<std::shared_ptr<ScheduledRequest>>& blocked) {
    if (!ProgressiveRows())
      return;
    for (auto it = blocked.begin(); it != blocked.end();) {
      if (CompleteIfStopped(*it))
        it = blocked.erase(it);
      else
        ++it;
    }
    auto guarantor = kv_guarantor.lock();
    if (!guarantor || IsTerminal(guarantor)) {
      kv_guarantor.reset();
      guarantor.reset();
      // Completed requests may still own an idle cached frontier. Growth
      // reclaims those rows before promoting the oldest eligible resident.
      std::vector<std::shared_ptr<ScheduledRequest>> residents;
      for (const auto* queue : {&prefilling, &decoding, &capturing, &blocked})
        residents.insert(residents.end(), queue->begin(), queue->end());
      std::ranges::sort(residents, {}, &ScheduledRequest::id);
      for (const auto& request : residents) {
        if (IsTerminal(request) || request->runner_request.SnapshotPending())
          continue;
        try {
          if (!runner_pool->TryGrowRows(
                  request->runner_request,
                  runner_pool->runner().Descriptor().max_context))
            continue;
          kv_guarantor = guarantor = request;
          Logger::Info("memory", "event=kv_guarantor request=" +
                                     std::to_string(request->id));
          break;
        } catch (...) {
          CompleteFailure(request, std::current_exception());
        }
      }
    }
    // Park only decoders; every prefill was admitted with its entire prompt.
    // Never release/reacquire their lease: RNG, preview and MTP state survive.
    for (std::size_t n = decoding.size(); n; --n) {
      auto request = std::move(decoding.front());
      decoding.pop_front();
      if (CompleteIfStopped(request))
        continue;
      const auto generated = request->result.tokens.size();
      bool ready = true;
      try {
        if (request != guarantor && generated < request->token_limit &&
            request->runner_request.ReservedDecodeTokens() < 256) {
          ready = guarantor &&
                  runner_pool->TryGrowRows(
                      request->runner_request,
                      generated + std::min(kKvDecodeWindow,
                                           request->token_limit - generated));
        }
      } catch (...) {
        CompleteFailure(request, std::current_exception());
        continue;
      }
      if (ready)
        decoding.push_back(std::move(request));
      else {
        Logger::Info("memory",
                     "event=kv_wait request=" + std::to_string(request->id));
        blocked.push_back(std::move(request));
      }
    }
    for (auto it = blocked.begin(); it != blocked.end();) {
      const auto& request = *it;
      bool ready = request == guarantor;
      try {
        const auto generated = request->result.tokens.size();
        ready = ready ||
                (guarantor &&
                 runner_pool->TryGrowRows(
                     request->runner_request,
                     generated + std::min(kKvDecodeWindow,
                                          request->token_limit - generated)));
      } catch (...) {
        CompleteFailure(request, std::current_exception());
        it = blocked.erase(it);
        continue;
      }
      if (ready) {
        request->decode_due = true;
        Logger::Info("memory",
                     "event=kv_resume request=" + std::to_string(request->id));
        decoding.push_back(request);
        it = blocked.erase(it);
      } else
        ++it;
    }
  }

  void Run(const std::stop_token& stop_token) noexcept {
    std::deque<std::shared_ptr<ScheduledRequest>> prefilling;
    std::deque<std::shared_ptr<ScheduledRequest>> decoding;
    std::deque<std::shared_ptr<ScheduledRequest>> capturing;
    std::deque<std::shared_ptr<ScheduledRequest>> kv_waiting;
    // Cold requests waiting for a resident prefill of their shared prefix.
    std::deque<std::shared_ptr<ScheduledRequest>> waiting;
    // Sessions idle for the write-back delay are written to disk while others
    // run; one clock read per loop, the write-back itself a few times a delay.
    auto write_back_check = Clock::now();
    while (!stop_token.stop_requested()) {
      if (device_lost.load(std::memory_order_acquire))
        break;
      loop_working.store(true, std::memory_order_relaxed);
      RunBetweenStepsTasks();
      ProcessQueuedCancellations();
      if (const auto now = Clock::now(); now >= write_back_check) {
        (void)runner_pool->WriteBackIdle(
            scheduler_policy.idle_write_back_delay);
        write_back_check = now + scheduler_policy.idle_write_back_delay / 4;
      }

      for (std::size_t count = capturing.size(); count != 0; --count) {
        auto request = std::move(capturing.front());
        capturing.pop_front();
        if (request->runner_request.SnapshotPending()) {
          capturing.push_back(std::move(request));
          continue;
        }
        progress.fetch_add(1, std::memory_order_relaxed);
        if (!CompleteIfStopped(request)) {
          if (DecodeReady(request)) {
            // Its capture already waited through peer prefill. Resume it
            // before another bounded chunk, as for any due decoder, and with
            // the resident decoders so it shares their step.
            decoding.push_back(std::move(request));
            MarkAllDecodersDue(decoding);
          } else {
            // A ready capture has already waited through its peer's turn.
            // Preserve older waiters, but resume before the last peer repeats.
            auto next = prefilling.end();
            if (!prefilling.empty() &&
                prefilling.back()->id == last_prefill_request_id) {
              --next;
            }
            prefilling.insert(next, std::move(request));
          }
        }
      }
      RenewRows(prefilling, decoding, capturing, kv_waiting);
      // A retiring guarantor's asynchronous cache write must finish before
      // more borrowers are admitted. Its existing peers retain their leases.
      const bool one_before_admission = prefilling.size() == 1;
      const auto guarantor = kv_guarantor.lock();
      if (!ProgressiveRows() ||
          (prefilling.empty() && decoding.empty() && capturing.empty() &&
           kv_waiting.empty()) ||
          (guarantor && !IsTerminal(guarantor)))
        Admit(prefilling, decoding, capturing, waiting, stop_token,
              kv_waiting.size());
      if (device_lost.load(std::memory_order_acquire))
        break;
      if (prefilling.empty() && decoding.empty()) {
        // Low-priority work (RunWhenIdle) runs only here, with no request
        // admitted, capturing or queued: one task, then admission again.
        const bool idle =
            capturing.empty() && waiting.empty() && kv_waiting.empty();
        if (idle && RunIdleTask())
          continue;
        std::unique_lock<std::mutex> lock(queue_mutex);
        const auto wake = [&] {
          return stop_token.stop_requested() || stopping ||
                 !between_steps.empty() ||
                 (idle && !idle_tasks.empty() && queued_count == 0) ||
                 (queued_count != 0 &&
                  capturing.size() + waiting.size() + kv_waiting.size() <
                      runner_pool->capacity());
        };
        if (capturing.empty() && waiting.empty() && kv_waiting.empty()) {
          // Only the idle wait has a timer. Arrival interrupts it immediately;
          // active work units add one clock read per loop (idle write-back)
          // and no device polling.
          // Once the idle period reaches the write-back delay, idle
          // sessions' live frontiers go to the disk cache once; device
          // probes keep their own interval before and after.
          auto write_back_at =
              Clock::now() + scheduler_policy.idle_write_back_delay;
          bool written_back = false;
          // Idle: the runner returns memory only running work holds (wide
          // prefill scratch) on going idle and at each idle timer, since
          // another process may need it (upstream #1274).
          const auto runner_idle = [&] {
            lock.unlock();
            try {
              runner_pool->runner().Idle();
            } catch (...) {
              // Keeping that memory until the next request is still correct.
            }
            lock.lock();
          };
          if (!wake())
            runner_idle();
          while (!wake()) {
            loop_working.store(false, std::memory_order_relaxed);
            auto timeout = scheduler_policy.device_probe_interval;
            if (!written_back)
              timeout = std::min(timeout,
                                 std::max(std::chrono::ceil<decltype(timeout)>(
                                              write_back_at - Clock::now()),
                                          decltype(timeout)::zero()));
            const bool woken = queue_condition.wait_for(lock, timeout, wake);
            progress.fetch_add(1, std::memory_order_relaxed);
            loop_working.store(true, std::memory_order_relaxed);
            if (woken)
              break;
            // This wait has no admitted requests. Take the idle decision
            // under the submit lock, then do maintenance without holding it.
            // New submissions wait for the next admission on this thread.
            const bool release_idle = queued_count == 0;
            lock.unlock();
            if (release_idle) {
              try {
                (void)runner_pool->ReleaseIdleRewinds(
                    std::max(scheduler_policy.idle_rewind_release_delay,
                             scheduler_policy.idle_write_back_delay));
              } catch (const std::exception& error) {
                Logger::Info("cache",
                             std::string("event=rewind_release_failed error=") +
                                 error.what());
              }
            }
            if (!written_back && Clock::now() >= write_back_at) {
              (void)runner_pool->WriteBackIdle(
                  scheduler_policy.idle_write_back_delay);
              // A frontier waiting on its own pending write is tried again.
              written_back = !runner_pool->WriteBackDeferred();
              write_back_at =
                  Clock::now() + scheduler_policy.idle_write_back_delay / 4;
              lock.lock();
              continue;
            }
            try {
              if (runner_pool->runner().PollDevice() ==
                  TextModelRunner::DeviceProbeStatus::kLost)
                MarkDeviceLost("idle device probe failed");
            } catch (...) {
              // An inconclusive probe must not kill a usable model.
            }
            lock.lock();
            if (device_lost.load(std::memory_order_acquire))
              break;
            if (!wake())
              runner_idle();
          }
        } else
          queue_condition.wait_for(lock, std::chrono::milliseconds(1), wake);
        continue;
      }

      progress.fetch_add(1, std::memory_order_relaxed);
      // Due generating decoders run before more prefill. Scoring requests
      // instead take turns with prefill chunks (last_turn_scoring), so a
      // stream of scoring arrivals cannot hold a prompt back, nor the
      // reverse; with nothing prefilling, scoring units run back to back.
      const bool due_generator = HasDueGenerator(decoding);
      const bool prefill_turn = !HasScoring(decoding) || last_turn_scoring;
      const std::size_t resident_count = prefilling.size() + decoding.size();
      const bool preparing_multi_token_batch =
          capabilities.multi_token_decode && resident_count > 1 &&
          !prefilling.empty() &&
          runner_pool->SelectDecodePlan(resident_count).kind ==
              TextExecutionPlanKind::kBatched;
      // Give simultaneous new requests one bounded chunk to form their first
      // batch. Once decoding starts, every due decoder runs before more
      // prefill.
      const auto next_prefill =
          prefilling.empty() ? prefilling.end()
                             : SelectPrefill(prefilling, one_before_admission &&
                                                             decoding.empty());
      const bool assemble_initial_batch =
          preparing_multi_token_batch &&
          consecutive_active_prefill_chunks == 0 &&
          RemainingPrefill(*next_prefill) <=
              prefill_policy.decode_active_tokens &&
          std::all_of(decoding.begin(), decoding.end(),
                      [](const auto& request) {
                        return request->result.tokens.empty();
                      });
      if ((prefilling.empty() && !HasScoring(decoding)) || decoding.empty())
        decode_time_credit_ms = 0.0;
      if (!prefilling.empty() && !decoding.empty() &&
          ((!due_generator && prefill_turn) || assemble_initial_batch)) {
        last_turn_scoring = false;
        const auto prefill_start = Clock::now();
        auto request = StepSelectedPrefill(prefilling, next_prefill, true,
                                           capturing, true);
        // Share device time, not turns: a bounded chunk deep in a long
        // prompt can take hundreds of milliseconds while one decode round
        // takes tens, so decoders keep running until they have used as much
        // time as the chunk did (one capped chunk at most, never carried
        // further). A long prompt then prefills at about half speed while
        // anything decodes. Shorter chunks keep strict alternation.
        const std::chrono::duration<double, std::milli> prefill_time =
            Clock::now() - prefill_start;
        const auto share_min = prefill_policy.decode_time_share_min;
        decode_time_credit_ms =
            share_min.count() > 0 && prefill_time >= share_min
                ? std::min(prefill_time.count(),
                           std::chrono::duration<double, std::milli>(
                               prefill_policy.decode_time_share_max)
                               .count())
                : 0.0;
        decode_credit_earner = request->id;
        if (!IsTerminal(request)) {
          if (!request->runner_request) {
            // Readmitted (Readmit): back to the front of admission.
            waiting.push_front(std::move(request));
          } else if (CapturePending(request, CaptureSettleDeadline())) {
            capturing.push_back(std::move(request));
          } else if (DecodeReady(request)) {
            decoding.push_back(std::move(request));
          } else {
            prefilling.push_back(std::move(request));
          }
        }
        MarkAllDecodersDue(decoding);
        continue;
      }

      // A scoring unit takes turns with generating decoders as a prefill
      // chunk does: it runs when no generator is due, or once their time
      // credit from the previous unit is spent; a long unit then buys them as
      // much decode time (decode_time_share_min/max). Its remaining peers
      // wait for the next turn, so prompts keep their turns as well.
      if (HasScoring(decoding) &&
          (!HasDueGenerator(decoding) ||
           (decode_time_credit_ms <= 0.0 && !last_unit_scoring))) {
        const auto scoring_start = Clock::now();
        auto batch = TakeScoring(decoding);
        StepScoreBatch(batch);
        const std::chrono::duration<double, std::milli> scoring_time =
            Clock::now() - scoring_start;
        const auto share_min = prefill_policy.decode_time_share_min;
        decode_time_credit_ms =
            share_min.count() > 0 && scoring_time >= share_min
                ? std::min(scoring_time.count(),
                           std::chrono::duration<double, std::milli>(
                               prefill_policy.decode_time_share_max)
                               .count())
                : 0.0;
        decode_credit_earner =
            std::numeric_limits<decltype(ScheduledRequest::id)>::max();
        last_unit_scoring = true;
        last_turn_scoring = true;
        const auto settle = CaptureSettleDeadline();
        for (auto& request : batch) {
          if (!IsTerminal(request)) {
            if (CapturePending(request, settle))
              capturing.push_back(std::move(request));
            else
              decoding.push_back(std::move(request));
          }
        }
        for (const auto& request : decoding)
          request->decode_due = request->score_tokens.empty();
        continue;
      }

      if (!decoding.empty()) {
        last_unit_scoring = false;
        // Only generating requests decode; scoring ones wait for a unit.
        const bool due_generator = HasDueGenerator(decoding);
        const std::size_t candidate_count =
            static_cast<std::size_t>(std::count_if(
                decoding.begin(), decoding.end(), [&](const auto& request) {
                  return request->score_tokens.empty() &&
                         (!due_generator || request->decode_due);
                }));
        const auto plan = runner_pool->SelectDecodePlan(candidate_count);
        const std::size_t batch_size =
            plan.kind == TextExecutionPlanKind::kBatched
                ? std::min(candidate_count, plan.physical_width)
                : 1;
        std::vector<std::shared_ptr<ScheduledRequest>> batch;
        batch.reserve(batch_size);
        for (std::size_t index = 0; index < batch_size; ++index) {
          auto request = PopGenerator(decoding, due_generator);
          request->decode_due = false;
          batch.push_back(std::move(request));
        }
        std::size_t queued = 0;
        {
          const std::lock_guard<std::mutex> lock(queue_mutex);
          queued = queued_count;
        }
        resident_requests = batch.size() + decoding.size() + prefilling.size() +
                            capturing.size() + waiting.size() +
                            kv_waiting.size() + queued;
        const auto decode_start = Clock::now();
        StepDecodeBatch(batch);
        decode_time_credit_ms -= std::chrono::duration<double, std::milli>(
                                     Clock::now() - decode_start)
                                     .count();
        const auto settle = CaptureSettleDeadline();
        for (auto& request : batch) {
          if (!IsTerminal(request)) {
            if (CapturePending(request, settle))
              capturing.push_back(std::move(request));
            else
              decoding.push_back(std::move(request));
          }
        }
        // Decoders still owed time against the last prefill chunk stay due,
        // so they run again before the prompt takes its next chunk. Another
        // short prompt waiting for its priority turn ends the credit.
        const bool short_waiting = std::any_of(
            prefilling.begin(), prefilling.end(), [&](const auto& peer) {
              return peer->id != decode_credit_earner && ShortPrefill(peer);
            });
        if (decode_time_credit_ms > 0.0 &&
            (!prefilling.empty() || HasScoring(decoding)) && !short_waiting)
          MarkAllDecodersDue(decoding);
        else
          decode_time_credit_ms = 0.0;
        continue;
      }

      auto request = StepSelectedPrefill(
          prefilling, next_prefill, false, capturing,
          !decoding.empty() || !waiting.empty() || !kv_waiting.empty());
      if (!IsTerminal(request)) {
        if (!request->runner_request) {
          // Readmitted (Readmit): back to the front of admission.
          waiting.push_front(std::move(request));
        } else if (CapturePending(request, CaptureSettleDeadline())) {
          capturing.push_back(std::move(request));
        } else if (DecodeReady(request)) {
          request->decode_due = true;
          decoding.push_back(std::move(request));
        } else {
          prefilling.push_back(std::move(request));
        }
      }
    }
    for (auto& request : kv_waiting)
      decoding.push_back(std::move(request));
    for (auto& request : capturing)
      decoding.push_back(std::move(request));
    CancelRemaining(prefilling, decoding, waiting);
    // Tasks still waiting fail: no step follows.
    std::deque<BetweenStepsTask> abandoned;
    {
      const std::lock_guard<std::mutex> lock(queue_mutex);
      between_steps_closed = true;
      abandoned.swap(between_steps);
      for (auto& task : idle_tasks)
        abandoned.push_back(std::move(task));
      idle_tasks.clear();
    }
    for (auto& task : abandoned)
      task.done.set_exception(std::make_exception_ptr(std::runtime_error(
          "text generation scheduler stopped before the task ran")));
  }

  /// Runs the tasks RunBetweenSteps queued, on the scheduler thread with no
  /// pass in flight.
  void RunBetweenStepsTasks() {
    std::deque<BetweenStepsTask> tasks;
    {
      const std::lock_guard<std::mutex> lock(queue_mutex);
      if (between_steps.empty())
        return;
      tasks.swap(between_steps);
    }
    for (auto& task : tasks) {
      try {
        task.run();
        task.done.set_value();
      } catch (...) {
        task.done.set_exception(std::current_exception());
      }
    }
  }

  /// Runs the oldest RunWhenIdle task when no request is queued; the
  /// caller has checked that none is admitted. False when none ran.
  bool RunIdleTask() {
    BetweenStepsTask task;
    {
      const std::lock_guard<std::mutex> lock(queue_mutex);
      if (idle_tasks.empty() || queued_count != 0)
        return false;
      task = std::move(idle_tasks.front());
      idle_tasks.pop_front();
    }
    // A pass (up to a full prefill chunk) counts as progress before and
    // after, like a work unit.
    progress.fetch_add(1, std::memory_order_relaxed);
    try {
      task.run();
      task.done.set_value();
    } catch (...) {
      task.done.set_exception(std::current_exception());
    }
    progress.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  std::weak_ptr<ScheduledRequest> kv_guarantor;
  const std::shared_ptr<GenerationCounters> counters;
  std::shared_ptr<TextRunnerPool> runner_pool;
  TextPrefillPolicy prefill_policy;
  TextSchedulerPolicy scheduler_policy;
  detail::PublicationWaitEstimate publication_prefill;
  std::shared_ptr<TextServerBudget> output_budget;
  std::shared_ptr<SessionTable> sessions;
  TextRunnerCapabilities capabilities;
  /// Runner-specific tags are resolved once, even for logging without a budget.
  std::optional<LoopMarkers> loop_markers;
  bool reasoning_ends_warned{false};
  mutable std::mutex queue_mutex;
  std::condition_variable queue_condition;
  std::deque<PendingClient> queued_clients;
  std::size_t queued_count{0};
  bool stopping{false};
  struct BetweenStepsTask {
    std::function<void()> run;
    std::promise<void> done;
  };
  /// RunBetweenSteps tasks (queue_mutex); closed once the loop has ended.
  std::deque<BetweenStepsTask> between_steps;
  /// RunWhenIdle tasks (queue_mutex), closed with between_steps.
  std::deque<BetweenStepsTask> idle_tasks;
  bool between_steps_closed{false};
  std::atomic<bool> device_lost{false};
  const std::exception_ptr device_lost_failure =
      std::make_exception_ptr(TextGenerationError(
          TextGenerationErrorCode::kDeviceLost, kDeviceLostMessage));
  std::vector<std::shared_ptr<ScheduledRequest>> device_lost_requests;
  std::size_t consecutive_active_prefill_chunks{0};
  /// Device time decoders may still use before the next active-decode
  /// prefill chunk: set to that chunk's wall time, spent by decode rounds.
  double decode_time_credit_ms{0.0};
  /// The last decode-side work unit scored (StepScoreBatch).
  bool last_unit_scoring{false};
  /// Of scoring units and prefill chunks beside decoders, the last turn was
  /// a scoring unit.
  bool last_turn_scoring{false};
  /// Id of the prefill whose chunk set the credit.
  decltype(ScheduledRequest::id) decode_credit_earner{};
  /// Prefill tokens that short peers ran out of turn since the long front of
  /// the prefill queue last stepped.
  std::size_t short_priority_bypassed_tokens{0};
  /// Requests held while the current decode step runs, the stepped ones
  /// included: queued, waiting for admission or rows, prefilling, capturing
  /// or decoding. Every serial multi-token step passes it to the runner.
  std::size_t resident_requests{1};
  std::uint64_t last_prefill_request_id{0};
  std::atomic<std::uint64_t> next_request_id{1};
  // Written by the scheduler thread and read by the stall monitor. `progress`
  // advances when a request is admitted, a work unit starts, a pending
  // capture completes or an idle wait returns; `loop_working` is false only
  // inside that idle wait. A loop that only polls a capture which never
  // completes makes no progress.
  std::atomic<std::uint64_t> progress{0};
  std::atomic<bool> loop_working{false};
  std::jthread worker;
  std::jthread stall_monitor;
};

TextGenerationScheduler::Request::Request() = default;

TextGenerationScheduler::Request::Request(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TextGenerationScheduler::Request::~Request() {
  Cancel();
}

TextGenerationScheduler::Request::Request(Request&&) noexcept = default;

TextGenerationScheduler::Request& TextGenerationScheduler::Request::operator=(
    Request&& other) noexcept {
  if (this != &other) {
    Cancel();
    impl_ = std::move(other.impl_);
  }
  return *this;
}

TextGenerationScheduler::Request::operator bool() const noexcept {
  return impl_ != nullptr && impl_->request != nullptr;
}

std::uint64_t TextGenerationScheduler::Request::id() const noexcept {
  return *this ? impl_->request->id : 0;
}

TextRequestPhase TextGenerationScheduler::Request::phase() const noexcept {
  return *this ? impl_->request->phase.load(std::memory_order_acquire)
               : TextRequestPhase::kTerminal;
}

#ifdef GUFO_CACHE_TESTING
bool SnapshotPendingForTesting(
    const TextGenerationScheduler::Request& request) {
  return request && request.impl_->request->runner_request.SnapshotPending();
}
#endif

TextGenerationScheduler::Result TextGenerationScheduler::Request::Wait(
    const TokenCallback& on_token, const ProgressCallback& on_progress,
    const StartCallback& on_start) {
  if (!*this) {
    throw std::logic_error("text scheduler request is empty");
  }
  if (impl_->waited) {
    throw std::logic_error("text scheduler request was already consumed");
  }
  impl_->waited = true;

  bool deliver_pieces = true;
  // Only streams with a start consumer use the queue deadline.
  bool started = !on_start || !impl_->request->publish_token_pieces;
  bool consumer_cancelled = false;
  std::exception_ptr callback_failure;
  Result result;
  std::exception_ptr scheduler_failure;

  while (true) {
    OutputPiece piece;
    std::optional<TextGenerationBackend::PromptProgress> progress;
    bool start = false;
    bool has_piece = false;
    bool terminal = false;
    {
      std::unique_lock<std::mutex> lock(impl_->request->output_mutex);
      const auto ready = [&] {
        return impl_->request->terminal ||
               (!started && impl_->request->admitted) ||
               impl_->request->pending_progress.has_value() ||
               !impl_->request->output_pieces.empty();
      };
      if (started) {
        impl_->request->output_condition.wait(lock, ready);
      } else {
        // A request still queued at the deadline also starts, so transport
        // keepalives can run while it waits.
        const bool woke = impl_->request->output_condition.wait_until(
            lock, impl_->request->stream_start_deadline, ready);
        // Admission precedes this request's progress and output, even when
        // it also failed before the consumer woke.
        start = !woke || impl_->request->admitted;
      }
      if (start) {
        // Delivered below, before any progress or output.
      } else if (impl_->request->pending_progress.has_value()) {
        progress = std::exchange(impl_->request->pending_progress, {});
      } else if (!impl_->request->output_pieces.empty()) {
        has_piece = true;
        const std::size_t piece_bytes =
            QueuedPieceCost(impl_->request->output_pieces.front());
        piece = std::move(impl_->request->output_pieces.front());
        impl_->request->output_pieces.pop_front();
        impl_->request->buffered_output_bytes -= piece_bytes;
        impl_->request->output_budget->Release(piece_bytes);
      } else if (impl_->request->terminal) {
        result = impl_->request->result;
        scheduler_failure = impl_->request->failure;
        terminal = true;
      }
    }

    const auto deliver = [&](const auto& callback, const auto& value) {
      try {
        if (!callback(value)) {
          consumer_cancelled = true;
          deliver_pieces = false;
          Cancel();
        }
      } catch (...) {
        callback_failure = std::current_exception();
        deliver_pieces = false;
        Cancel();
      }
    };
    if (start) {
      started = true;
      if (deliver_pieces)
        deliver([&](bool) { return on_start(); }, true);
      continue;
    }
    if (progress.has_value() && deliver_pieces && on_progress) {
      deliver(on_progress, *progress);
    }
    if (has_piece && deliver_pieces && on_token) {
      deliver(on_token, TokenPiece(piece.text, piece.logprobs ? &*piece.logprobs
                                                              : nullptr));
    }
    if (terminal) {
      break;
    }
  }

  if (consumer_cancelled) {
    result.cancelled = true;
    result.finish_reason = TextGenerationBackend::FinishReason::kCancelled;
  }
  if (impl_->trace.has_value()) {
    WriteGenerationTrace(
        *std::exchange(impl_->trace, std::nullopt), result,
        callback_failure != nullptr ? callback_failure : scheduler_failure);
  }
  if (callback_failure != nullptr) {
    std::rethrow_exception(callback_failure);
  }
  if (scheduler_failure != nullptr) {
    std::rethrow_exception(scheduler_failure);
  }
  return result;
}

void TextGenerationScheduler::Request::Cancel() noexcept {
  if (*this && !IsTerminal(impl_->request)) {
    impl_->request->cancellation_requested.store(true,
                                                 std::memory_order_release);
  }
}

TextGenerationScheduler::TextGenerationScheduler(
    std::shared_ptr<TextRunnerPool> runner_pool,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    std::shared_ptr<GenerationCounters> counters)
    : impl_(std::make_unique<Impl>(std::move(runner_pool), prefill_policy,
                                   scheduler_policy, std::move(counters))) {}

TextGenerationScheduler::~TextGenerationScheduler() = default;

void TextGenerationScheduler::RunBetweenSteps(std::function<void()> task) {
  std::future<void> done;
  {
    const std::lock_guard<std::mutex> lock(impl_->queue_mutex);
    if (impl_->stopping || impl_->between_steps_closed ||
        impl_->device_lost.load(std::memory_order_acquire))
      throw std::runtime_error("text generation scheduler is not running");
    Impl::BetweenStepsTask entry{std::move(task), {}};
    done = entry.done.get_future();
    impl_->between_steps.push_back(std::move(entry));
  }
  impl_->queue_condition.notify_all();
  done.get();
}

std::future<void> TextGenerationScheduler::RunWhenIdle(
    std::function<void()> task) {
  std::future<void> done;
  {
    const std::lock_guard<std::mutex> lock(impl_->queue_mutex);
    if (impl_->stopping || impl_->between_steps_closed ||
        impl_->device_lost.load(std::memory_order_acquire))
      throw std::runtime_error("text generation scheduler is not running");
    Impl::BetweenStepsTask entry{std::move(task), {}};
    done = entry.done.get_future();
    impl_->idle_tasks.push_back(std::move(entry));
  }
  impl_->queue_condition.notify_all();
  return done;
}

const TextModelRunner& TextGenerationScheduler::runner() const noexcept {
  return impl_->runner_pool->runner();
}

std::size_t TextGenerationScheduler::capacity() const noexcept {
  return impl_->runner_pool->capacity();
}

bool TextGenerationScheduler::device_lost() const noexcept {
  return impl_->device_lost.load(std::memory_order_acquire);
}

std::vector<TextGenerationScheduler::SessionState>
TextGenerationScheduler::SessionStates() const {
  return impl_->SessionSnapshot();
}

std::size_t TextGenerationScheduler::buffered_output_bytes() const noexcept {
  return impl_->output_budget->buffered_bytes.load(std::memory_order_relaxed);
}

std::size_t TextGenerationScheduler::max_buffered_output_bytes()
    const noexcept {
  return impl_->output_budget->max_buffered_bytes.load(
      std::memory_order_relaxed);
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool publish_token_pieces) {
  return Submit(std::move(prompt), max_tokens, sampling, is_cancelled,
                publish_token_pieces, RequestMetadata{});
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool publish_token_pieces,
    RequestMetadata metadata) {
  if (prompt.empty()) {
    throw std::invalid_argument("text scheduler prompt must not be empty");
  }
  // A client replays the previous answer as text, and the next prompt's
  // tokenization of it need not match the sampled tokens (upstream #1154).
  // Comparing that text needs exact per-token decoding, and a prompt context
  // must allow the rewrite (#1427). Scoring keeps the prompt exactly as
  // prepared.
  if (metadata.cache_prompt && metadata.align_live_frontier &&
      AllowsFrontierAlignment(metadata.prompt_context.get()) &&
      metadata.score_tokens.empty() &&
      impl_->capabilities.incremental_text_is_exact)
    (void)impl_->runner_pool->AlignToLiveFrontier(
        prompt, metadata.cache_prefix_tokens, metadata.system_prefix_tokens,
        metadata.chat_template);
  const auto context = impl_->runner_pool->runner().Descriptor().max_context;
  if (prompt.size() >= context) {
    throw RequestTooLarge("prompt has " + std::to_string(prompt.size()) +
                          " tokens but the context is " +
                          std::to_string(context) +
                          "; increase --context or shorten the conversation");
  }
  const std::size_t available = context - prompt.size();
  const bool scoring = !metadata.score_tokens.empty();
  if (scoring) {
    // The last scored token is not written.
    if (metadata.score_tokens.size() - 1 > available)
      throw RequestTooLarge("prompt and scored tokens exceed the context of " +
                            std::to_string(context) + " tokens");
    if (publish_token_pieces || !metadata.stop_sequences.empty() ||
        metadata.return_progress)
      throw std::invalid_argument(
          "scoring does not stream and takes no stop sequences");
    metadata.cache_persist = false;
  }
  sampling.Validate();
  ValidateStopSequences(metadata.stop_sequences);
  if (!metadata.stop_sequences.empty() &&
      !impl_->capabilities.incremental_text_is_exact)
    throw std::invalid_argument(
        "stop sequences require exact incremental token decoding");

  auto request = std::make_shared<ScheduledRequest>();
  request->stop_filter = StopSequenceFilter(std::move(metadata.stop_sequences),
                                            metadata.stop_prefix);
  request->id = impl_->next_request_id.fetch_add(1, std::memory_order_relaxed);
  request->client_id =
      metadata.client_id.empty() ? "anonymous" : std::move(metadata.client_id);
  request->result.prompt_tokens = prompt.size();
  request->result.token_metrics_recorded = true;
  request->result.client_id = request->client_id;
  request->result.configured_active_prefill_tokens =
      impl_->prefill_policy.decode_active_tokens;
  request->result.requested_logical_concurrency =
      impl_->runner_pool->capacity();
  request->result.execution_plan =
      impl_->runner_pool->capacity() == 1 ? "serial-c1" : "serial-fallback";
  request->prompt = std::move(prompt);
  request->prompt_context = std::move(metadata.prompt_context);
  request->cache_prompt = metadata.cache_prompt;
  request->cache_persist = metadata.cache_persist;
  request->cache_prefix_tokens = metadata.cache_prefix_tokens;
  request->system_prefix_tokens = metadata.system_prefix_tokens;
  request->stop_at_eos = metadata.stop_at_eos;
  request->initial_phase = metadata.initial_phase;
  request->token_limit = scoring          ? metadata.score_tokens.size()
                         : max_tokens > 0 ? std::min(max_tokens, available)
                                          : available;
  request->score_tokens = std::move(metadata.score_tokens);
  request->sampling = sampling;
  request->external_cancellation = is_cancelled;
  request->publish_token_pieces = publish_token_pieces;
  request->publish_prompt_progress =
      publish_token_pieces && metadata.return_progress;
  request->request_start = metadata.request_start;
  request->stream_start_deadline =
      request->request_start + impl_->scheduler_policy.stream_start_delay;
  request->deadline = metadata.deadline;
  if (!request->deadline.has_value() &&
      impl_->scheduler_policy.request_timeout.count() > 0) {
    request->deadline =
        request->request_start + impl_->scheduler_policy.request_timeout;
  }
  request->max_output_bytes =
      impl_->scheduler_policy.max_output_bytes_per_request;
  request->max_buffered_output_bytes =
      impl_->scheduler_policy.max_buffered_output_bytes_per_request;
  request->output_budget = impl_->output_budget;
  request->sessions = impl_->sessions;

  // Decoded before the enqueue below hands the prompt to the scheduler thread.
  std::optional<GenerationTrace> trace;
  if (Trace::Enabled()) {
    trace = StartGenerationTrace(*request, impl_->runner_pool->runner());
  }

  // A refusal is reported and thrown after the lock below is released.
  // Admission-line inputs are snapshotted under the queue mutex and the
  // messages are assembled after the unlock: the timestamp and stderr write
  // behind Logger::Debug must not serialize every other Submit() behind this
  // one. The counters are the only mutable state read; `client_id`, the
  // limits and the submit depths written below are never rewritten by the
  // worker thread, and the refused request was never enqueued, so nothing
  // else can observe them in between.
  bool refused = false;
  TextGenerationErrorCode refusal_code = TextGenerationErrorCode::kQueueFull;
  std::string refusal_message;
  std::string_view refusal_reason;  // empty when the request was admitted
  std::size_t decision_queued = 0;
  std::size_t decision_client_queued = 0;
  // Snapshot for the admission log: once the block below unlocks, the
  // scheduler thread owns the request and moves `prompt` out of it, so any
  // later read of the vector would race even though the shared_ptr survives.
  std::size_t admitted_prompt_tokens = 0;
  {
    const std::lock_guard<std::mutex> lock(impl_->queue_mutex);
    if (impl_->stopping) {
      throw TextGenerationError(TextGenerationErrorCode::kSchedulerStopping,
                                "text generation scheduler is stopping");
    }
    if (impl_->device_lost.load(std::memory_order_acquire)) {
      throw TextGenerationError(TextGenerationErrorCode::kDeviceLost,
                                kDeviceLostMessage);
    }
    auto& budget = *impl_->output_budget;
    const std::lock_guard budget_lock(budget.queue_mutex);
    const auto used = budget.clients.find(request->client_id);
    if (budget.pending >= impl_->scheduler_policy.max_pending_requests) {
      refused = true;
      refusal_code = TextGenerationErrorCode::kQueueFull;
      refusal_message = "text generation pending queue is full";
      refusal_reason = "queue_full";
      decision_queued = budget.pending;
    } else {
      if (used != budget.clients.end() &&
          used->second >=
              impl_->scheduler_policy.max_pending_requests_per_client) {
        refused = true;
        refusal_code = TextGenerationErrorCode::kClientQueueFull;
        refusal_message = "text generation client pending queue is full";
        refusal_reason = "client_quota";
        decision_queued = budget.pending;
        decision_client_queued = used->second;
      } else {
        auto client = std::find_if(
            impl_->queued_clients.begin(), impl_->queued_clients.end(),
            [&](const PendingClient& pending) {
              return pending.client_id == request->client_id;
            });
        auto [quota, inserted] =
            budget.clients.try_emplace(request->client_id, 0);
        try {
          if (client == impl_->queued_clients.end())
            impl_->queued_clients.push_back({request->client_id, {request}});
          else
            client->requests.push_back(request);
        } catch (...) {
          if (inserted)
            budget.clients.erase(quota);
          throw;
        }
        decision_queued = ++budget.pending;
        decision_client_queued = ++quota->second;
        request->result.queue_depth_at_submit = decision_queued;
        request->result.client_queue_depth_at_submit = decision_client_queued;
        admitted_prompt_tokens = request->prompt.size();
        impl_->SetQueuedCountLocked(impl_->queued_count + 1);
      }
    }
  }
  if (refused) {
    if (Logger::Enabled(LogLevel::kDebug)) {
      const bool quota = refusal_reason == "client_quota";
      std::string detail =
          "event=admission_refused reason=" + std::string(refusal_reason) +
          " queued=" + std::to_string(decision_queued);
      if (quota) {
        detail += " client_queued=" + std::to_string(decision_client_queued);
      }
      detail +=
          " limit=" +
          std::to_string(
              quota ? impl_->scheduler_policy.max_pending_requests_per_client
                    : impl_->scheduler_policy.max_pending_requests) +
          " client_id=" + request->client_id;
      Logger::Debug("scheduler", detail);
    }
    throw TextGenerationError(refusal_code, refusal_message);
  }
  impl_->queue_condition.notify_one();
  // Emitted after the notification, not between the enqueue and it: these
  // lines allocate, and a failure there would throw out of Submit for a
  // request the scheduler is already running. The counters are the locals
  // snapshotted above; every other value read here is immutable after Submit
  // set it up, so the worker thread cannot interleave with this line's reads.
  if (Logger::Enabled(LogLevel::kDebug)) {
    Logger::Debug(
        "scheduler",
        "event=admitted request=" + std::to_string(request->id) +
            " client_id=" + request->client_id +
            " queued=" + std::to_string(decision_queued) +
            " client_queued=" + std::to_string(decision_client_queued) +
            " prompt_tokens=" + std::to_string(admitted_prompt_tokens) +
            " max_tokens=" + std::to_string(request->token_limit));
  }
  auto handle = std::make_unique<Request::Impl>(std::move(request));
  handle->trace = std::move(trace);
  return Request(std::move(handle));
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    float temperature, const CancellationCheck& is_cancelled,
    bool publish_token_pieces) {
  sampling::SamplingConfig config;
  config.temperature = temperature;
  return Submit(std::move(prompt), max_tokens, config, is_cancelled,
                publish_token_pieces);
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    float temperature, const CancellationCheck& is_cancelled,
    bool publish_token_pieces, RequestMetadata metadata) {
  sampling::SamplingConfig config;
  config.temperature = temperature;
  return Submit(std::move(prompt), max_tokens, config, is_cancelled,
                publish_token_pieces, std::move(metadata));
}

}  // namespace gufo::server
