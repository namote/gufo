#ifndef GUFO_TESTS_CLI_HTTP_SERVER_TEST_SUPPORT_HPP_
#define GUFO_TESTS_CLI_HTTP_SERVER_TEST_SUPPORT_HPP_

// The HTTP server test harness, shared by the main suite and the POSIX-only
// signal-shutdown suite.

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/trace.hpp"
#include "src/core/logging.hpp"
#include "src/core/platform/net.hpp"

namespace {
namespace net = gufo::net;

using gufo::server::AbliterationInfo;
using gufo::server::HttpServer;
using gufo::server::TextGenerationBackend;

/// Reports an optional admission and fixed prompt progress before delegating
/// token generation.
class ProgressRequest final : public TextGenerationBackend::GenerationRequest {
public:
  ProgressRequest(std::shared_ptr<GenerationRequest> inner,
                  std::vector<TextGenerationBackend::PromptProgress> progress,
                  bool admit = false)
      : inner_(std::move(inner)),
        progress_(std::move(progress)),
        admit_(admit) {}

  TextGenerationBackend::Result Wait(
      const TextGenerationBackend::TokenCallback& on_token,
      const TextGenerationBackend::ProgressCallback& on_progress,
      const TextGenerationBackend::StartCallback& on_start) override {
    if (admit_ && on_start && !on_start())
      inner_->Cancel();
    for (const auto& value : progress_) {
      if (on_progress && !on_progress(value)) {
        inner_->Cancel();
        break;
      }
    }
    return inner_->Wait(on_token, on_progress, on_start);
  }
  void Cancel() noexcept override { inner_->Cancel(); }

private:
  std::shared_ptr<GenerationRequest> inner_;
  std::vector<TextGenerationBackend::PromptProgress> progress_;
  bool admit_;
};

class FakeBackend final : public TextGenerationBackend {
public:
  struct Call {
    std::string prompt;
    gufo::server::ChatRequest chat;
    std::size_t max_tokens = 0;
    gufo::sampling::SamplingConfig sampling;
    std::string client_id;
    std::vector<std::string> stop_sequences;
    std::string trace_request;
  };
  Call LastCall() {
    const std::lock_guard lock(mutex_);
    return last_;
  }
  void SetOutput(std::string text) {
    const std::lock_guard lock(mutex_);
    output_ = std::move(text);
  }
  explicit FakeBackend(std::vector<std::string> ids = {"test"})
      : names(std::move(ids)) {}
  std::string model_id() const override { return names.front(); }
  std::vector<std::string> model_ids() const override { return names; }
  std::vector<std::string> names;
  bool track_cached_prompt{false};
  bool ready() const override { return true; }
  bool device_lost() const override { return lost.load(); }
  bool supports_images() const override { return image_support.load(); }
  std::atomic<bool> image_support{false};
  gufo::server::ChatCapabilities chat_capabilities() const override {
    return capabilities;
  }
  gufo::server::ChatCapabilities capabilities;
  std::optional<gufo::tokenization::ToolFormat> model_tool_format()
      const override {
    return tool_format;
  }
  std::optional<gufo::tokenization::ToolFormat> tool_format;
  bool replays_turn_blocks() const override { return turn_blocks.load(); }
  std::atomic<bool> turn_blocks{false};
  bool supports_typical_acceptance() const override {
    return typical_support.load();
  }
  std::atomic<bool> typical_support{false};
  std::vector<AbliterationInfo> abliteration_profiles() const override {
    std::vector<AbliterationInfo> result;
    if (abliteration)
      result.push_back(*abliteration);
    result.insert(result.end(), more_abliteration.begin(),
                  more_abliteration.end());
    return result;
  }
  std::optional<AbliterationInfo> abliteration;
  std::vector<AbliterationInfo> more_abliteration;
  std::vector<std::string> lora_adapters() const override { return loras; }
  std::vector<std::string> loras;
  std::vector<gufo::adapt::LoraChoice> default_lora() const override {
    return default_loras;
  }
  std::vector<gufo::adapt::LoraChoice> default_loras;
  // Runtime profile updates: a body of "invalid" fails validation; any
  // other body becomes the profile's identity.
  AbliterationInfo put_abliteration_profile(std::string_view name,
                                            std::string_view body) override {
    if (body == "invalid")
      throw gufo::server::ProfileUpdateError(400, "invalid_abliteration",
                                             "abliteration: invalid profile");
    const std::lock_guard lock(mutex_);
    AbliterationInfo info{.name = std::string(name),
                          .schema = "gufo-abliteration-v2",
                          .identity = std::string(body),
                          .layers = 1};
    std::erase_if(more_abliteration,
                  [&](const auto& loaded) { return loaded.name == name; });
    more_abliteration.push_back(info);
    return info;
  }
  AbliterationInfo delete_abliteration_profile(std::string_view name) override {
    const std::lock_guard lock(mutex_);
    for (auto it = more_abliteration.begin(); it != more_abliteration.end();
         ++it)
      if (it->name == name) {
        auto info = *it;
        more_abliteration.erase(it);
        return info;
      }
    throw gufo::server::ProfileUpdateError(404, "unknown_abliteration_profile",
                                           "no such profile");
  }
  // Logit-bias profiles over a 100-token vocabulary, validated as the real
  // backend does (ids only: no tokenizer here).
  std::shared_ptr<const gufo::sampling::LogitBiasCatalog> logit_bias_catalog()
      const override {
    const std::lock_guard lock(mutex_);
    return catalog;
  }
  gufo::sampling::LogitBiasProfile put_logit_bias_profile(
      std::string_view name, std::string_view body) override {
    gufo::sampling::LogitBiasProfile profile;
    try {
      profile = gufo::sampling::ParseLogitBiasProfile(body, "request body");
      if (profile.name != name)
        throw std::invalid_argument("logit bias: name mismatch");
      gufo::sampling::ResolveLogitBiasProfiles(std::span(&profile, 1), 100, {});
    } catch (const std::invalid_argument& e) {
      throw gufo::server::ProfileUpdateError(400, "invalid_logit_bias_profile",
                                             e.what());
    }
    const std::lock_guard lock(mutex_);
    if (!catalog)
      throw gufo::server::ProfileUpdateError(400, "unsupported_profile_update",
                                             "no logit bias");
    std::vector<gufo::sampling::LogitBiasProfile> profiles;
    for (const auto& loaded : catalog->profiles())
      if (loaded.name != name)
        profiles.push_back(loaded);
    profiles.push_back(profile);
    catalog = std::make_shared<const gufo::sampling::LogitBiasCatalog>(
        100, std::move(profiles));
    return profile;
  }
  gufo::sampling::LogitBiasProfile delete_logit_bias_profile(
      std::string_view name) override {
    const std::lock_guard lock(mutex_);
    const auto* found = catalog ? catalog->Find(name) : nullptr;
    if (found == nullptr)
      throw gufo::server::ProfileUpdateError(404, "unknown_logit_bias_profile",
                                             "no such profile");
    auto removed = *found;
    std::vector<gufo::sampling::LogitBiasProfile> profiles;
    for (const auto& loaded : catalog->profiles())
      if (loaded.name != name)
        profiles.push_back(loaded);
    catalog = std::make_shared<const gufo::sampling::LogitBiasCatalog>(
        100, std::move(profiles));
    return removed;
  }
  /// Null: requests cannot bias logits (set it to enable them).
  std::shared_ptr<const gufo::sampling::LogitBiasCatalog> catalog;
  std::string hc_mode() const override { return served_hc_mode; }
  std::string served_hc_mode;
  std::uint32_t max_context() const override { return 65536; }
  std::vector<SessionState> session_states() const override { return sessions; }
  std::vector<SessionState> sessions;
  std::string model_path() const override { return served_path; }
  std::string build_info() const override { return served_build; }
  std::string served_path;
  std::string served_build;
  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const gufo::sampling::SamplingConfig& sampling,
      const CancellationCheck& cancellation, bool stream, bool ignore_eos,
      std::string_view client_id,
      const std::vector<std::string>& stop_sequences, bool return_progress,
      bool cache_prompt, bool cache_persist) override {
    last_ignore_eos = ignore_eos;
    return std::make_shared<ProgressRequest>(
        TextGenerationBackend::start_complete(
            prompt, max_tokens, sampling, cancellation, stream, false,
            client_id, stop_sequences, return_progress, cache_prompt,
            cache_persist),
        progress, admit.load());
  }
  std::shared_ptr<GenerationRequest> start_chat(
      const gufo::server::ChatRequest& request, std::size_t max_tokens,
      const gufo::sampling::SamplingConfig& sampling,
      const CancellationCheck& cancellation, bool stream) override {
    return std::make_shared<ProgressRequest>(
        TextGenerationBackend::start_chat(request, max_tokens, sampling,
                                          cancellation, stream),
        std::vector<PromptProgress>{}, admit.load());
  }
  SamplingDefaults sampling_defaults() const override { return defaults; }
  SamplingDefaults defaults;
  gufo::ReasoningOptions reasoning_defaults() const override {
    return reasoning;
  }
  InitialOutputState initial_output_state(
      const gufo::server::ChatRequest& request) const override {
    return initial_output_state_override.value_or(
        TextGenerationBackend::initial_output_state(request));
  }
  std::size_t count_tokens(std::string_view text) const override {
    return text.size();
  }
  std::optional<std::size_t> count_chat_tokens(
      const gufo::server::ChatRequest& request) const override {
    counted_chat = request;
    counted_messages = request.messages.size();
    counted_tools = request.tools.size();
    if (count_failure == 1)
      throw std::invalid_argument("invalid counting prompt");
    if (count_failure == 2)
      throw std::length_error("counting prompt too large");
    return chat_token_count;
  }
  std::optional<std::size_t> chat_token_count;
  int count_failure{0};
  mutable gufo::server::ChatRequest counted_chat;
  mutable std::size_t counted_messages{0};
  mutable std::size_t counted_tools{0};
  std::optional<std::string> render_chat_prompt(
      const gufo::server::ChatRequest& request) const override {
    rendered_chat = request;
    if (render_error)
      throw std::invalid_argument(*render_error);
    return rendered_prompt;
  }
  std::optional<std::string> rendered_prompt;
  std::optional<std::string> render_error;
  mutable gufo::server::ChatRequest rendered_chat;
  std::optional<std::vector<std::uint32_t>> tokenize(
      std::string_view text) const override {
    tokenized_text = std::string(text);
    return token_ids;
  }
  std::optional<std::vector<std::uint32_t>> token_ids;
  mutable std::string tokenized_text;
  Result complete(std::string_view prompt, std::size_t limit,
                  const gufo::sampling::SamplingConfig& sampling,
                  const CancellationCheck& cancel, const TokenCallback& token,
                  std::string_view client_id = "anonymous",
                  const std::vector<std::string>& stop_sequences = {},
                  bool cache_prompt = true,
                  bool cache_persist = true) override {
    ++calls;
    last_cache_prompt = cache_prompt;
    last_cache_persist = cache_persist;
    if (failure == 1)
      throw gufo::server::RequestTooLarge("context exceeded");
    if (failure == 2)
      throw std::invalid_argument("invalid prompt");
    // A failed probe: the scheduler reports device loss from then on.
    if (failure == 3) {
      lost = true;
      throw gufo::server::TextGenerationError(
          gufo::server::TextGenerationErrorCode::kDeviceLost,
          gufo::server::kDeviceLostMessage);
    }
    // A failure on a device that still accepts work.
    if (failure == 4)
      throw std::runtime_error("unspecified launch failure");
    if (failure == 5)
      throw std::runtime_error("");
    // An engine overflow after admission: not the client's prompt.
    if (failure == 9)
      throw std::length_error("KV block count overflows");
    Result result;
    // Cancelled before any reply text.
    if (failure == 10) {
      result.cancelled = true;
      return result;
    }
    if (wait_for_disconnect) {
      entered.release();
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(2);
      while (!(disconnected = cancel && cancel()) &&
             std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      finished.release();
      result.cancelled = disconnected;
      return result;
    }
    {
      const std::lock_guard lock(mutex_);
      result.cached_prompt_tokens =
          track_cached_prompt ? (last_.prompt == prompt ? prompt.size() : 0)
                              : 8;
      last_ = {.prompt = std::string(prompt),
               .max_tokens = limit,
               .sampling = sampling,
               .client_id = std::string(client_id),
               .stop_sequences = stop_sequences,
               .trace_request = gufo::server::Trace::CurrentRequest()};
      result.text = output_;
    }
    result.prompt_tokens = 10;
    result.cache_hit = result.cached_prompt_tokens > 0;
    result.draft_accepted_tokens = 4;
    result.draft_rounds = 2;
    result.draft_tokens = 8;
    result.prefill_tokens = 2;
    result.prefill_ms = 4;
    result.completion_tokens = 1;
    result.decode_ms = 2;
    result.finish_reason =
        limit == 1 ? FinishReason::kLength : FinishReason::kStop;
    if (!forced_stop_sequence.empty()) {
      result.finish_reason = FinishReason::kStopSequence;
      result.stop_sequence = forced_stop_sequence;
    }
    if (sampling.logprobs) {
      gufo::server::DecodedLogprobs probabilities;
      probabilities.entries.push_back({3, result.text, -3.0});
      if (*sampling.logprobs > 0)
        probabilities.entries.push_back({1, "alternative", -0.5});
      result.logprobs.push_back(std::move(probabilities));
    }
    if (token && failure != 8) {
      if (before_token)
        before_token();
      (void)token(gufo::server::TokenPiece(
          result.text,
          result.logprobs.empty() ? nullptr : &result.logprobs.front()));
    }
    if (failure == 6)
      throw std::runtime_error("context exceeded");
    if (failure == 7) {
      lost = true;
      throw gufo::server::TextGenerationError(
          gufo::server::TextGenerationErrorCode::kDeviceLost,
          gufo::server::kDeviceLostMessage);
    }
    return result;
  }
  Result chat(const gufo::server::ChatRequest& request, std::size_t limit,
              const gufo::sampling::SamplingConfig& sampling,
              const CancellationCheck& cancel,
              const TokenCallback& token) override {
    auto result = complete("", limit, sampling, cancel, token,
                           request.client_id, request.stop_sequences);
    {
      const std::lock_guard lock(mutex_);
      last_.chat = request;
    }
    return result;
  }
  std::atomic<int> calls{0};
  std::atomic<bool> last_ignore_eos{false};
  std::atomic<bool> last_cache_prompt{true};
  std::atomic<bool> last_cache_persist{true};
  std::vector<PromptProgress> progress;
  // Report a scheduler admission before generation, as the HIP backend does.
  std::atomic<bool> admit{false};
  // Runs before the first token is reported: a test holds the token here
  // until it has observed what must precede it, instead of guessing a delay.
  std::function<void()> before_token;
  std::atomic<int> failure{0};
  std::atomic<bool> lost{false};
  std::string forced_stop_sequence;
  gufo::ReasoningOptions reasoning;
  std::optional<InitialOutputState> initial_output_state_override;
  bool wait_for_disconnect{false};
  std::atomic<bool> disconnected{false};
  std::binary_semaphore entered{0};
  std::binary_semaphore finished{0};

private:
  mutable std::mutex mutex_;
  Call last_;
  std::string output_{"ok"};
};

class RunningServer {
public:
  explicit RunningServer(gufo::server::HttpServerOptions options = {},
                         bool handle_signals = false,
                         std::string host = "127.0.0.1",
                         std::vector<std::shared_ptr<FakeBackend>> models =
                             {std::make_shared<FakeBackend>()})
      : backend(models.front()),
        server(
            std::move(host), 0,
            [&] {
              gufo::server::TextBackends table;
              for (const auto& model : models)
                gufo::server::AddTextBackend(table, model);
              return table;
            }(),
            nullptr, nullptr, nullptr, std::move(options)) {
    server.add("GET", "/peer", [](const auto& request, auto&) {
      return gufo::server::HttpResponse{.body = request.client_id};
    });
    server.add("POST", "/echo", [](const auto& request, auto&) {
      return gufo::server::HttpResponse{.body = request.body};
    });
    server.add("POST", "/stream-error", [](const auto&, auto&) {
      return gufo::server::HttpResponse{
          .streaming_body = [](const auto& write) {
            (void)write("first chunk");
            throw std::runtime_error("injected stream failure");
          }};
    });
    server.add("POST", "/stream", [](const auto& request, auto&) {
      auto log = std::make_shared<gufo::server::HttpResponse::StreamLog>();
      return gufo::server::HttpResponse{
          .streaming_body =
              [log, fail = !request.body.empty(),
               reported = request.body == "reported"](const auto& write) {
                (void)write(std::string_view("a\0b", 3));
                (void)write("");
                (void)write("end");
                if (fail)
                  log->error_code = "injected";
                log->error_event_sent = reported;
              },
          .stream_log = log,
      };
    });
    // Idles after its first event until the test releases `sse_idle`.
    server.add("POST", "/sse-idle", [this](const auto&, auto&) {
      return gufo::server::HttpResponse{
          .headers = {{"Content-Type", "text/event-stream"}},
          .streaming_body =
              [this](const auto& write) {
                (void)write("data: first\n\n");
                sse_idle.acquire();
                (void)write("data: last\n\n");
                (void)write("data: [DONE]\n\n");
              },
      };
    });
    server.add("POST", "/sse-finish", [](const auto& request, auto&) {
      return gufo::server::HttpResponse{
          .headers = {{"Content-Type", "text/event-stream"}},
          .streaming_body = [fail = !request.body.empty()](const auto& write) {
            (void)write("data: first\n\n");
            if (fail)
              throw std::runtime_error("injected SSE failure");
            (void)write("data: [DONE]\n\n");
          }};
    });
    std::string error;
    assert(server.start(&error));
    worker = std::jthread([this, handle_signals] {
      server.run(handle_signals);
      run_finished.release();
    });
  }
  ~RunningServer() {
    server.stop();
    worker.join();
  }

  net::Socket Connect(const std::string& peer = "127.0.0.1") {
    sockaddr_storage address{};
    net::SocklenT length = 0;
    auto* ipv4 = reinterpret_cast<sockaddr_in*>(&address);
    auto* ipv6 = reinterpret_cast<sockaddr_in6*>(&address);
    if (::inet_pton(AF_INET, peer.c_str(), &ipv4->sin_addr) == 1) {
      ipv4->sin_family = AF_INET;
      ipv4->sin_port = htons(server.port());
      length = sizeof(*ipv4);
    } else {
      assert(::inet_pton(AF_INET6, peer.c_str(), &ipv6->sin6_addr) == 1);
      ipv6->sin6_family = AF_INET6;
      ipv6->sin6_port = htons(server.port());
      length = sizeof(*ipv6);
    }
    const net::Socket fd = net::CreateStreamSocket(address.ss_family);
    assert(fd != net::kInvalidSocket);
    assert(net::SetSocketTimeouts(fd, 3'000));
    assert(::connect(fd, reinterpret_cast<const sockaddr*>(&address), length) ==
           0);
    return fd;
  }
  std::string Send(std::string_view request, bool half_close = false,
                   const std::string& peer = "127.0.0.1") {
    const net::Socket fd = Connect(peer);
    SendRequest(fd, request);
    // A half-close allows malformed/truncated-body tests to complete without
    // timing-dependent sleeps.
    if (half_close)
      net::ShutdownSocket(fd, net::ShutdownHow::kWrite);
    std::string response;
    while (ReceiveMore(fd, response)) {
    }
    net::CloseSocket(fd);
    return response;
  }

  // Sends `request` and reads until the bytes received so far satisfy
  // `ready`, then runs `release` (which lets the handler finish) and reads the
  // rest. The handler waits for the client instead of the client hoping a
  // fixed delay was long enough.
  std::string SendAndRelease(
      std::string_view request,
      const std::function<bool(const std::string&)>& ready,
      const std::function<void()>& release) {
    const net::Socket fd = Connect();
    SendRequest(fd, request);
    std::string response;
    while (!ready(response)) {
      if (!ReceiveMore(fd, response)) {
        std::cerr << response << '\n';
        std::abort();
      }
    }
    release();
    while (ReceiveMore(fd, response)) {
    }
    net::CloseSocket(fd);
    return response;
  }

  std::string Post(std::string_view path, std::string_view body) {
    return Send("POST " + std::string(path) + " HTTP/1.1\r\nContent-Length: " +
                std::to_string(body.size()) + "\r\n\r\n" + std::string(body));
  }

  std::shared_ptr<FakeBackend> backend;
  HttpServer server;
  std::binary_semaphore run_finished{0};
  std::counting_semaphore<> sse_idle{0};
  std::jthread worker;

private:
  static void SendRequest(net::Socket fd, std::string_view request) {
    while (!request.empty()) {
      const auto count = net::SendNoSignal(fd, request.data(), request.size());
      assert(count > 0);
      request.remove_prefix(static_cast<std::size_t>(count));
    }
  }
  // Appends the next received bytes; false at the peer's orderly close.
  static bool ReceiveMore(net::Socket fd, std::string& response) {
    char buffer[4096];
    const auto count = net::Receive(fd, buffer, sizeof(buffer));
    assert(count >= 0);
    response.append(buffer, static_cast<std::size_t>(count));
    return count > 0;
  }
};

void ExpectStatus(const std::string& response, int status) {
  if (!response.starts_with("HTTP/1.1 " + std::to_string(status) + " ")) {
    std::cerr << response << '\n';
    std::abort();
  }
}
}  // namespace

#endif  // GUFO_TESTS_CLI_HTTP_SERVER_TEST_SUPPORT_HPP_
