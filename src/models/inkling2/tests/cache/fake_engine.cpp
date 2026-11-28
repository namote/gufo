// Host-memory definitions of the Engine/Session members the cache adapter
// uses and of SessionStateAccess's copies (see fake_engine.hpp). Linked
// instead of engine.cpp and state_access.cpp.
#include "src/models/inkling2/tests/cache/fake_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <shared_mutex>
#include <stdexcept>
#include <vector>

#include "src/ext/session_state.hpp"
#include "src/models/inkling2/state_layout.hpp"

namespace gufo::mem {
SessionState::~SessionState() = default;
}  // namespace gufo::mem

namespace gufo::models::inkling2 {
namespace {

constexpr std::size_t kRowWords = kKvRowBytes / 8;
constexpr std::size_t kConvWords = kConvBytesPerVisit / 8;

std::uint64_t Mix(std::uint64_t a, std::uint64_t b) {
  std::uint64_t x = a ^ (b + 0x9E3779B97F4A7C15ULL + (a << 6) + (a >> 2));
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 29;
  return x;
}

/// What a fake Session owns (kept behind Session::tbl_).
struct Buffers {
  std::vector<std::vector<std::uint64_t>> k, v, conv;  // per visit
};

thread_local const testing::FakeEngineOptions* g_create = nullptr;
std::atomic<bool> g_fail_load{false};

}  // namespace

std::shared_mutex& CaptureGate() {
  static std::shared_mutex gate;
  return gate;
}

struct Engine::Impl {
  // Convolution histories of an interior in-pass checkpoint ([48][6656][3]).
  std::vector<std::uint64_t> cp_conv;
};

Session::~Session() {
  delete static_cast<Buffers*>(tbl_);
}

const std::vector<float>& Session::logits() const {
  return logits_;
}

Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::Create(std::shared_ptr<const core::GgufReader>,
                                       std::uint32_t max_context,
                                       std::string*) {
  if (g_create == nullptr)
    throw std::logic_error("fake inkling2 engine: use CreateFakeEngine");
  auto e = std::unique_ptr<Engine>(new Engine());
  e->impl_ = std::make_unique<Impl>();
  e->max_context_ = max_context;
  e->ubatch_ = g_create->ubatch;
  auto& c = e->weights_.config;
  c.n_vocab_text = g_create->vocab;
  for (const std::uint32_t il : {5U, 11U, 17U, 23U})
    c.global_layer[il] = true;
  return e;
}

std::size_t Engine::session_bytes() const {
  return inkling2::StateLayout(config(), ring_rows(), false)
      .SessionBytes(max_context_);
}

bool Engine::has_drafter() const {
  return false;
}

std::unique_ptr<Session> Engine::NewSession() {
  auto s = std::unique_ptr<Session>(new Session());
  auto* b = new Buffers;
  s->tbl_ = b;
  b->k.resize(kVisits);
  b->v.resize(kVisits);
  b->conv.resize(kVisits);
  for (std::uint32_t v = 0; v < kVisits; ++v) {
    const bool global = config().global_layer[config().PhysOfVisit(v)];
    const std::size_t rows = global ? max_context_ : ring_rows();
    b->k[v].assign(rows * kRowWords, 0);
    b->v[v].assign(rows * kRowWords, 0);
    b->conv[v].assign(kConvWords, 0);
    auto& sl = s->slots_[v];
    sl.k = b->k[v].data();
    sl.v = b->v[v].data();
    sl.conv = reinterpret_cast<float*>(b->conv[v].data());
    sl.global = global;
    sl.rows = rows;
  }
  s->vocab_ = config().n_vocab_text;
  return s;
}

void Engine::Reset(Session& s) {
  // As the real engine: convolution histories cleared, rows left in place.
  for (auto& sl : s.slots_)
    std::memset(sl.conv, 0, kConvBytesPerVisit);
  s.pos_ = 0;
  s.logits_.clear();
  s.logits_stale_ = false;
}

void Engine::Synchronize() {}

bool Engine::CanCaptureInPass(std::size_t offset, std::size_t consumed,
                              std::size_t boundary) const {
  // engine.cpp's rule.
  if (consumed == 0 || boundary <= offset || boundary >= offset + consumed)
    return false;
  const std::size_t u_idx = (boundary - offset - 1) / ubatch_;
  const std::size_t u_start = offset + u_idx * ubatch_;
  const std::size_t u_end = std::min(offset + consumed, u_start + ubatch_);
  if (boundary == u_end)
    return true;
  constexpr std::size_t kWin = 1024, kChunk = 256;
  const std::size_t first_chunk =
      boundary <= kWin ? 0 : ((boundary - kWin) / kChunk) * kChunk;
  return u_end - first_chunk <= ring_rows();
}

std::size_t Engine::PrefillCheckpointScratchBytes() const {
  return kConvBytes;
}

// The fake's arithmetic is a member, so it may use the Session internals.
void Engine::Forward(Session& s, std::span<const std::int32_t> tokens,
                     const LogitsSink&, const PrefillYield* yield,
                     std::span<const InputRows>,
                     std::span<const std::size_t> checkpoints,
                     const PrefillCheckpointConsumer& on_checkpoint) {
  std::unique_lock<std::mutex> lock(mutex_);
  if (s.pos_ + tokens.size() > max_context_)
    throw std::runtime_error("inkling2 fake: context exhausted");
  if (!checkpoints.empty()) {
    if (!on_checkpoint || checkpoints.size() > kMaxPassCheckpoints)
      throw std::invalid_argument("inkling2 fake: bad checkpoints");
    for (std::size_t i = 0; i < checkpoints.size(); ++i)
      if ((i > 0 && checkpoints[i] <= checkpoints[i - 1]) ||
          !CanCaptureInPass(s.pos_, tokens.size(), checkpoints[i]))
        throw std::invalid_argument("inkling2 fake: unsupported boundary");
  }
  auto& b = *static_cast<Buffers*>(s.tbl_);
  const auto vocab = config().n_vocab_text;
  const auto logits_of = [&](std::uint64_t h) {
    std::vector<float> l(vocab);
    for (std::uint32_t i = 0; i < vocab; ++i)
      l[i] = static_cast<float>((Mix(h, i) >> 40) & 0xFFFF);
    return l;
  };
  const auto step = [&](std::int32_t token) {
    const std::size_t p = s.pos_;
    std::uint64_t h = Mix(static_cast<std::uint64_t>(token) + 1, p);
    for (std::uint32_t v = 0; v < kVisits; ++v) {
      auto& sl = s.slots_[v];
      auto* conv = b.conv[v].data();
      h = Mix(h, conv[h % kConvWords]);
      if (p > 0) {
        const std::size_t q =
            sl.global ? h % p : p - 1 - h % std::min<std::size_t>(p, 1024);
        const std::size_t at = sl.global ? q : q % sl.rows;
        const std::size_t w = (h >> 20) % kRowWords;
        h = Mix(h,
                b.k[v][at * kRowWords + w] ^ (b.v[v][at * kRowWords + w] << 1));
      }
      conv[(h >> 7) % kConvWords] = Mix(h, 1);
      conv[0] = h;
      const std::size_t at = sl.global ? p : p % sl.rows;
      auto* kr = b.k[v].data() + at * kRowWords;
      auto* vr = b.v[v].data() + at * kRowWords;
      for (std::size_t i = 0; i < kRowWords; ++i) {
        kr[i] = Mix(h, 2 * i);
        vr[i] = Mix(h, 2 * i + 1);
      }
    }
    ++s.pos_;
    return h;
  };
  std::size_t done = 0, next_cp = 0;
  std::uint64_t h = 0;
  while (done < tokens.size()) {
    if (yield != nullptr && yield->cancelled && yield->cancelled())
      throw PrefillCancelled();
    const std::size_t n = std::min<std::size_t>(ubatch_, tokens.size() - done);
    const std::size_t u_end = s.pos_ + n;
    struct Cp {
      std::size_t index, position;
      std::vector<std::uint64_t> conv;
      std::vector<float> logits;
    };
    std::vector<Cp> cps;
    if (s.hooks_ != nullptr)
      s.hooks_->BeforeWrite(s.pos_, s.pos_ + n);
    for (std::size_t i = 0; i < n; ++i) {
      h = step(tokens[done + i]);
      while (next_cp < checkpoints.size() && checkpoints[next_cp] == s.pos_) {
        Cp cp{next_cp, s.pos_, {}, {}};
        if (s.pos_ < u_end) {  // interior: the pass goes on past it
          cp.conv.reserve(kVisits * kConvWords);
          for (const auto& c : b.conv)
            cp.conv.insert(cp.conv.end(), c.begin(), c.end());
          cp.logits = logits_of(h);
        }
        cps.push_back(std::move(cp));
        ++next_cp;
      }
    }
    done += n;
    // As the real engine: the session's logits at the end of the ubatch.
    s.logits_ = logits_of(h);
    s.logits_stale_ = false;
    for (const auto& cp : cps) {
      PrefillCheckpoint pub{};
      pub.position = cp.position;
      pub.valid_end = u_end;
      if (!cp.conv.empty()) {
        pub.conv = reinterpret_cast<const float*>(cp.conv.data());
        pub.logits = cp.logits;
      }
      on_checkpoint(cp.index, pub);
    }
  }
}

void Engine::Decode(Session& s, std::int32_t token) {
  const std::int32_t one[] = {token};
  Forward(s, one, {}, nullptr, {}, {}, {});
}

// ---- SessionStateAccess copies (state_access.cpp on the GPU) ----

void SessionStateAccess::LogitsOut(const Session& s, std::byte* dst,
                                   std::size_t bytes) {
  if (s.logits().size() * 4 != bytes) {
    std::memset(dst, 0, bytes);
    return;
  }
  std::memcpy(dst, s.logits().data(), bytes);
}

void SessionStateAccess::RowsOut(const Session& s, std::uint32_t visit,
                                 bool value, cache::Rows first, cache::Rows end,
                                 std::byte* dst) {
  const auto sl = RowStream(s, visit, value);
  const auto* base = static_cast<const std::byte*>(sl.base);
  const bool ring = !sl.global;
  if (!ring && end > sl.rows)
    throw std::invalid_argument("inkling2: row range beyond capacity");
  ForEachRowPiece(
      first, end, sl.rows, ring, [&](std::size_t slot_row, std::size_t n) {
        std::memcpy(dst, base + slot_row * kKvRowBytes, n * kKvRowBytes);
        dst += n * kKvRowBytes;
        return true;
      });
}

void SessionStateAccess::RowsIn(Session& s, std::uint32_t visit, bool value,
                                cache::Rows first, cache::Rows end,
                                const std::byte* src) {
  s.draft_.valid = 0;
  s.draft_.first = 0;
  if (g_fail_load.exchange(false))
    throw std::runtime_error("inkling2 fake: injected load failure");
  const auto sl = RowStream(s, visit, value);
  auto* base = static_cast<std::byte*>(sl.base);
  const bool ring = !sl.global;
  if (!ring && end > sl.rows)
    throw std::invalid_argument("inkling2: row range beyond capacity");
  ForEachRowPiece(
      first, end, sl.rows, ring, [&](std::size_t slot_row, std::size_t n) {
        std::memcpy(base + slot_row * kKvRowBytes, src, n * kKvRowBytes);
        src += n * kKvRowBytes;
        return true;
      });
}

void SessionStateAccess::PrepareRestore(Session&, std::size_t) {}

void SessionStateAccess::DeviceBytesOut(const void* src, std::size_t n,
                                        std::byte* dst) {
  std::memcpy(dst, src, n);
}

void SessionStateAccess::ConvVisitOut(const Session& s, std::uint32_t visit,
                                      std::size_t inner, std::size_t n,
                                      std::byte* dst) {
  std::memcpy(
      dst, reinterpret_cast<const std::byte*>(s.slots_.at(visit).conv) + inner,
      n);
}

void SessionStateAccess::ConvVisitIn(Session& s, std::uint32_t visit,
                                     std::size_t inner, std::size_t n,
                                     const std::byte* src) {
  s.draft_.valid = 0;
  s.draft_.first = 0;
  if (g_fail_load.exchange(false))
    throw std::runtime_error("inkling2 fake: injected load failure");
  std::memcpy(reinterpret_cast<std::byte*>(s.slots_.at(visit).conv) + inner,
              src, n);
}

void SessionStateAccess::DraftFOut(const Session&, std::size_t, std::size_t,
                                   std::byte*) {
  throw std::invalid_argument("inkling2: no drafter state to capture");
}

void SessionStateAccess::DraftFIn(Session&, std::size_t, std::size_t,
                                  const std::byte*) {
  throw std::invalid_argument("inkling2: no drafter state to restore");
}

namespace testing {

std::shared_ptr<Engine> CreateFakeEngine(const FakeEngineOptions& options) {
  g_create = &options;
  struct Clear {
    ~Clear() { g_create = nullptr; }
  } clear;
  return Engine::Create(nullptr, options.max_context, nullptr);
}

std::uint64_t ContinuationDigest(const Session& s) {
  const std::size_t pos = SessionStateAccess::Position(s);
  std::uint64_t h = Mix(0, pos);
  const auto fold = [&](const std::byte* data, std::size_t bytes) {
    for (std::size_t i = 0; i + 8 <= bytes; i += 8) {
      std::uint64_t w;
      std::memcpy(&w, data + i, 8);
      h = Mix(h, w);
    }
  };
  for (const float l : s.logits())
    h = Mix(h, static_cast<std::uint64_t>(l));
  std::vector<std::byte> buffer;
  for (std::uint32_t v = 0; v < kVisits; ++v) {
    buffer.resize(kConvBytesPerVisit);
    SessionStateAccess::ConvVisitOut(s, v, 0, buffer.size(), buffer.data());
    fold(buffer.data(), buffer.size());
    const bool global = SessionStateAccess::Global(s, v);
    const cache::Rows first = global ? 0 : WindowFirstRow(pos);
    buffer.resize((pos - first) * kKvRowBytes);
    for (const bool value : {false, true}) {
      SessionStateAccess::RowsOut(s, v, value, first, pos, buffer.data());
      fold(buffer.data(), buffer.size());
    }
  }
  return h;
}

void FailNextLoad() {
  g_fail_load = true;
}

}  // namespace testing
}  // namespace gufo::models::inkling2
