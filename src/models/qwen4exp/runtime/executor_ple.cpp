// Per-layer embeddings: the PLE row fetch and prefetch, and the PLE block.

#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

bool Executor::PleInput::Prepare(std::span<const LaneRequest> requests,
                                 const core::plan::PassFrame& frame,
                                 std::string* error, bool allow_prefetch) {
  const auto& c = e.config();
  if (c.ple_layer < 0)
    return true;
  if (!e.ngram_) {
    AssignError(error, "n-gram table is not open");
    return false;
  }
  if (e.ple_pending_ && !e.WaitPle(error))
    return false;

  auto& prefetch = e.prefetch_;
  const auto& first = requests.front();
  const auto tokens = first.tokens;
  if (allow_prefetch && requests.size() == 1 && !first.provisional &&
      (prefetch.pending || prefetch.ready) &&
      first.session->ngram_ == prefetch.before) {
    // A checkpoint may cut this chunk before or after the hinted one.
    const auto shared = static_cast<std::size_t>(
        std::ranges::mismatch(tokens, prefetch.tokens).in1 - tokens.begin());
    if (shared == tokens.size() || shared == prefetch.tokens.size()) {
      prefetch.claimed = shared;
      e.ple_pending_ = true;
      next[0] =
          shared == prefetch.tokens.size() ? prefetch.after : prefetch.before;
      const auto row_ids = std::span(e.host_rows_);
      if (shared < prefetch.tokens.size())
        HashNgramRows(c, next[0], tokens,
                      row_ids.first(tokens.size() * c.ple_heads));
      if (shared == tokens.size())
        return true;
      // The same worker must finish the prefetched prefix before the tail.
      e.FinishPrefetch();
      const auto rest = tokens.subspan(shared);
      const auto rows = row_ids.first(rest.size() * c.ple_heads);
      HashNgramRows(c, next[0], rest, rows);
      const NgramGatherOwner owner{rows.size(),
                                   &first.session->ngram_counters_};
      prefetch.tail =
          e.ngram_->StartRead(rows,
                              {e.host_emb_ + shared * c.PleEmbeddingDim(),
                               rest.size() * c.PleEmbeddingDim()},
                              std::span(&owner, 1));
      if (!prefetch.tail) {
        prefetch.claimed = 0;
        prefetch.ready = e.ple_pending_ = false;
        AssignError(error, "n-gram table read could not start");
      }
      return prefetch.tail;
    }
  }
  e.FinishPrefetch();

  NgramGatherOwner one;
  auto& owners = e.ngram_owners_;
  owners.clear();
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& request = requests[i];
    auto& session = *request.session;
    const auto rows =
        std::span(e.host_rows_)
            .subspan(std::size_t{frame.lanes[i].first} * c.ple_heads,
                     request.tokens.size() * c.ple_heads);
    next[i] = session.ngram_;
    if (request.provisional) {
      for (std::size_t row = 0; row < request.tokens.size(); ++row) {
        HashNgramRows(c, next[i], request.tokens.subspan(row, 1),
                      rows.subspan(row * c.ple_heads, c.ple_heads));
        if (row + 1 < request.tokens.size())
          session.ngram_snapshots_[row] = next[i];
      }
    } else {
      HashNgramRows(c, next[i], request.tokens, rows);
    }
    const NgramGatherOwner owner{rows.size(), &session.ngram_counters_};
    if (requests.size() == 1)
      one = owner;
    else
      owners.push_back(owner);
  }
  e.ple_pending_ = e.ngram_->StartRead(
      std::span(e.host_rows_).first(std::size_t{frame.rows} * c.ple_heads),
      {e.host_emb_, std::size_t{frame.rows} * c.PleEmbeddingDim()},
      requests.size() == 1 ? std::span<const NgramGatherOwner>(&one, 1)
                           : std::span<const NgramGatherOwner>(owners));
  if (!e.ple_pending_)
    AssignError(error, "n-gram table read could not start");
  return e.ple_pending_;
}

bool Executor::WaitPle(std::string* error_msg) {
  bool ok = ple_pending_;
  if (ok && prefetch_.claimed != 0) {
    FinishPrefetch();
    ok = prefetch_.ready;
    if (ok) {
      std::copy_n(prefetch_.rows.data(),
                  prefetch_.claimed * config().PleEmbeddingDim(), host_emb_);
    }
    if (prefetch_.tail)
      ok = ngram_->WaitRead() && ok;
    prefetch_.ready = false;
    prefetch_.claimed = 0;
    prefetch_.tail = false;
  } else if (ok) {
    ok = ngram_->WaitRead();
  }
  ple_pending_ = false;
  if (!ok) {
    AssignError(error_msg, "n-gram table read failed");
  }
  return ok;
}

void Executor::PrefetchPle(Session& session, const NgramHistory& history,
                           std::span<const std::int32_t> next) {
  const Config& c = config();
  if (ple_pending_ || prefetch_.pending || next.empty() ||
      next.size() > max_pass_rows_) {
    return;
  }
  prefetch_.ready = false;
  prefetch_.before = prefetch_.after = history;
  const std::span<std::uint32_t> rows(host_rows_.data(),
                                      next.size() * c.ple_heads);
  HashNgramRows(c, prefetch_.after, next, rows);
  prefetch_.tokens.assign(next.begin(), next.end());
  const std::size_t count = next.size() * c.PleEmbeddingDim();
  if (prefetch_.rows.size() < count) {
    prefetch_.rows.resize(count);
  }
  const NgramGatherOwner owner{rows.size(), &session.ngram_counters_};
  prefetch_.pending =
      ngram_->StartRead(rows, std::span<float>(prefetch_.rows.data(), count),
                        std::span(&owner, 1));
}

void Executor::FinishPrefetch() {
  if (prefetch_.pending) {
    prefetch_.ready = ngram_->WaitRead();
    prefetch_.pending = false;
  }
}

bool Executor::PleProject(const DeviceLayer& l, std::uint32_t n,
                          std::string* error_msg) {
  const Config& c = config();
  // The float routes read every input row once per weight row block; from
  // the coherent n-gram buffer that read crosses the fabric uncached (8 rows
  // of the 10240 x 2560 F16 key: 2.3 ms against 0.49 from device memory), so
  // the rows are copied to device scratch once first.
  const std::size_t dim = c.PleEmbeddingDim();
  if (!Check(hipMemcpyAsync(s_.ple_rows, s_.ple_emb, n * dim * sizeof(float),
                            hipMemcpyDefault, stream_),
             "PLE row staging", error_msg))
    return false;
  Q8Input emb{s_.ple_rows, nullptr, n, c.PleEmbeddingDim()};
  return (format_.stable_projections || MatrixRows(n) ||
          Quantize(stream_, s_.ple_rows, n, c.PleEmbeddingDim(), &emb,
                   error_msg)) &&
         Dense({stream_, exl3_}, l.ple_key, emb, s_.ple_key, error_msg) &&
         Dense({stream_, exl3_}, l.ple_value, emb, s_.ple_value, error_msg);
}

bool Executor::Ple(const DeviceLayer& l, Session& session, std::uint32_t n,
                   float* res, RollbackRows records, std::string* error_msg,
                   PrefillCheckpoint* checkpoint, bool projected) {
  const Config& c = config();
  const std::uint32_t hc_dim = c.HcDim();
  if (!projected && !PleProject(l, n, error_msg))
    return false;
  RmsNormRows(s_.ple_key, l.ple_norm_key.f32(), s_.ple_key, n, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  RmsNormRows(res, l.ple_norm_query.f32(), s_.ple_query, n, hc_dim, c.hc_count,
              c.rms_eps, stream_);
  PleGate(s_.ple_key, s_.ple_query, s_.ple_value, s_.ple_gated, n,
          c.hidden_size, c.hc_count, stream_);
  RmsNormRows(s_.ple_gated, l.ple_norm_conv.f32(), s_.ple_norm, n, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  if (checkpoint)
    HistoryPrefix(s_.ple_norm, hc_dim, session.ple_history_,
                  checkpoint->state->ple_history_, checkpoint->tokens, hc_dim,
                  c.PleConvHistory(), stream_);
  PleConv(s_.ple_norm, l.ple_conv1d.f32(), session.ple_history_, s_.ple_conv,
          records, n, hc_dim, c.ple_conv_kernel, c.ple_ngram_size, stream_);
  PleInject(res, s_.ple_gated, s_.ple_conv,
            static_cast<std::size_t>(n) * hc_dim, stream_);
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
