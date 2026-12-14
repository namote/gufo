// Flash-Next EXL3 MTP cases of qwen4exp_exl3_ops_test: executor
// catch-up and grouped MTP K/V.

#include "tests/models/qwen4exp/exl3_ops_fixture.hpp"

void MtpExecutorCatchUp(bool batched, int q_bits) {
  BeginCase(std::string(batched ? "executor EXL3 ragged batch cache-only YaRN"
                                : "executor EXL3 scalar cache-only YaRN") +
            " q_bits=" + std::to_string(q_bits));
  MtpExecutorFixture f(16, 128, 6, false, 0, 128, 8, q_bits);
  auto& exec = *f.exec;
  using Access = gpu::ExecutorTestAccess;
  const unsigned sessions = batched ? 3 : 1;
  std::vector<std::unique_ptr<gpu::Session>> reference(sessions),
      cached(sessions);
  const std::array<unsigned, 3> prefix_rows{6, 7, 5}, hidden_rows{2, 0, 4};
  const std::array<std::vector<std::int32_t>, 3> tokens{
      {{11, 12, 13}, {21, 22}, {31}}};
  const ExecutorOracle oracle(f);
  std::vector<q::ReferenceModel> cpu;
  std::vector<std::vector<float>> hidden_rows_cpu(sessions);
  std::string error;
  const auto advance = [&](unsigned i, std::span<const std::int32_t> sequence,
                           int first) {
    std::vector<float> logits(f.config.vocab_size);
    for (unsigned r = 0; r < sequence.size(); ++r) {
      std::span<const float> x;
      if (first >= 0)
        x = std::span(hidden_rows_cpu[i])
                .subspan((std::size_t(first) + r) * f.config.HcDim(),
                         f.config.HcDim());
      Require(cpu[i].MtpStep(oracle.mtp, sequence[r], x, logits, nullptr,
                             nullptr, &error),
              error);
    }
    return logits;
  };
  const auto state_equal = [&](unsigned i, const std::string& stage) {
    const auto a = Access::ReadState(*reference[i], f.config);
    const auto b = Access::ReadState(*cached[i], f.config);
    bool equal = a.position == b.position && a.blocks == b.blocks;
    std::cout << (equal ? "PASS " : "FAIL ") << stage
              << " position/block shadows\n";
    equal =
        CompareBits(a.k, b.k, stage + " K cache", f.config.AttentionKvDim()) &&
        equal;
    equal =
        CompareBits(a.v, b.v, stage + " V cache", f.config.AttentionKvDim()) &&
        equal;
    equal = CompareBits(a.raw, b.raw,
                        stage + " raw indexer ring including untouched rows",
                        f.config.indexer_head_dim) &&
            equal;
    equal = CompareBits(a.pooled, b.pooled, stage + " pooled indexer keys",
                        f.config.indexer_head_dim) &&
            equal;
    return equal;
  };
  std::vector<gpu::Executor::MtpBatchItem> items;
  unsigned expected_rows = 0;
  for (unsigned i = 0; i < sessions; ++i) {
    reference[i] =
        exec.CreateSession(gufo::core::SessionMode::kSpeculative, 128, &error);
    cached[i] =
        exec.CreateSession(gufo::core::SessionMode::kSpeculative, 128, &error);
    Require(reference[i] && cached[i], error);
    auto hidden = Input(8 * f.config.HcDim());
    for (std::size_t j = 0; j < hidden.size(); ++j)
      hidden[j] += 0.001F * static_cast<float>((j + 7 * i) % 17);
    cpu.emplace_back(oracle.weights, nullptr, 128);
    hidden_rows_cpu[i] = hidden;
    std::vector<std::int32_t> oracle_prefix(prefix_rows[i]);
    for (unsigned r = 0; r < oracle_prefix.size(); ++r)
      oracle_prefix[r] = 40 + i * 10 + r;
    advance(i, oracle_prefix, 0);
    advance(i, tokens[i], hidden_rows[i]);
    for (auto* session : {reference[i].get(), cached[i].get()}) {
      Access::Hidden(*session, hidden);
      std::vector<std::int32_t> prefix(prefix_rows[i]);
      for (unsigned r = 0; r < prefix.size(); ++r)
        prefix[r] = 40 + i * 10 + r;
      Require(exec.MtpForward(*session, prefix, 0, {}, &error), error);
    }
    Require(
        exec.MtpForward(*reference[i], tokens[i], hidden_rows[i], {}, &error),
        error);
    items.push_back({cached[i].get(), tokens[i],
                     static_cast<std::int32_t>(hidden_rows[i]), true});
    expected_rows += tokens[i].size();
  }
  Require(exec.BeginMtpCycleDiagnostics(&error), error);
  if (batched)
    Require(exec.SubmitMtpBatch(items, &error), error);
  else
    Require(exec.MtpForward(*cached[0], tokens[0], hidden_rows[0],
                            {.kv_only = true}, &error),
            error);
  gpu::Executor::MtpCycleDiagnostics diagnostic;
  Require(exec.EndMtpCycleDiagnostics(0, 0, &diagnostic, &error), error);
  Require(diagnostic.cache_only_rows == expected_rows,
          "EXL3 cache-only dispatch did not execute every requested row");
  Require(diagnostic.expert_tile_reads == 0,
          "cache-only catch-up unexpectedly executed experts");
  bool equal = true;
  for (unsigned i = 0; i < sessions; ++i) {
    equal =
        state_equal(i, "ragged catch-up session=" + std::to_string(i)) && equal;
    Require(!Access::ReadState(*cached[i], f.config).residual_valid,
            "cache-only catch-up exposed a carried residual");
  }
  // The first two ragged sessions cross the sparse threshold and finish
  // pooling blocks. Prove the fixture distinguishes the formerly buggy
  // unscaled pooling kernel, rather than merely comparing two equal zeros.
  Require(Access::ReadState(*cached[0], f.config).blocks >= 2,
          "fixture did not pool blocks across sparse threshold");
  Require(Access::YarnWitness(exec, *reference[0]),
          "fixture cannot distinguish scaled and unscaled pooled keys");
  // Eager -> capture -> replay of the same scalar cache-only shape, at new
  // positions with changed tokens. The ragged batch above remains a real
  // SubmitMtpBatch call; none of these checks substitutes projection helpers.
  std::size_t captured_graphs = 0;
  for (unsigned pass = 0; pass < 3; ++pass) {
    const std::array<std::int32_t, 3> more{
        static_cast<std::int32_t>(70 + pass),
        static_cast<std::int32_t>(80 + pass),
        static_cast<std::int32_t>(90 + pass)};
    advance(0, more, 2);
    Require(exec.MtpForward(*reference[0], more, 2, {}, &error), error);
    Require(exec.MtpForward(*cached[0], more, 2, {.kv_only = true}, &error),
            error);
    equal =
        state_equal(0, "graph catch-up pass=" + std::to_string(pass)) && equal;
    if (pass == 1) {
      captured_graphs = Access::Graphs(*cached[0]);
      Require(captured_graphs != 0, "cache-only graph was not captured");
    }
    if (pass == 2)
      Require(Access::Graphs(*cached[0]) == captured_graphs,
              "cache-only replay created another graph instead of reusing it");
  }
  for (unsigned i = 0; i < sessions; ++i) {
    const std::int32_t next = 101 + i;
    for (auto* session : {reference[i].get(), cached[i].get()}) {
      if (i == 0)
        Access::PoisonSelection(exec);
      Require(exec.MtpForward(*session, std::span(&next, 1), 1, {}, &error),
              error);
      if (i == 0)
        Require(Access::HasExpectedSparseSelection(exec, *session),
                "sparse selector must replace poison with exactly the nonempty "
                "causal budget");
    }
    equal = state_equal(i, "known-hidden continuation") && equal;
    const auto a = Access::FullLogits(exec, *reference[i]);
    const auto b = Access::FullLogits(exec, *cached[i]);
    Require(std::ranges::all_of(a, [](float v) { return std::isfinite(v); }),
            "continuation logits are nonfinite");
    const auto expected = advance(i, std::span(&next, 1), 1);
    oracle.CheckRows(a, expected, f.config.vocab_size,
                     "known-hidden MTP logits");
    oracle.CheckRows(b, expected, f.config.vocab_size,
                     "cached known-hidden MTP logits");
    for (auto* session : {reference[i].get(), cached[i].get()})
      Require(exec.MtpForward(*session, std::span(&next, 1), -1, {}, &error),
              error);
    equal = state_equal(i, "recursive continuation") && equal;
    const auto recursive = advance(i, std::span(&next, 1), -1);
    for (auto* session : {reference[i].get(), cached[i].get()})
      oracle.CheckRows(Access::FullLogits(exec, *session), recursive,
                       f.config.vocab_size, "recursive MTP logits");
  }
  Require(equal, "MTP cache state after catch-up and continuation");
}

void MtpGreedyChain(bool fold, bool cancel) {
  BeginCase(std::string("executor greedy draft chain") +
            (fold ? " with catch-up" : "") + (cancel ? " cancelled lane" : ""));
  MtpExecutorFixture f;
  auto& exec = *f.exec;
  using Access = gpu::ExecutorTestAccess;
  constexpr unsigned kSessions = 3, kDepth = 4;
  std::array<std::unique_ptr<gpu::Session>, kSessions> rounds, chain;
  const std::array<std::vector<std::int32_t>, kSessions> catch_up{
      {{11, 12, 13}, {21, 22}, {31, 32, 33}}};
  std::string error;
  for (unsigned i = 0; i < kSessions; ++i) {
    rounds[i] =
        exec.CreateSession(gufo::core::SessionMode::kSpeculative, 128, &error);
    chain[i] =
        exec.CreateSession(gufo::core::SessionMode::kSpeculative, 128, &error);
    Require(rounds[i] && chain[i], error);
    auto hidden = Input(8 * f.config.HcDim());
    for (std::size_t j = 0; j < hidden.size(); ++j)
      hidden[j] += 0.001F * static_cast<float>((j + 5 * i) % 13);
    std::vector<std::int32_t> prefix(4 + i);
    for (unsigned r = 0; r < prefix.size(); ++r)
      prefix[r] = static_cast<std::int32_t>(40 + i * 10 + r);
    for (auto* session : {rounds[i].get(), chain[i].get()}) {
      Access::Hidden(*session, hidden);
      Require(exec.MtpForward(*session, prefix, 0, {}, &error), error);
    }
  }
  const auto items = [&](auto& sessions) {
    std::vector<gpu::Executor::MtpBatchItem> out;
    for (unsigned i = 0; i < kSessions; ++i)
      out.push_back({sessions[i].get(), catch_up[i], 1, false});
    return out;
  };
  // The per-depth rounds: the host reads each depth's tokens, then feeds
  // them to the next bodies.
  std::array<std::int32_t, kSessions> token{};
  std::vector<std::int32_t> expected(kDepth * kSessions);
  if (fold)
    Require(exec.SubmitMtpBatch(items(rounds), &error), error);
  for (unsigned d = 0; d < kDepth; ++d) {
    std::array<gpu::Executor::MtpHeadItem, kSessions> heads;
    for (unsigned i = 0; i < kSessions; ++i)
      heads[i] = {rounds[i].get(), {.token = &token[i]}};
    Require(exec.MtpHeads(heads, &error), error);
    std::vector<gpu::Executor::MtpBatchItem> bodies;
    for (unsigned i = 0; i < kSessions; ++i) {
      expected[d * kSessions + i] = token[i];
      bodies.push_back({rounds[i].get(), {&token[i], 1}, -1});
    }
    if (d + 1 < kDepth)
      Require(exec.SubmitMtpBatch(bodies, &error), error);
  }
  // The device chain, with its single host wait. A lane cancelled before
  // it drafts nothing and leaves its tokens; its peers draft as before.
  constexpr unsigned kCancelled = kSessions - 1;
  if (cancel)
    chain[kCancelled]->SetCancellationCheck([] { return true; });
  std::array<std::int32_t, kSessions> unused{};
  std::array<gpu::Executor::MtpHeadItem, kSessions> heads;
  for (unsigned i = 0; i < kSessions; ++i)
    heads[i] = {chain[i].get(), {.token = &unused[i]}};
  const auto folded = items(chain);
  std::vector<std::int32_t> actual(kDepth * kSessions, -1);
  Require(exec.BeginMtpCycleDiagnostics(&error, false), error);
  Require(exec.MtpGreedyChain(
              heads,
              fold ? std::span<const gpu::Executor::MtpBatchItem>(folded)
                   : std::span<const gpu::Executor::MtpBatchItem>{},
              kDepth, actual, &error),
          error);
  gpu::Executor::MtpCycleDiagnostics diagnostic;
  Require(exec.EndMtpCycleDiagnostics(0, 0, &diagnostic, &error), error);
  Require(diagnostic.host_syncs == 1,
          "greedy draft chain waited for the stream " +
              std::to_string(diagnostic.host_syncs) + " times");
  for (unsigned d = 0; cancel && d < kDepth; ++d)
    expected[d * kSessions + kCancelled] = -1;
  Require(actual == expected, "greedy draft chain tokens differ from rounds");
  bool equal = true;
  for (unsigned i = 0; i < (cancel ? kCancelled : kSessions); ++i) {
    const auto a = Access::ReadState(*rounds[i], f.config);
    const auto b = Access::ReadState(*chain[i], f.config);
    const auto stage = "greedy chain session=" + std::to_string(i);
    equal = a.position == b.position && a.blocks == b.blocks &&
            a.residual_valid == b.residual_valid && equal;
    equal =
        CompareBits(a.k, b.k, stage + " K cache", f.config.AttentionKvDim()) &&
        equal;
    equal =
        CompareBits(a.v, b.v, stage + " V cache", f.config.AttentionKvDim()) &&
        equal;
    equal = CompareBits(a.pooled, b.pooled, stage + " pooled indexer keys",
                        f.config.indexer_head_dim) &&
            equal;
  }
  Require(equal, "greedy draft chain MTP state differs from rounds");
}

void BatchReadbackLanes() {
  BeginCase("executor batched verification readback");
  // Sixteen verified rows per lane and sixteen staged host rows, so two
  // ten-row host lanes and the sampled lanes below each fill a buffer.
  MtpExecutorFixture f(16, 128, 6, false, 0, 128, 16);
  auto& exec = *f.exec;
  using Access = gpu::ExecutorTestAccess;
  namespace sm = gufo::sampling;
  const std::size_t vocab = f.config.vocab_size;
  enum class Kind { kPlain, kPenalized, kSampled, kRows };
  struct Lane {
    Kind kind;
    std::uint32_t row, drafts;
  };
  // Tiled lanes draft more than kTileDrafts (7) rows.
  const std::array<Lane, 7> lanes{{{Kind::kPlain, 0, 3},
                                   {Kind::kPenalized, 3, 10},
                                   {Kind::kSampled, 13, 3},
                                   {Kind::kRows, 16, 10},
                                   {Kind::kPlain, 26, 9},
                                   {Kind::kSampled, 35, 10},
                                   {Kind::kRows, 45, 10}}};
  const std::uint32_t rows = 55;
  std::mt19937 rng(77);
  std::vector<float> logits(rows * vocab);
  for (auto& value : logits)
    value = static_cast<float>(static_cast<int>(rng() % 4001) - 2000) * 0.004F;
  // Room for one sampled tile and a little more: the sampled lanes flush.
  Access::BatchLogits(exec, logits, 16, 7 * q::kMtpCandidates + 128);
  const std::vector<sm::TokenId> history{5, 9, 5, 17};
  std::vector<sm::SamplerState> samplers;
  std::vector<std::vector<std::int32_t>> drafts;
  for (const auto& lane : lanes) {
    sm::SamplingConfig config;
    config.repeat_penalty = 1.0F;
    config.frequency_penalty = config.presence_penalty = 0.0F;
    if (lane.kind == Kind::kPenalized) {
      config.repeat_penalty = 1.3F;
      config.presence_penalty = 0.5F;
      config.repeat_last_n = 8;
    }
    if (lane.kind == Kind::kSampled) {
      config.temperature = 0.8F;
      config.top_k = 20;
      config.presence_penalty = 0.3F;
      config.seed = 3;
    }
    samplers.emplace_back(config, history);
    auto& d = drafts.emplace_back(lane.drafts);
    for (std::uint32_t i = 0; i < lane.drafts; ++i)
      d[i] = static_cast<std::int32_t>((lane.row * 31 + i * 37 + 5) % 256);
  }
  // Each lane alone, as ResolveDecode reads it.
  std::string error;
  std::vector<std::vector<gufo::hip::ArgmaxCandidate>> greedy(lanes.size());
  std::vector<std::vector<std::vector<sm::LogitCandidate>>> sampled(
      lanes.size());
  std::vector<std::vector<float>> host(lanes.size());
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    const auto& lane = lanes[i];
    const auto n = lane.drafts;
    if (lane.kind == Kind::kRows) {
      host[i].resize(n * vocab);
      Require(exec.SelectBatchLogits(lane.row, n, host[i].data(), &error),
              error);
      continue;
    }
    Require(exec.SelectBatchLogits(lane.row, n, nullptr, &error), error);
    if (lane.kind == Kind::kSampled) {
      std::vector<std::span<const sm::LogitCandidate>> views(n);
      Require(exec.SampledMtpCandidates(views, samplers[i], drafts[i], &error),
              error);
      for (const auto view : views)
        sampled[i].emplace_back(view.begin(), view.end());
    } else {
      greedy[i].resize(n);
      Require(
          exec.GreedyMtpPredictions(greedy[i], samplers[i], drafts[i], &error),
          error);
    }
  }
  // All lanes in one ReadBatch.
  std::vector<std::vector<gufo::hip::ArgmaxCandidate>> batch_greedy(
      lanes.size());
  std::vector<std::vector<std::span<const sm::LogitCandidate>>> batch_sampled(
      lanes.size());
  std::vector<std::vector<float>> batch_host(lanes.size());
  std::vector<gpu::BatchReadback> reads;
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    const auto& lane = lanes[i];
    gpu::BatchReadback read{.row = lane.row};
    if (lane.kind == Kind::kRows) {
      batch_host[i].resize(lane.drafts * vocab);
      read.logits = batch_host[i].data();
      read.rows = lane.drafts;
    } else {
      read.sampler = &samplers[i];
      read.drafts = drafts[i];
      if (lane.kind == Kind::kSampled) {
        batch_sampled[i].resize(lane.drafts);
        read.sampled = batch_sampled[i];
      } else {
        batch_greedy[i].resize(lane.drafts);
        read.greedy = batch_greedy[i];
      }
    }
    reads.push_back(read);
  }
  Require(exec.BeginMtpCycleDiagnostics(&error, false), error);
  Require(exec.ReadBatch(reads, &error), error);
  gpu::Executor::MtpCycleDiagnostics diagnostic;
  Require(exec.EndMtpCycleDiagnostics(0, 0, &diagnostic, &error), error);
  // Full buffers flush early, so more than one wait, but fewer than lanes.
  std::cout << "batched readback host_syncs=" << diagnostic.host_syncs << '\n';
  Require(diagnostic.host_syncs > 1 && diagnostic.host_syncs < lanes.size(),
          "batched readback did not fill and flush its buffers");
  const auto same = [](const auto& a, const auto& b) {
    return a.size() == b.size() &&
           (a.empty() ||
            std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0);
  };
  // An independent host reference for the tiled penalized lane: row r is
  // the host greedy choice over its F32 logits under the history plus the
  // drafts before it, so the history must cross the 7-row tile boundary.
  const auto generation = f.config.GenerationVocabSize();
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    if (lanes[i].kind != Kind::kPenalized)
      continue;
    Require(lanes[i].drafts > 7, "penalized lane does not span two tiles");
    auto tentative = samplers[i];
    for (std::uint32_t r = 0; r < lanes[i].drafts; ++r) {
      const auto row = std::span<const float>(logits).subspan(
          (lanes[i].row + r) * vocab, generation);
      auto probe = tentative;  // greedy: Sample neither draws nor accepts
      const auto token = probe.Sample(row);
      Require(static_cast<std::int32_t>(token) == batch_greedy[i][r].index,
              "tiled penalized prediction differs from the host reference "
              "at row " +
                  std::to_string(r));
      tentative.Accept(static_cast<sm::TokenId>(drafts[i][r]));
    }
  }
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    const auto where = "lane " + std::to_string(i);
    Require(same(greedy[i], batch_greedy[i]),
            "batched greedy predictions differ at " + where);
    Require(same(host[i], batch_host[i]),
            "batched host rows differ at " + where);
    Require(sampled[i].size() == batch_sampled[i].size(),
            "batched candidate rows differ at " + where);
    for (std::size_t r = 0; r < sampled[i].size(); ++r)
      Require(same(sampled[i][r],
                   std::vector<sm::LogitCandidate>(batch_sampled[i][r].begin(),
                                                   batch_sampled[i][r].end())),
              "batched candidates differ at " + where);
  }
}

void MtpKvGroup() {
  namespace fast = gufo::hip;
  constexpr unsigned k = 256, q_width = 1024, kv_width = 512;
  Buffers buffers;
  Bank q(buffers, k, q_width, 7, 1, 17);
  Bank key(buffers, k, kv_width, 7, 1, 71);
  Bank value(buffers, k, kv_width, 7, 1, 137);
  auto scratch = Scratch(buffers, 64, k, q_width);
  const auto& p = scratch.projection;
  const fast::Exl3FastWorkspace ws{
      p.fast_input,         p.fast_input_elements, p.fast_counters,
      p.fast_counter_count, p.fast_down_input,     p.fast_down_input_elements};
  for (const unsigned rows : {1U, 2U, 3U, 7U, 8U, 9U, 32U, 33U, 64U}) {
    BeginCase("MTP K7 QKV vs KV group rows=" + std::to_string(rows));
    const auto input = Input(rows * k);
    auto* x = buffers.Copy(input);  // ends at the last row's allocation
    auto* query = buffers.Make<float>(rows * q_width);
    auto* k_full = buffers.Make<float>(rows * kv_width);
    auto* v_full = buffers.Make<float>(rows * kv_width);
    auto* k_only = buffers.Make<float>(rows * kv_width + 8);
    auto* v_only = buffers.Make<float>(rows * kv_width + 8);
    const std::array<fast::Exl3FastTarget, 3> full{
        {{q.weight.exl3, query, q_width},
         {key.weight.exl3, k_full, kv_width},
         {value.weight.exl3, v_full, kv_width}}};
    const std::array<fast::Exl3FastTarget, 2> kv{
        {{key.weight.exl3, k_only, kv_width},
         {value.weight.exl3, v_only, kv_width}}};
    Require(fast::Exl3FastGroupSupported(full, ws) &&
                fast::Exl3FastGroupSupported(kv, ws),
            "K7 full and K/V groups supported");
    Check(hipMemset(k_only, 0x7F, (rows * kv_width + 8) * sizeof(float)));
    Check(hipMemset(v_only, 0x7F, (rows * kv_width + 8) * sizeof(float)));
    fast::LaunchExl3FastProjections(full, x, k, rows, ws, nullptr);
    fast::LaunchExl3FastProjections(kv, x, k, rows, ws, nullptr, false,
                                    std::size_t{q_width} + 2 * kv_width);
    for (const auto& [bank, a, b] : {std::tuple{&key, k_full, k_only},
                                     std::tuple{&value, v_full, v_only}}) {
      std::vector<float> expected(rows * kv_width), actual(expected.size());
      Check(hipMemcpy(expected.data(), a, expected.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
      Check(hipMemcpy(actual.data(), b, actual.size() * sizeof(float),
                      hipMemcpyDeviceToHost));
      const auto cpu = bank->ReferenceRows(input, true);
      Near(expected, cpu, 1e-5, "full Q/K/V group against CPU");
      Near(actual, cpu, 1e-5, "K/V-only group against CPU");
      std::uint32_t guard;
      Check(hipMemcpy(&guard, b + rows * kv_width, sizeof(guard),
                      hipMemcpyDeviceToHost));
      Require(guard == 0x7F7F7F7FU, "K/V group preserves output guard");
    }
  }
}
