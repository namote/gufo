// Flash-Next wide copy verification case of qwen4exp_exl3_ops_test:
// Executor::ForwardWide against consecutive ordinary verifications.

#include "tests/models/qwen4exp/exl3_ops_fixture.hpp"

/// A wide copy verification (ForwardWide) must give every row the logits and
/// trunk hidden rows of consecutive verification passes of at most eight
/// rows, and a rollback to any kept prefix must leave the recurrent state
/// and continue exactly as those passes cut back at the same token. The EXL3
/// fixture has a linear (GDN) layer, a sparse attention layer and the MTP
/// block; chains cross segment boundaries, end mid-segment, keep a one-row
/// last segment and, from the longer prompt, start past the sparse budget.
void WideVerification() {
  BeginCase("executor EXL3 wide copy verification vs eight-row passes");
  MtpExecutorFixture f(64, 128, 6, true, 0, 512, 8);
  auto& exec = *f.exec;
  const auto& c = f.config;
  using Access = gpu::ExecutorTestAccess;
  Require(exec.max_copy_rows() == 64, "fixture must allow 64-row copies");
  const auto vocab = c.vocab_size;
  std::string error;
  const auto prefill = [&](std::uint32_t length) {
    auto session =
        exec.CreateSession(gufo::core::SessionMode::kSpeculative, 512, &error);
    Require(session != nullptr, error);
    std::vector<std::int32_t> prompt(length);
    for (std::uint32_t t = 0; t < length; ++t)
      prompt[t] =
          static_cast<std::int32_t>(1 + (t * 2246822519U + 29U) % (vocab - 2));
    std::vector<float> logits(vocab);
    for (std::uint32_t first = 0; first < length; first += 64) {
      const auto count = std::min(64U, length - first);
      Require(exec.Forward(*session, std::span(prompt).subspan(first, count),
                           first + count == length ? 1 : 0,
                           first + count == length ? logits.data() : nullptr,
                           gpu::Executor::ForwardMode::kPrefill, &error),
              error);
      // The draft block consumes an intermediate pass before the next one
      // (Forward requires it), at the row and position the engine uses.
      if (first + count < length) {
        const auto next = prompt[first + count];
        Require(
            exec.MtpForward(
                *session, std::span(&next, 1),
                static_cast<std::int32_t>(
                    std::min<std::size_t>(count, exec.max_speculative()) - 1),
                {}, &error),
            error);
      }
    }
    return session;
  };
  const auto argmax = [&](std::span<const float> row) {
    return static_cast<std::int32_t>(std::max_element(row.begin(), row.end()) -
                                     row.begin());
  };
  // Three greedy decode steps after the kept prefix.
  const auto continue_from = [&](gpu::Session& session, std::int32_t token) {
    std::vector<float> out, logits(vocab);
    for (int step = 0; step < 3; ++step) {
      Require(exec.Forward(session, std::span<const std::int32_t>(&token, 1), 1,
                           logits.data(), gpu::Executor::ForwardMode::kDecode,
                           &error),
              error);
      out.insert(out.end(), logits.begin(), logits.end());
      token = argmax(logits);
    }
    return out;
  };
  const ExecutorOracle oracle(f);
  bool equal = true;
  for (const std::uint32_t prompt : {40U, 200U}) {
    q::ReferenceModel cpu(oracle.weights, nullptr, 512);
    for (unsigned t = 0; t < prompt; ++t)
      Require(
          cpu.Step(1 + (t * 2246822519U + 29U) % (vocab - 2), {}, {}, &error),
          error);
    std::vector<q::ReferenceModel> state;
    std::vector<float> expect_logits, expect_hidden;
    state.reserve(65);
    state.push_back(cpu);
    for (unsigned t = 0; t < 64; ++t) {
      const std::int32_t token = 1 + (t * 40503U + prompt) % (vocab - 2);
      auto expected = oracle.Forward(cpu, std::span(&token, 1));
      expect_logits.insert(expect_logits.end(), expected.logits.begin(),
                           expected.logits.end());
      expect_hidden.insert(expect_hidden.end(), expected.hidden.begin(),
                           expected.hidden.end());
      state.push_back(cpu);
    }
    for (const std::uint32_t n : {64U, 20U, 17U, 9U}) {
      std::vector<std::int32_t> chain(n);
      for (std::uint32_t t = 0; t < n; ++t)
        chain[t] =
            static_cast<std::int32_t>(1 + (t * 40503U + prompt) % (vocab - 2));
      for (const std::uint32_t keep :
           {n, 1U, 7U, 8U, 9U, 16U, 17U, 40U, 56U, 57U, n - 1}) {
        if (keep == 0 || keep > n)
          continue;
        const auto name = "prompt=" + std::to_string(prompt) +
                          " rows=" + std::to_string(n) +
                          " keep=" + std::to_string(keep);
        auto wide = prefill(prompt);
        std::vector<float> wide_rows(std::size_t{n} * vocab);
        std::vector<float> wide_hidden(std::size_t{n} * c.HcDim());
        // From the longer prompt a fully kept chain is committed by the
        // next submission instead of an explicit Rollback.
        const bool commit_by_forward = keep == n && prompt == 200;
        Require(exec.ForwardWide(*wide, chain, &error) &&
                    exec.SelectBatchLogits(0, n, wide_rows.data(), &error) &&
                    exec.CopyTrunkHidden(*wide, wide_hidden, &error) &&
                    (commit_by_forward || exec.Rollback(*wide, keep, &error)),
                error);
        // Consecutive passes of at most eight rows, the one holding the last
        // kept token cut back to it.
        auto reference = prefill(prompt);
        std::vector<float> rows, hidden;
        for (std::uint32_t first = 0; first < keep; first += 8) {
          const auto count = std::min(8U, n - first);
          std::vector<float> logits(std::size_t{count} * vocab);
          std::vector<float> part(std::size_t{count} * c.HcDim());
          Require(exec.Forward(*reference,
                               std::span<const std::int32_t>(chain).subspan(
                                   first, count),
                               count, logits.data(),
                               gpu::Executor::ForwardMode::kVerify, &error) &&
                      exec.CopyTrunkHidden(*reference, part, &error) &&
                      exec.Rollback(*reference, std::min(count, keep - first),
                                    &error),
                  error);
          rows.insert(rows.end(), logits.begin(), logits.end());
          hidden.insert(hidden.end(), part.begin(), part.end());
        }
        wide_rows.resize(rows.size());
        wide_hidden.resize(hidden.size());
        for (const auto* v : {&rows, &wide_rows})
          oracle.CheckRows(*v, std::span(expect_logits).first(v->size()), vocab,
                           name + " logits");
        for (const auto* v : {&hidden, &wide_hidden})
          oracle.CheckRows(*v, std::span(expect_hidden).first(v->size()),
                           c.HcDim(), name + " hidden");
        if (!commit_by_forward) {
          const auto a = Access::GdnState(*reference, c);
          const auto b = Access::GdnState(*wide, c);
          equal = CompareBits(a.first, b.first, name + " convolution history",
                              c.SsmConvChannels()) &&
                  equal;
          equal = CompareBits(a.second, b.second, name + " recurrent state",
                              c.ssm_head_dim) &&
                  equal;
        }
        const bool same_position = wide->position() == reference->position();
        std::cout << (same_position ? "PASS " : "FAIL ") << name
                  << " position\n";
        equal = same_position && equal;
        const auto next = argmax(std::span<const float>(wide_rows).subspan(
            std::size_t{keep - 1} * vocab, vocab));
        const auto ordinary = continue_from(*reference, next),
                   continued = continue_from(*wide, next);
        auto continuation = state[keep];
        auto token = next;
        for (unsigned step = 0; step < 3; ++step) {
          auto expected = oracle.Forward(continuation, std::span(&token, 1));
          auto row = std::span(ordinary).subspan(step * vocab, vocab);
          auto wide_row = std::span(continued).subspan(step * vocab, vocab);
          oracle.CheckRows(row, expected.logits, vocab, name + " continuation");
          oracle.CheckRows(wide_row, expected.logits, vocab,
                           name + " wide continuation");
          token = argmax(row);
          Require(token == argmax(wide_row),
                  name + " continuation greedy token");
        }
      }
    }
  }
  Require(equal, "wide copy verification differs from eight-row passes");
}

/// A wide verification cancelled (or failed) part way undoes itself: the
/// session reports WidePassUndone(), keeps its position, recurrent state and
/// histories as before the pass, has no pending batch, and decodes on
/// exactly as a session that never ran the pass. The cancellation lands
/// after k checks: before the batch, between layers and (for a large k)
/// not at all. With KVarN the rewound start (a verification kept to one row
/// after its boundary flush) makes the cancelled pass requantize a flushed
/// group (UndoWidePass reopens it).
void WideVerificationCancel(bool kvarn) {
  BeginCase(std::string("executor EXL3 wide verification undone on "
                        "cancellation") +
            (kvarn ? " (KVarN k4v4)" : ""));
  MtpExecutorFixture f(64, 128, 6, true, 0, 512, 8, 7, kvarn);
  auto& exec = *f.exec;
  const auto& c = f.config;
  using Access = gpu::ExecutorTestAccess;
  Require(exec.max_copy_rows() == 64, "fixture must allow 64-row copies");
  const auto vocab = c.vocab_size;
  std::string error;
  const auto prefill = [&](std::uint32_t length) {
    auto session =
        exec.CreateSession(gufo::core::SessionMode::kSpeculative, 512, &error);
    Require(session != nullptr, error);
    std::vector<std::int32_t> prompt(length);
    for (std::uint32_t t = 0; t < length; ++t)
      prompt[t] =
          static_cast<std::int32_t>(1 + (t * 2246822519U + 29U) % (vocab - 2));
    std::vector<float> logits(vocab);
    for (std::uint32_t first = 0; first < length; first += 64) {
      const auto count = std::min(64U, length - first);
      Require(exec.Forward(*session, std::span(prompt).subspan(first, count),
                           first + count == length ? 1 : 0,
                           first + count == length ? logits.data() : nullptr,
                           gpu::Executor::ForwardMode::kPrefill, &error),
              error);
      if (first + count < length) {
        const auto next = prompt[first + count];
        Require(
            exec.MtpForward(
                *session, std::span(&next, 1),
                static_cast<std::int32_t>(
                    std::min<std::size_t>(count, exec.max_speculative()) - 1),
                {}, &error),
            error);
      }
    }
    return session;
  };
  // A rewound start: an eight-row verification kept to one row, so the
  // pass starts inside the rows that verification wrote (with KVarN, from
  // 250 inside a group its boundary flush quantized).
  const auto prepare = [&](std::uint32_t length, bool rewound) {
    auto session = prefill(length);
    if (rewound) {
      std::vector<std::int32_t> rows(8);
      for (std::uint32_t t = 0; t < rows.size(); ++t)
        rows[t] =
            static_cast<std::int32_t>(1 + (t * 104729U + 11U) % (vocab - 2));
      std::vector<float> logits(rows.size() * vocab);
      Require(exec.Forward(*session, rows, 8, logits.data(),
                           gpu::Executor::ForwardMode::kVerify, &error) &&
                  exec.Rollback(*session, 1, &error),
              error);
    }
    return session;
  };
  const auto argmax = [&](std::span<const float> row) {
    return static_cast<std::int32_t>(std::max_element(row.begin(), row.end()) -
                                     row.begin());
  };
  // Three greedy decode steps, then a full verification of eight rows.
  const auto continue_from = [&](gpu::Session& session, std::int32_t token) {
    std::vector<float> out, logits(vocab);
    for (int step = 0; step < 3; ++step) {
      Require(exec.Forward(session, std::span<const std::int32_t>(&token, 1), 1,
                           logits.data(), gpu::Executor::ForwardMode::kDecode,
                           &error),
              error);
      out.insert(out.end(), logits.begin(), logits.end());
      token = argmax(logits);
    }
    std::vector<std::int32_t> verify(8);
    for (std::uint32_t t = 0; t < verify.size(); ++t)
      verify[t] = static_cast<std::int32_t>(1 + (t * 7919U + 3U) % (vocab - 2));
    std::vector<float> rows(verify.size() * vocab);
    Require(exec.Forward(session, verify, 8, rows.data(),
                         gpu::Executor::ForwardMode::kVerify, &error) &&
                exec.Rollback(session, 8, &error),
            error);
    out.insert(out.end(), rows.begin(), rows.end());
    return out;
  };
  const ExecutorOracle oracle(f);
  bool equal = true;
  for (const auto [prompt, rewound] :
       {std::pair{40U, false}, std::pair{200U, false}, std::pair{250U, true}}) {
    q::ReferenceModel prefix(oracle.weights, nullptr, 512);
    for (unsigned t = 0; t < prompt; ++t)
      Require(prefix.Step(1 + (t * 2246822519U + 29U) % (vocab - 2), {}, {},
                          &error),
              error);
    if (rewound)
      Require(prefix.Step(12, {}, {}, &error), error);
    for (const std::uint32_t n : {20U, 9U, 64U}) {
      std::vector<std::int32_t> chain(n);
      for (std::uint32_t t = 0; t < n; ++t)
        chain[t] =
            static_cast<std::int32_t>(1 + (t * 40503U + prompt) % (vocab - 2));
      bool completed = false;
      for (std::uint32_t k = 0; !completed && k < 64; ++k) {
        const auto name = "prompt=" + std::to_string(prompt) +
                          (rewound ? " rewound" : "") +
                          " rows=" + std::to_string(n) + " cancel after " +
                          std::to_string(k) + " checks";
        auto wide = prepare(prompt, rewound);
        const auto position = wide->position();
        // The state every reader sees: a rewound start's kept row may still
        // be in the decode chain (the pass applies it before its batch).
        const auto before = Access::GdnState(*wide, c);
        const auto draft_before = Access::ReadState(*wide, c);
        std::uint32_t checks = 0;
        wide->SetCancellationCheck([&checks, k] { return ++checks > k; });
        std::string pass_error;
        const bool ok = exec.ForwardWide(*wide, chain, &pass_error);
        wide->SetCancellationCheck({});
        if (ok) {
          // Every check passed: the pass completed; larger k do too.
          completed = true;
          Require(exec.Rollback(*wide, n, &error), error);
          continue;
        }
        Require(wide->WidePassUndone(),
                name + ": the pass was not undone: " + pass_error);
        const auto after = Access::RawGdnState(*wide, c);
        equal =
            CompareBits(before.first, after.first,
                        name + " convolution history", c.SsmConvChannels()) &&
            equal;
        equal = CompareBits(before.second, after.second,
                            name + " recurrent state", c.ssm_head_dim) &&
                equal;
        const bool same_position = wide->position() == position;
        std::cout << (same_position ? "PASS " : "FAIL ") << name
                  << " position\n";
        equal = same_position && equal;
        // The draft block is untouched (its frontier, rows and residual).
        const auto draft_after = Access::ReadState(*wide, c);
        const bool same_draft =
            draft_after.k == draft_before.k &&
            draft_after.v == draft_before.v &&
            draft_after.pooled == draft_before.pooled &&
            draft_after.raw == draft_before.raw &&
            draft_after.position == draft_before.position &&
            draft_after.blocks == draft_before.blocks &&
            draft_after.residual_valid == draft_before.residual_valid;
        std::cout << (same_draft ? "PASS " : "FAIL ") << name
                  << " draft block state\n";
        equal = same_draft && equal;
        // No batch is pending: a rollback has nothing to cut back.
        const bool none_pending = !exec.Rollback(*wide, 1, &error);
        std::cout << (none_pending ? "PASS " : "FAIL ") << name
                  << " nothing pending\n";
        equal = none_pending && equal;
        auto reference = prepare(prompt, rewound);
        if (!rewound) {
          // The next draft, as the engine's catch-up proposes it from the
          // prompt's last trunk row and the next token.
          const auto last = prompt - (prompt - 1) / 64 * 64;
          const auto row = static_cast<std::int32_t>(
              std::min<std::size_t>(last, exec.max_speculative()) - 1);
          std::int32_t drafts[2] = {-1, -1};
          gpu::Session* sessions[2] = {reference.get(), wide.get()};
          for (int i = 0; i < 2; ++i)
            Require(exec.MtpForward(*sessions[i], std::span(&chain[0], 1), row,
                                    {.token = &drafts[i]}, &error),
                    error);
          const bool same_token = drafts[0] == drafts[1];
          std::cout << (same_token ? "PASS " : "FAIL ") << name
                    << " next draft token\n";
          equal = same_token && equal;
          const auto a = Access::ReadState(*reference, c);
          const auto b = Access::ReadState(*wide, c);
          const bool same_rows =
              a.k == b.k && a.v == b.v && a.position == b.position;
          std::cout << (same_rows ? "PASS " : "FAIL ") << name
                    << " draft block rows after the draft\n";
          equal = same_rows && equal;
        }
        const auto control = continue_from(*reference, chain[0]);
        const auto candidate = continue_from(*wide, chain[0]);
        auto cpu = prefix;
        auto token = chain[0];
        for (unsigned t = 0; t < 11; ++t) {
          if (t >= 3)
            token = 1 + ((t - 3) * 7919U + 3U) % (vocab - 2);
          const auto expected = oracle.Forward(cpu, std::span(&token, 1));
          const auto ordinary = std::span(control).subspan(t * vocab, vocab);
          const auto cancelled = std::span(candidate).subspan(t * vocab, vocab);
          Require(argmax(ordinary) == argmax(cancelled),
                  name + " continuation greedy");
          if (kvarn) {
            // Both histories contain the same lossy K4/V4 representation.
            // Measure the additional error of cancelling against the
            // uncancelled history.
            const auto base = RelativeL2(ordinary, expected.logits);
            const auto after = RelativeL2(cancelled, expected.logits);
            Require(after <= base + std::numeric_limits<float>::epsilon(),
                    name + " cancelled KVarN F32 error");
          } else {
            oracle.CheckRows(ordinary, expected.logits, vocab,
                             name + " uncancelled CPU");
            oracle.CheckRows(cancelled, expected.logits, vocab,
                             name + " cancelled CPU");
          }
          token = argmax(ordinary);
        }
      }
      Require(completed, "no cancellation point left the pass complete");
    }
  }
  Require(equal, "a cancelled wide verification was not undone exactly");
}

/// ReserveDecodeScratch moves the decode batch and wide verification storage
/// for max_copy_rows() out of DeferredScratchBytes, and later wide passes of
/// every segment count (9..64 rows) allocate none of it. The session's own
/// rollback rows are allocated by the slot before the pass, as an
/// earlier ordinary verification would.
void WideDecodeAllocations() {
  BeginCase("executor EXL3 wide verification allocates no device memory");
  MtpExecutorFixture f(64, 128, 6, true, 0, 512, 8);
  auto& exec = *f.exec;
  const auto vocab = f.config.vocab_size;
  using Access = gpu::ExecutorTestAccess;
  Require(exec.max_copy_rows() == 64, "fixture must allow 64-row copies");
  std::string error;
  const auto deferred = exec.DeferredScratchBytes();
  Require(exec.ReserveDecodeScratch(&error), error);
  Require(deferred - exec.DeferredScratchBytes() ==
              Access::ReservedDecodeBytes(exec),
          "reserved decode scratch left the deferred budget unbalanced");
  const auto reserved = Access::DecodeAllocations(exec);
  const auto reserved_deferred = exec.DeferredScratchBytes();
  Require(exec.ReserveDecodeScratch(&error), error);
  Require(Access::DecodeAllocations(exec) == reserved,
          "a second reservation allocated again");
  for (const std::uint32_t n : {9U, 16U, 17U, 25U, 40U, 64U}) {
    auto session =
        exec.CreateSession(gufo::core::SessionMode::kSpeculative, 512, &error);
    Require(session != nullptr, error);
    std::vector<std::int32_t> prompt(40);
    for (std::uint32_t t = 0; t < prompt.size(); ++t)
      prompt[t] =
          static_cast<std::int32_t>(1 + (t * 2246822519U + 29U) % (vocab - 2));
    std::vector<float> logits(vocab);
    Require(exec.Forward(*session, prompt, 1, logits.data(),
                         gpu::Executor::ForwardMode::kPrefill, &error) &&
                Access::ReserveRollbackRows(*session, exec.max_speculative(),
                                            &error),
            error);
    const auto session_bytes = session->AllocatedBytes();
    std::vector<std::int32_t> chain(n);
    for (std::uint32_t t = 0; t < n; ++t)
      chain[t] = static_cast<std::int32_t>(1 + (t * 40503U + n) % (vocab - 2));
    Require(exec.ForwardWide(*session, chain, &error) &&
                exec.Rollback(*session, n / 2, &error),
            error);
    const auto name = "rows=" + std::to_string(n);
    Require(Access::DecodeAllocations(exec) == reserved &&
                exec.DeferredScratchBytes() == reserved_deferred,
            name + ": wide pass allocated executor decode storage");
    Require(session->AllocatedBytes() == session_bytes,
            name + ": wide pass allocated session storage");
    std::cout << "PASS " << name << " no decode allocation\n";
  }
}
