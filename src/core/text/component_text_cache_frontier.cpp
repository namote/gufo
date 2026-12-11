// Component cache prompt alignment: the text matching that aligns a
// prompt to the live frontier it continues.
#include "src/core/text/component_text_cache.hpp"
#include "src/core/text/component_text_cache_impl.hpp"

namespace gufo::server {

namespace {
// Unicode White_Space and the separators Python's str.strip also removes:
// what chat templates trim from the ends of message content.
bool TrimmedWhitespace(std::string_view text) {
  if (text.empty())
    return false;
  for (std::size_t i = 0; i < text.size();) {
    const auto lead = static_cast<unsigned char>(text[i]);
    char32_t cp = lead;
    std::size_t length = 1;
    if (lead >= 0x80) {
      // No whitespace needs four bytes.
      if ((lead & 0xE0) == 0xC0) {
        cp = lead & 0x1F;
        length = 2;
      } else if ((lead & 0xF0) == 0xE0) {
        cp = lead & 0x0F;
        length = 3;
      } else {
        return false;
      }
      if (i + length > text.size())
        return false;
      for (std::size_t k = 1; k < length; ++k) {
        const auto next = static_cast<unsigned char>(text[i + k]);
        if ((next & 0xC0) != 0x80)
          return false;
        cp = (cp << 6) | (next & 0x3F);
      }
    }
    if (!((cp >= 0x09 && cp <= 0x0D) || cp == 0x20 ||
          (cp >= 0x1C && cp <= 0x1F) || cp == 0x85 || cp == 0xA0 ||
          cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
          cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000))
      return false;
    i += length;
  }
  return true;
}

struct FrontierEnd {
  // Prompt tokens the frontier's text covers.
  std::size_t prompt{};
  // Bytes of the last of them past the frontier's end, when it ends inside
  // one, as a reply cut off by the token limit can.
  std::string partial;
  // Frontier tokens matched: all of them, or fewer when the whole prompt is
  // the text of a frontier prefix (a repeat or a retry of the request that
  // left the frontier, whose answer follows in it).
  std::size_t frontier{};
  // From here on (prompt, frontier) both sides have the same tokens.
  std::size_t synced_prompt{}, synced_frontier{};
};

// Where a chat template may have trimmed whitespace from a reply in
// `frontier`: at the start of a reply, or at its end or before its final
// (end-of-turn) token. Without a template nothing was trimmed.
struct TrimEdges {
  std::span<const std::size_t> starts, ends;
};

// Where the text of all of `frontier` ends in `prompt`; or, when the prompt
// ends first on a boundary of both, the frontier prefix whose text is the
// whole prompt; or nothing when the texts differ first. Only tokens past an ID
// mismatch are decoded; equal IDs at a shared boundary are skipped as they are.
// Control tokens (template framing such as <|im_end|>) match only by identical
// ID: a client's content may spell one in ordinary tokens, and bytes never
// match across them. The template trims whitespace around message content, so
// frontier whitespace the prompt lacks matches only at the edges of a reply,
// where the frontier ends or both continue with the same token. Whitespace a
// client removed elsewhere is an edit.
std::optional<FrontierEnd> FrontierTextEnd(
    std::span<const ContinuationToken> frontier,
    std::span<const ContinuationToken> prompt, std::size_t common,
    const TextModelRunner& runner, TrimEdges edges) {
  // The bytes of an ordinary token; nothing for a control token.
  const auto piece =
      [&](ContinuationToken token) -> std::optional<std::string> {
    if (runner.IsControlToken(token))
      return std::nullopt;
    return runner.Decode(std::span<const ContinuationToken>(&token, 1));
  };
  std::size_t f = common, p = common;
  // The last boundary both sides share.
  std::size_t synced_p = common, synced_f = common;
  // Bytes one side has consumed past the other's last token boundary.
  std::string ahead;
  bool frontier_ahead = false;
  for (;;) {
    if (ahead.empty()) {
      if (f == frontier.size())
        return FrontierEnd{p, {}, f, synced_p, synced_f};
      if (p == prompt.size())
        return FrontierEnd{p, {}, f, synced_p, synced_f};
      if (frontier[f] == prompt[p]) {
        ++f;
        ++p;
        continue;
      }
      auto first_piece = piece(frontier[f++]);
      if (!first_piece || first_piece->empty())
        return std::nullopt;
      ahead = std::move(*first_piece);
      frontier_ahead = true;
    }
    const auto lagging = frontier_ahead ? prompt : frontier;
    auto& at = frontier_ahead ? p : f;
    if (at == lagging.size()) {
      if (frontier_ahead)
        return std::nullopt;
      return FrontierEnd{p, std::move(ahead), f, synced_p, synced_f};
    }
    // A control token never matches bytes; only trimmed whitespace before
    // it (below) or an identical ID resumes the match.
    const auto next = piece(lagging[at++]);
    const auto n = next ? std::min(ahead.size(), next->size()) : 0;
    if (!next || next->empty() || ahead.compare(0, n, *next, 0, n) != 0) {
      --at;
      if (!frontier_ahead || !TrimmedWhitespace(ahead))
        return std::nullopt;
      // `ahead` is the rest of frontier token f - 1; all of it when the
      // whitespace starts at that token.
      const auto first = f - 1;
      const bool whole = ahead.size() == piece(frontier[first])->size();
      while (f < frontier.size() && frontier[f] != prompt[p]) {
        const auto skipped = piece(frontier[f]);
        if (!skipped || !TrimmedWhitespace(*skipped))
          break;
        ++f;
      }
      if (f < frontier.size() && frontier[f] != prompt[p])
        return std::nullopt;
      if (std::ranges::find(edges.ends, f) == edges.ends.end() &&
          (!whole ||
           std::ranges::find(edges.starts, first) == edges.starts.end()))
        return std::nullopt;
      ahead.clear();
      synced_p = p;
      synced_f = f;
      continue;
    }
    if (next->size() <= ahead.size()) {
      ahead.erase(0, n);
      if (ahead.empty()) {
        synced_p = p;
        synced_f = f;
      }
    } else {
      ahead = next->substr(n);
      frontier_ahead = !frontier_ahead;
    }
  }
}
}  // namespace

bool ComponentTextCache::AlignToLiveFrontier(
    std::vector<ContinuationToken>& prompt, std::size_t& stable,
    std::size_t keep, std::size_t max_tokens, bool trimmed) const {
  // Idle text-only frontiers the prompt leaves token for token, copied under
  // the lock; their text is compared outside it, so decoding long replies
  // never blocks Acquire, Commit or publication lookups.
  struct Candidate {
    const Impl::Entry* entry;
    cache::IndexEntryId live;
    std::vector<ContinuationToken> tokens;
    std::vector<std::size_t> starts, ends;
    std::size_t common;
  };
  std::vector<Candidate> candidates;
  // The prompt is a token prefix of an idle frontier: it repeats tokens the
  // cache executed, so no frontier prefix replaces them.
  bool executed = false;
  {
    const std::lock_guard lock(impl_->mutex);
    for (const auto& entry : impl_->entries) {
      const auto& frontier = entry->live_tokens;
      // Positions of image inputs would move with the rewrite.
      if (!entry->live || entry->busy || frontier.empty() ||
          !entry->live_input.Matches(Inputs(frontier.size(), nullptr),
                                     frontier.size()))
        continue;
      const auto common = static_cast<std::size_t>(
          std::ranges::mismatch(frontier, prompt).in1 - frontier.begin());
      // The prompt already continues this frontier token for token.
      if (common == frontier.size())
        return false;
      executed |= common == prompt.size();
      // `keep` leading tokens (a shared system prefix) must stay as they are.
      if (common == 0 || common < keep)
        continue;
      candidates.push_back(
          {entry.get(), *entry->live, frontier,
           trimmed ? entry->reply_starts : std::vector<std::size_t>{},
           trimmed ? entry->reply_ends : std::vector<std::size_t>{}, common});
    }
  }
  // Longest frontier first: the first whose whole text the prompt repeats
  // is used. Failing that, the first whose prefix is the whole prompt's
  // text: a repeat (or retry) of the request that left that frontier gets
  // the tokens that request ran, so it restores that request's states
  // (its held prompt end, its disk prompt end) and answers as it did,
  // whichever frontier of its conversation is still live.
  std::ranges::stable_sort(candidates, std::ranges::greater{},
                           [](const Candidate& c) { return c.tokens.size(); });
  struct Prefix {
    const Candidate* candidate;
    std::size_t frontier;
  };
  std::optional<Prefix> prefix;
  for (const auto& candidate : candidates) {
    const auto& frontier = candidate.tokens;
    auto end =
        FrontierTextEnd(frontier, prompt, candidate.common, *impl_->runner,
                        TrimEdges{candidate.starts, candidate.ends});
    if (end && end->frontier < frontier.size()) {
      // Only a prefix that rewrites tokens (past `common`), whose tokens
      // from the stable boundary on are the prompt's own.
      if (!prefix && !executed && end->frontier > candidate.common &&
          (stable == 0 || stable >= end->synced_prompt) &&
          end->frontier < max_tokens)
        prefix = Prefix{&candidate, end->frontier};
      continue;
    }
    if (!end || (stable != 0 && stable < end->prompt))
      continue;
    std::vector<ContinuationToken> rest;
    if (!end->partial.empty()) {
      // A fragment that does not tokenize back to its own bytes (a split
      // UTF-8 sequence, say) cannot follow the frontier, nor one that
      // tokenizes to a control token.
      try {
        rest = impl_->runner->Tokenize(end->partial);
      } catch (const std::exception&) {
        continue;
      }
      if (rest.empty() || impl_->runner->Decode(rest) != end->partial ||
          std::ranges::any_of(rest, [&](ContinuationToken token) {
            return impl_->runner->IsControlToken(token);
          }))
        continue;
    }
    if (frontier.size() + rest.size() + (prompt.size() - end->prompt) >=
        max_tokens)
      continue;
    {
      // The frontier must still be the same idle one.
      const std::lock_guard lock(impl_->mutex);
      const auto* entry = candidate.entry;
      if (!entry->live || *entry->live != candidate.live || entry->busy ||
          entry->live_tokens.size() != frontier.size())
        return false;
    }
    const auto seam = end->prompt;
    if (Logger::Enabled(LogLevel::kDebug))
      Logger::Debug("cache",
                    "event=frontier_aligned frontier_tokens=" +
                        std::to_string(frontier.size()) +
                        " prompt_seam=" + std::to_string(seam) +
                        " split_tokens=" + std::to_string(rest.size()) +
                        " prompt_tokens=" + std::to_string(prompt.size()));
    if (stable != 0)
      stable = stable - seam + frontier.size() + rest.size();
    std::vector<ContinuationToken> aligned;
    aligned.reserve(frontier.size() + rest.size() + prompt.size() - seam);
    aligned.assign(frontier.begin(), frontier.end());
    aligned.insert(aligned.end(), rest.begin(), rest.end());
    aligned.insert(aligned.end(), prompt.begin() + seam, prompt.end());
    prompt = std::move(aligned);
    return true;
  }
  if (!prefix)
    return false;
  const auto& candidate = *prefix->candidate;
  {
    const std::lock_guard lock(impl_->mutex);
    const auto* entry = candidate.entry;
    if (!entry->live || *entry->live != candidate.live || entry->busy ||
        entry->live_tokens.size() != candidate.tokens.size())
      return false;
  }
  if (Logger::Enabled(LogLevel::kDebug))
    Logger::Debug("cache",
                  "event=frontier_prefix_aligned frontier_tokens=" +
                      std::to_string(candidate.tokens.size()) +
                      " aligned_tokens=" + std::to_string(prefix->frontier) +
                      " prompt_tokens=" + std::to_string(prompt.size()));
  // Past the last boundary the two share, tokens correspond one to one.
  if (stable != 0)
    stable = stable + prefix->frontier - prompt.size();
  prompt.assign(
      candidate.tokens.begin(),
      candidate.tokens.begin() + static_cast<std::ptrdiff_t>(prefix->frontier));
  return true;
}
ComponentTextCache::Lease::Lease(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
}  // namespace gufo::server
