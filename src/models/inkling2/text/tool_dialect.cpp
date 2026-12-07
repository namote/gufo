#include "src/models/inkling2/text/tool_dialect.hpp"

namespace inkling2::text::dialect {

void ScanToolCalls(std::string_view text, bool partial,
                   std::vector<Call>* calls,
                   gufo::tokenization::ToolCallSpans* spans) {
  gufo::tokenization::ScanNamedToolBlocks(text, kBlockDialect, partial, calls,
                                          spans);
}

ParsedOutput ParseAssistantOutput(std::string_view text) {
  ParsedOutput out;
  std::size_t p = 0;
  const auto trim_end = [&] {
    if (text.substr(p).starts_with(kEndSampling))
      p = text.size();
  };
  while (p < text.size()) {
    trim_end();
    if (p >= text.size())
      break;
    if (!text.substr(p).starts_with(kHeader)) {
      // stray text outside any block is content
      const auto next = text.find(kHeader, p);
      const auto stop = next == std::string_view::npos ? text.size() : next;
      auto piece = text.substr(p, stop - p);
      if (const auto es = piece.find(kEndSampling);
          es != std::string_view::npos)
        piece = piece.substr(0, es);
      out.content.append(piece);
      p = stop;
      continue;
    }
    const std::size_t body = p + kHeader.size();
    if (text.substr(body).starts_with(kThinking) ||
        text.substr(body).starts_with(kContentText)) {
      const bool think = text.substr(body).starts_with(kThinking);
      const std::size_t start =
          body + (think ? kThinking.size() : kContentText.size());
      auto e = text.find(kEndMessage, start);
      std::string_view piece;
      if (e == std::string_view::npos) {
        piece = text.substr(start);
        if (const auto es = piece.find(kEndSampling);
            es != std::string_view::npos)
          piece = piece.substr(0, es);
        out.truncated = true;
        p = text.size();
      } else {
        piece = text.substr(start, e - start);
        p = e + kEndMessage.size();
      }
      (think ? out.reasoning : out.content).append(piece);
      continue;
    }
    std::vector<Call> calls;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    ScanToolCalls(text.substr(p), false, &calls, &spans);
    if (!spans.empty() && spans.front().first == 0) {
      const auto& sp = spans.front();
      const std::string_view blk = text.substr(p, sp.second);
      // arguments exactly as written: between "args": and the closing "}" + end
      const auto a = blk.find(",\"args\":", blk.find(kInvokeJson));
      const auto args =
          blk.substr(a + 8, blk.size() - kEndMessage.size() - 1 - (a + 8));
      out.tool_calls.push_back({calls.front().name, std::string(args)});
      p += sp.second;
      continue;
    }
    // an unparsable block: keep it as content so nothing is lost
    out.truncated = true;
    out.content.append(text.substr(p));
    p = text.size();
  }
  return out;
}

}  // namespace inkling2::text::dialect
