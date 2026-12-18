// The tool dialects' own rules: the named-JSON scan (extent, streaming
// prefixes, malformed calls) and the rules each form supplies to scanners.
// The tagged form is covered through the serving tests.

#include "src/core/chat/tool_dialect.hpp"

#include <iostream>
#include <string>
#include <string_view>

namespace {

using gufo::tokenization::ToolCallSyntax;
using gufo::tokenization::ToolDialect;
using gufo::tokenization::ToolFormat;

int failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

const ToolDialect& Named() {
  return ToolDialect::Of(ToolFormat::kNamedJson);
}

void TestNamedCall() {
  const std::string first =
      R"([TOOL_CALLS]get_weather[ARGS]{"city": "Pa}ris\"", "n": [1, {"a": 2}]})";
  const std::string second = R"([TOOL_CALLS]noop[ARGS]{})";
  const std::string text = first + second + " tail";
  const auto scan = Named().Scan(text);
  Check(scan.matched && scan.call && scan.call->complete &&
            scan.call->arguments == ToolCallSyntax::Arguments::kJsonObject &&
            scan.call->name == "get_weather" &&
            scan.call->json_payload == first.substr(first.find('{')) &&
            scan.end == first.size() && scan.progress == first.size(),
        "a call ends where its object closes; braces in strings are data");
  const auto next = Named().Scan(std::string_view(text).substr(scan.end));
  Check(next.call && next.call->complete && next.call->name == "noop" &&
            next.call->json_payload == "{}" && next.end == second.size(),
        "a second call repeats the opener");
  // Whitespace between [ARGS] and the object is layout.
  const auto spaced = Named().Scan("[TOOL_CALLS] f [ARGS] \n{}");
  Check(spaced.call && spaced.call->complete && spaced.call->name == "f" &&
            spaced.call->json_payload == "{}",
        "name and object framing whitespace is trimmed");
}

void TestNamedPrefixes() {
  const std::string call = R"([TOOL_CALLS]f[ARGS]{"s": "x}y", "o": {}})";
  for (std::size_t size = 0; size < call.size(); ++size) {
    const auto prefix = std::string_view(call).substr(0, size);
    const auto scan = Named().Scan(prefix);
    const bool open_marker =
        size < ToolDialect::Of(ToolFormat::kNamedJson).call_open().size();
    Check(
        open_marker ? !scan.matched
                    : scan.matched && (!scan.call || !scan.call->complete) &&
                          scan.progress == prefix.size(),
        "an unfinished call owns the rest of the text: " + std::string(prefix));
  }
  Check(Named().Scan(call).call->complete, "the whole call completes");
}

void TestNamedMalformed() {
  const auto not_object = Named().Scan("[TOOL_CALLS]f[ARGS]text[TOOL_CALLS]");
  Check(
      not_object.matched && !not_object.call &&
          not_object.progress == std::string_view("[TOOL_CALLS]f[ARGS]").size(),
      "arguments that are not an object resume after [ARGS]");
  const auto unnamed = Named().Scan("[TOOL_CALLS][ARGS]{}");
  Check(unnamed.matched && !unnamed.call &&
            unnamed.progress == std::string_view("[TOOL_CALLS][ARGS]").size(),
        "a call without a name is not a call");
  const auto restarted = Named().Scan("[TOOL_CALLS]f[TOOL_CALLS]g[ARGS]{}");
  Check(restarted.matched && !restarted.call &&
            restarted.progress == Named().call_open().size(),
        "a name never spans another opener");
  Check(!Named().Scan("text [TOOL_CALLS]f[ARGS]{}").matched,
        "a scan starts at its opener");
  // The scan finds the extent; the caller decides whether it is JSON.
  const auto invalid = Named().Scan(R"([TOOL_CALLS]f[ARGS]{"a": })");
  Check(invalid.call && invalid.call->complete &&
            invalid.call->json_payload == R"({"a": })",
        "balanced but invalid JSON is left to the caller");
}

void TestRules() {
  const auto& json = ToolDialect::Of(ToolFormat::kJson);
  const auto& tagged = ToolDialect::Of(ToolFormat::kTaggedParameters);
  const auto& named = Named();
  Check(json.format() == ToolFormat::kJson &&
            tagged.format() == ToolFormat::kTaggedParameters &&
            named.format() == ToolFormat::kNamedJson,
        "each form has its dialect");
  Check(json.call_open() == "<tool_call>" &&
            tagged.call_open() == "<tool_call>" &&
            named.call_open() == "[TOOL_CALLS]",
        "call openers");
  Check(tagged.reasoning_call_open() == "<tool_call>\n<function=" &&
            json.reasoning_call_open().empty() &&
            named.reasoning_call_open().empty(),
        "only the tagged header ends reasoning implicitly");
  Check(!json.incremental() && tagged.incremental() && named.incremental(),
        "native forms report calls while generating");
  Check(!json.instruction().empty() && tagged.instruction().empty() &&
            named.instruction().empty(),
        "only the server's own form is taught by instruction");
  Check(named.closers().size() == 1 && named.closers().front() == "</invoke>",
        "the named form echoes no closer of its own");
  const auto envelope =
      json.Scan(R"(<tool_call>{"name":"f","arguments":{}}</tool_call>)");
  Check(
      envelope.call && envelope.call->complete &&
          envelope.call->arguments == ToolCallSyntax::Arguments::kJsonEnvelope,
      "the JSON envelope scans as before");
}

}  // namespace

int main() {
  TestNamedCall();
  TestNamedPrefixes();
  TestNamedMalformed();
  TestRules();
  if (failures)
    std::cerr << failures << " failure(s)\n";
  return failures ? 1 : 0;
}
