// Session adaptation identity, `--lora` specs, the request `lora` member and
// the adapter registry's selection.

#include "src/core/adapt/session_adaptation.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/adapt/lora_registry.hpp"
#include "src/core/json.hpp"

namespace {

using gufo::adapt::LoraChoice;
using gufo::adapt::LoraIdentity;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

void IdentityCases() {
  const std::string directions(64, 'd');
  const std::string a(64, 'a'), b(64, 'b');
  // Without LoRA the identity is the directions identity itself, so cache
  // keys of abliteration-only and OFF sessions keep their bytes.
  Expect(gufo::adapt::SessionAdaptationIdentity(directions, {}) == directions,
         "no LoRA keeps the directions identity");
  Expect(gufo::adapt::SessionAdaptationIdentity({}, {}).empty(),
         "OFF stays empty");
  const std::vector<LoraIdentity> ab = {{a, 1.0f}, {b, 0.5f}};
  const std::vector<LoraIdentity> ba = {{b, 0.5f}, {a, 1.0f}};
  const std::vector<LoraIdentity> ab2 = {{a, 1.0f}, {b, 0.25f}};
  const auto id = gufo::adapt::SessionAdaptationIdentity({}, ab);
  Expect(id.size() == 64, "LoRA identity is 64 hex");
  Expect(id != gufo::adapt::SessionAdaptationIdentity({}, ba),
         "stacking order is part of the identity");
  Expect(id != gufo::adapt::SessionAdaptationIdentity({}, ab2),
         "scales are part of the identity");
  Expect(id != gufo::adapt::SessionAdaptationIdentity(directions, ab),
         "directions are part of the identity");
  // Pinned: persisted cache keys depend on these bytes.
  Expect(gufo::adapt::SessionAdaptationIdentity(
             {}, std::vector<LoraIdentity>{{a, 1.0f}}) ==
             "00e7f376ece5e2a712fdaed5201cfb7a4c0b96e39a50db8c95cd7255f6cf8e09",
         "pinned gufo-session-adapt-v1 identity: " +
             gufo::adapt::SessionAdaptationIdentity(
                 {}, std::vector<LoraIdentity>{{a, 1.0f}}));
}

void SpecCases() {
  std::string error;
  auto spec = gufo::adapt::ParseLoraSpec("fix=/models/a.gguf", &error);
  Expect(spec && spec->name == "fix" && spec->path == "/models/a.gguf" &&
             spec->scale == 1.0f,
         "name=path: " + error);
  spec = gufo::adapt::ParseLoraSpec("fix=/models/a.gguf:0.5", &error);
  Expect(spec && spec->path == "/models/a.gguf" && spec->scale == 0.5f,
         "name=path:scale");
  spec = gufo::adapt::ParseLoraSpec("x=C:/dir/peft", &error);
  Expect(spec && spec->path == "C:/dir/peft" && spec->scale == 1.0f,
         "a ':' not followed by a number belongs to the path");
  spec = gufo::adapt::ParseLoraSpec("x=dir:-2", &error);
  Expect(spec && spec->scale == -2.0f, "negative scale");
  Expect(!gufo::adapt::ParseLoraSpec("nopath", &error), "missing '='");
  Expect(!gufo::adapt::ParseLoraSpec("bad name=p", &error), "bad name");
  Expect(!gufo::adapt::ParseLoraSpec("x=:1", &error), "empty path");
  Expect(!gufo::adapt::ParseLoraSpec("x=p:17", &error), "scale too large");
  Expect(!gufo::adapt::ParseLoraSpec("x=p:inf", &error), "infinite scale");
}

std::optional<std::vector<LoraChoice>> Parse(std::string_view text,
                                             std::string* error) {
  return gufo::adapt::ParseLoraChoices(gufo::json::parse(text), error);
}

void RequestCases() {
  std::string error;
  auto c = Parse(R"("fix")", &error);
  Expect(c && c->size() == 1 && (*c)[0].name == "fix" && !(*c)[0].scale,
         "a bare name: " + error);
  c = Parse(R"({"name": "fix", "scale": 0.5})", &error);
  Expect(c && c->size() == 1 && (*c)[0].scale == 0.5f, "an object");
  c = Parse(R"(["a", {"name": "b", "scale": -1}])", &error);
  Expect(c && c->size() == 2 && (*c)[0].name == "a" && (*c)[1].scale == -1.0f,
         "stacking in order");
  c = Parse(R"(["a","b","c","d","e"])", &error);
  Expect(c && c->size() == 5 && c->back().name == "e",
         "five adapters in request order");
  c = Parse("[]", &error);
  Expect(c && c->empty(), "an empty array selects none");
  for (const auto* bad :
       {R"(["a", "a"])", R"(7)", R"({"name": "a", "scale": "1"})",
        R"({"name": "a", "scale": 17})", R"({"name": "a", "weight": 1})",
        R"({"scale": 1})", R"("bad name")", R"([["a"]])"}) {
    error.clear();
    Expect(!Parse(bad, &error) && !error.empty(),
           std::string("refused: ") + bad);
  }
}

void RegistryCases() {
  // No adapters: selection of none works, any name is unknown.
  const gufo::adapt::LoraRegistry empty;
  Expect(empty.Select({}).empty() && empty.Select({}).identity.empty(),
         "empty selection");
  bool threw = false;
  try {
    (void)empty.Select(std::vector<LoraChoice>{{"x", std::nullopt}});
  } catch (const std::invalid_argument& e) {
    threw = std::string(e.what()).find("none is loaded") != std::string::npos;
  }
  Expect(threw, "unknown adapter names the loaded set");
  threw = false;
  try {
    const std::vector<gufo::adapt::LoraSpec> specs = {{"x", "/nonexistent", 1}};
    const gufo::adapt::LoraRegistry registry(specs, nullptr);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  Expect(threw, "a model without a schema refuses --lora");
}

}  // namespace

int main() {
  IdentityCases();
  SpecCases();
  RequestCases();
  RegistryCases();
  std::cout << "session adaptation tests passed\n";
  return 0;
}
