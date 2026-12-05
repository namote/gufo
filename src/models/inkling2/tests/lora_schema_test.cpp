// Inkling 2 Mini LoRA schema: tensor and PEFT mapping, geometry, the hooked
// roles, and resolution of synthetic adapters onto it (dense and the stacked
// expert matrices).
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/adapt/lora_adapter.hpp"
#include "src/models/inkling2/adaptation.hpp"

namespace {

using gufo::adapt::ExpertGate;
using gufo::adapt::kGlobalLayer;
using gufo::adapt::LoraAdapter;
using gufo::adapt::LoraTarget;
using gufo::adapt::MatrixId;
using gufo::adapt::MatrixRole;
namespace ink = gufo::models::inkling2;

int failures = 0;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

LoraTarget Target(std::string tensor, std::uint32_t in, std::uint32_t out,
                  std::uint32_t rank, std::uint32_t experts,
                  std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(-1.0f, 1.0f);
  LoraTarget t;
  t.tensor = std::move(tensor);
  t.rank = rank;
  t.in = in;
  t.out = out;
  t.experts = experts;
  const std::size_t e = experts == 0 ? 1 : experts;
  t.a.resize(e * rank * in);
  t.b.resize(e * out * rank);
  for (auto& v : t.a)
    v = d(rng);
  for (auto& v : t.b)
    v = d(rng);
  return t;
}

void TestGeometry() {
  const ink::Inkling2Config c;
  const auto schema = ink::AdaptationSchemaFor(c);
  Expect(schema->architecture() == "inkling2_loop", "architecture");
  Expect(schema->layers() == 24 && schema->hidden() == 2304, "trunk");
  const auto* head = schema->FindTensor("output.weight");
  Expect(head && head->id == MatrixId{MatrixRole::kOutputHead, kGlobalLayer} &&
             head->in == 2304 && head->out == c.n_vocab && head->adaptable,
         "head covers every stored row");
  const auto* q = schema->FindTensor("blk.5.attn_q.weight");
  Expect(q && q->in == 2304 && q->out == 3072 && q->adaptable, "attn_q");
  const auto* k = schema->FindTensor("blk.0.attn_k.weight");
  const auto* v = schema->FindTensor("blk.23.attn_v.weight");
  Expect(k && v && k->out == 1024 && v->out == 1024, "attn_k / attn_v");
  const auto* g = schema->FindTensor("blk.7.attn_gate.weight");
  Expect(g && g->id.role == MatrixRole::kAttnGate && g->out == 3072,
         "attn_gate");
  const auto* o = schema->FindTensor("blk.7.attn_output.weight");
  Expect(o && o->in == 3072 && o->out == 2304 && o->adaptable, "attn_output");
  const auto* gu = schema->FindTensor("blk.11.ffn_gate_up_exps.weight");
  Expect(gu && gu->id == MatrixId{MatrixRole::kExpertGateUp, 11} &&
             gu->in == 2304 && gu->out == 2 * 1152 && gu->experts == 128 &&
             gu->gate == ExpertGate::kWeightAfterDown && gu->adaptable,
         "fused expert gate|up");
  const auto* down = schema->FindTensor("blk.11.ffn_down_exps.weight");
  Expect(down && down->in == 1152 && down->out == 2304 &&
             down->experts == 128 && down->adaptable,
         "expert down");
  for (const char* none :
       {"blk.0.attn_rel.weight", "blk.0.attn_sink_proj.weight",
        "blk.5.attn_k_conv_proj.weight", "blk.0.ffn_gate_inp.weight",
        "token_embd.weight", "blk.24.attn_q.weight"})
    Expect(schema->FindTensor(none) == nullptr, none);
  for (const auto& m : schema->matrices())
    Expect(m.adaptable == ink::LoraHooked(m.id.role), m.tensor);
  Expect(!ink::LoraHooked(MatrixRole::kRouter) &&
             !ink::LoraHooked(MatrixRole::kExpertGate) &&
             !ink::LoraHooked(MatrixRole::kEmbedding),
         "unhooked roles");
}

void TestPeft() {
  const auto schema = ink::AdaptationSchemaFor(ink::Inkling2Config{});
  const auto name = [&](std::string_view module) -> std::string {
    const auto t = schema->FindPeftModule(module);
    return t ? schema->matrices()[t->matrix].tensor : std::string{};
  };
  Expect(name("model.llm.unembed") == "output.weight", "PEFT unembed");
  Expect(name("model.llm.layers.3.attn.wq_du") == "blk.3.attn_q.weight",
         "PEFT wq_du");
  Expect(name("model.llm.layers.3.attn.wk_dv") == "blk.3.attn_k.weight",
         "PEFT wk_dv");
  Expect(name("model.llm.layers.3.attn.wv_dv") == "blk.3.attn_v.weight",
         "PEFT wv_dv");
  Expect(name("model.llm.layers.9.attn.gate_attn") == "blk.9.attn_gate.weight",
         "PEFT gate_attn");
  Expect(name("model.llm.layers.9.attn.wo_ud") == "blk.9.attn_output.weight",
         "PEFT wo_ud");
  Expect(name("model.llm.layers.9.attn.wr_du").empty(), "PEFT wr_du refused");
}

void TestResolve() {
  const auto schema = ink::AdaptationSchemaFor(ink::Inkling2Config{});
  LoraAdapter adapter;
  adapter.identity = std::string(64, 'b');
  adapter.targets.push_back(Target("blk.5.attn_q.weight", 2304, 3072, 4, 0, 1));
  adapter.targets.push_back(
      Target("blk.6.ffn_gate_up_exps.weight", 2304, 2304, 2, 128, 3));
  adapter.targets.push_back(
      Target("blk.6.ffn_down_exps.weight", 1152, 2304, 2, 128, 5));
  std::string error;
  const auto resolved = gufo::adapt::ResolveLora(adapter, *schema, &error);
  Expect(resolved && resolved->size() == 3, "resolve: " + error);
  LoraAdapter bad;
  bad.identity = adapter.identity;
  bad.targets.push_back(
      Target("blk.6.ffn_down_exps.weight", 1152, 2304, 2, 64, 7));
  Expect(!gufo::adapt::ResolveLora(bad, *schema, &error),
         "expert count mismatch refused");
  LoraAdapter router;
  router.identity = adapter.identity;
  router.targets.push_back(
      Target("blk.0.ffn_gate_inp.weight", 2304, 128, 2, 0, 9));
  Expect(!gufo::adapt::ResolveLora(router, *schema, &error),
         "the router is refused");
}

}  // namespace

int main() {
  TestGeometry();
  TestPeft();
  TestResolve();
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "inkling2_lora_schema_test: ok\n";
  return 0;
}
