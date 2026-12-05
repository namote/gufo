// Qwen3.8-27B LoRA schema: tensor and PEFT mapping, geometry per layer kind,
// the hooked roles, resolution of synthetic adapters onto it, and the fold of
// a prism-rotated input group into A (A' (H·D·x) == A x).
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/adapt/lora_adapter.hpp"
#include "src/core/adapt/lora_reference.hpp"
#include "src/core/quant/rotation.hpp"
#include "src/models/qwen/adaptation.hpp"

namespace {

using gufo::adapt::kGlobalLayer;
using gufo::adapt::LoraAdapter;
using gufo::adapt::LoraTarget;
using gufo::adapt::MatrixId;
using gufo::adapt::MatrixRole;
namespace qwen = gufo::models::qwen;

int failures = 0;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

// A small Qwen3.5-shaped configuration: layers 3 and 7 are full attention.
qwen::ModelConfig SmallConfig() {
  qwen::ModelConfig c;
  c.architecture = "qwen35";
  c.num_layers = 8;
  c.hidden_size = 256;
  c.intermediate_size = 384;
  c.num_attention_heads = 4;
  c.num_key_value_heads = 2;
  c.head_dim = 64;
  c.vocab_size = 1000;
  c.full_attention_interval = 4;
  c.ssm_group_count = 2;
  c.ssm_time_step_rank = 4;
  c.ssm_state_size = 64;
  c.ssm_inner_size = 256;
  return c;
}

std::vector<float> Random(std::size_t n, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(-1.0f, 1.0f);
  std::vector<float> v(n);
  for (auto& x : v)
    x = d(rng);
  return v;
}

LoraTarget Target(std::string tensor, std::uint32_t in, std::uint32_t out,
                  std::uint32_t rank, std::uint32_t seed) {
  LoraTarget t;
  t.tensor = std::move(tensor);
  t.rank = rank;
  t.in = in;
  t.out = out;
  t.scale = 0.5f;
  t.a = Random(std::size_t{rank} * in, seed);
  t.b = Random(std::size_t{out} * rank, seed + 1);
  return t;
}

void TestGeometry() {
  const auto c = SmallConfig();
  const auto schema = qwen::AdaptationSchemaFor(c);
  Expect(schema->architecture() == "qwen35", "architecture");
  Expect(qwen::IsFullAttentionLayer(c, 3) && !qwen::IsFullAttentionLayer(c, 2),
         "layer kinds");
  const auto* head = schema->FindTensor("output.weight");
  Expect(head && head->id == MatrixId{MatrixRole::kOutputHead, kGlobalLayer} &&
             head->in == 256 && head->out == 1000 && head->adaptable,
         "head");
  const auto* q = schema->FindTensor("blk.3.attn_q.weight");
  Expect(q && q->out == 2 * c.AttentionSize() && q->in == 256 && q->adaptable,
         "attn_q carries the gate rows");
  const auto* k = schema->FindTensor("blk.7.attn_k.weight");
  Expect(k && k->out == 2 * 64, "attn_k");
  const auto* o = schema->FindTensor("blk.3.attn_output.weight");
  Expect(o && o->in == c.AttentionSize() && o->out == 256, "attn_output");
  Expect(schema->FindTensor("blk.2.attn_q.weight") == nullptr,
         "no attention tensor in a DeltaNet layer");
  const auto* qkv = schema->FindTensor("blk.0.attn_qkv.weight");
  Expect(qkv && qkv->out == c.SsmQkvSize() && qkv->adaptable, "attn_qkv");
  const auto* z = schema->FindTensor("blk.0.attn_gate.weight");
  Expect(z && z->out == c.ssm_inner_size, "attn_gate");
  const auto* alpha = schema->FindTensor("blk.1.ssm_alpha.weight");
  const auto* beta = schema->FindTensor("blk.1.ssm_beta.weight");
  Expect(alpha && beta && alpha->out == 4 && beta->out == 4 &&
             alpha->id.role == MatrixRole::kSsmAlpha &&
             beta->id.role == MatrixRole::kSsmBeta,
         "alpha/beta");
  const auto* ssm_out = schema->FindTensor("blk.2.ssm_out.weight");
  Expect(ssm_out && ssm_out->in == c.ssm_inner_size && ssm_out->adaptable,
         "ssm_out");
  Expect(schema->FindTensor("blk.3.ssm_out.weight") == nullptr,
         "no DeltaNet tensor in an attention layer");
  const auto* down = schema->FindTensor("blk.5.ffn_down.weight");
  Expect(down && down->in == 384 && down->out == 256 && down->adaptable,
         "ffn_down");
  Expect(schema->FindTensor("token_embd.weight") == nullptr,
         "embeddings are not in the schema");
  // Every listed matrix is hooked.
  for (const auto& m : schema->matrices())
    Expect(m.adaptable == qwen::LoraHooked(m.id.role), m.tensor);
  Expect(!qwen::LoraHooked(MatrixRole::kEmbedding) &&
             !qwen::LoraHooked(MatrixRole::kExpertDown),
         "unhooked roles");
}

void TestPeft() {
  const auto schema = qwen::AdaptationSchemaFor(SmallConfig());
  const auto head = schema->FindPeftModule("lm_head");
  Expect(head && schema->matrices()[head->matrix].tensor == "output.weight",
         "PEFT lm_head");
  for (const char* prefix : {"model.layers.", "model.language_model.layers."}) {
    const std::string p = prefix;
    const auto q = schema->FindPeftModule(p + "3.self_attn.q_proj");
    Expect(q && schema->matrices()[q->matrix].tensor == "blk.3.attn_q.weight",
           "PEFT q_proj");
    const auto o = schema->FindPeftModule(p + "7.self_attn.o_proj");
    Expect(
        o && schema->matrices()[o->matrix].tensor == "blk.7.attn_output.weight",
        "PEFT o_proj");
    const auto up = schema->FindPeftModule(p + "0.mlp.up_proj");
    Expect(up && schema->matrices()[up->matrix].tensor == "blk.0.ffn_up.weight",
           "PEFT up_proj");
  }
  // DeltaNet modules need the GGUF conversion (value-head reordering).
  Expect(!schema->FindPeftModule("model.layers.0.linear_attn.out_proj"),
         "PEFT linear_attn is refused");
  Expect(!schema->FindPeftModule("model.layers.0.linear_attn.in_proj_qkv"),
         "PEFT in_proj_qkv is refused");
}

void TestResolve() {
  const auto c = SmallConfig();
  const auto schema = qwen::AdaptationSchemaFor(c);
  LoraAdapter adapter;
  adapter.identity = std::string(64, 'a');
  adapter.targets.push_back(Target("output.weight", 256, 1000, 8, 1));
  adapter.targets.push_back(Target("blk.3.attn_q.weight", 256, 512, 4, 3));
  adapter.targets.push_back(
      Target("blk.0.attn_qkv.weight", 256, c.SsmQkvSize(), 4, 5));
  adapter.targets.push_back(Target("blk.0.ssm_beta.weight", 256, 4, 2, 7));
  adapter.targets.push_back(Target("blk.5.ffn_down.weight", 384, 256, 16, 9));
  std::string error;
  const auto resolved = gufo::adapt::ResolveLora(adapter, *schema, &error);
  Expect(resolved && resolved->size() == 5, "resolve: " + error);
  // Wrong geometry is refused.
  LoraAdapter bad;
  bad.identity = adapter.identity;
  bad.targets.push_back(Target("blk.5.ffn_down.weight", 256, 256, 4, 11));
  Expect(!gufo::adapt::ResolveLora(bad, *schema, &error),
         "mismatched geometry refused");
  // A matrix the model does not have is refused.
  LoraAdapter missing;
  missing.identity = adapter.identity;
  missing.targets.push_back(Target("blk.2.attn_q.weight", 256, 512, 4, 13));
  Expect(!gufo::adapt::ResolveLora(missing, *schema, &error),
         "missing tensor refused");
}

void TestRotationFold() {
  constexpr std::uint32_t kIn = 256, kRank = 3, kOut = 5;
  auto t = Target("blk.0.ffn_up.weight", kIn, kOut, kRank, 21);
  std::vector<std::uint32_t> signs(gufo::quant::rotation::PackedSignWords(kIn));
  std::mt19937 rng(5);
  for (auto& w : signs)
    w = rng();
  const auto x = Random(kIn, 31);
  std::vector<float> rotated = x;
  gufo::quant::rotation::RotateRow(rotated, signs);
  std::vector<float> plain(kOut, 0.0f), folded_y(kOut, 0.0f);
  gufo::adapt::LoraDeltaRows(t, 1.0f, x, plain, 1);
  auto folded = t;
  Expect(qwen::FoldLoraInputRotation(folded.a, kRank, kIn, signs.data()),
         "fold");
  gufo::adapt::LoraDeltaRows(folded, 1.0f, rotated, folded_y, 1);
  for (std::uint32_t o = 0; o < kOut; ++o)
    Expect(std::fabs(plain[o] - folded_y[o]) <=
               1e-4f * (1.0f + std::fabs(plain[o])),
           "folded A on rotated rows equals A on plain rows");
  Expect(!qwen::FoldLoraInputRotation(folded.a, kRank, 200, signs.data()),
         "width not a multiple of 128 refused");
  Expect(qwen::FoldLoraInputRotation(folded.a, kRank, kIn, nullptr),
         "plain input folds nothing");

  // Which group each role reads.
  gufo::models::QwenModelWeights weights;
  weights.config = SmallConfig();
  weights.layers.resize(8);
  const std::uint32_t a = 1, b = 2, cc = 3, d = 4, e = 5;
  weights.layers[0].rotation = {&a, &b, nullptr, &d, &e};
  weights.layers[3].rotation = {&a, nullptr, &cc, &d, &e};
  Expect(
      qwen::LoraInputSigns(weights, {MatrixRole::kAttnQkv, 0}) == &a &&
          qwen::LoraInputSigns(weights, {MatrixRole::kSsmBeta, 0}) == &a &&
          qwen::LoraInputSigns(weights, {MatrixRole::kSsmOut, 0}) == &b &&
          qwen::LoraInputSigns(weights, {MatrixRole::kAttnOut, 3}) == &cc &&
          qwen::LoraInputSigns(weights, {MatrixRole::kFfnGate, 3}) == &d &&
          qwen::LoraInputSigns(weights, {MatrixRole::kFfnDown, 0}) == &e &&
          qwen::LoraInputSigns(weights, {MatrixRole::kAttnQ, 1}) == nullptr &&
          qwen::LoraInputSigns(
              weights, {MatrixRole::kOutputHead, kGlobalLayer}) == nullptr,
      "input groups");
}

}  // namespace

int main() {
  TestGeometry();
  TestPeft();
  TestResolve();
  TestRotationFold();
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "qwen27b_lora_schema_test: ok\n";
  return 0;
}
