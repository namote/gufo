#include "src/models/qwen4exp/config.hpp"

#include <cassert>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <variant>

#include "src/families/decoder/projection.hpp"
#include "src/families/decoder/trunk_plan.hpp"
#include "src/families/qwen/gguf_vocab.hpp"
#include "src/models/qwen4exp/runtime/target_plan.hpp"
#include "src/models/qwen4exp/weight_map.hpp"
#include "tests/support/launch_plan.hpp"

namespace qfn = gufo::models::qwen4exp;

namespace {

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

void CheckSidecarCompatibility() {
  qfn::Config trunk;
  trunk.num_layers = 48;
  trunk.context_length = 262144;
  trunk.hidden_size = 2560;
  trunk.hc_count = 4;
  trunk.hc_low_rank = 320;
  trunk.num_experts = 512;
  trunk.num_experts_used = 10;
  trunk.expert_ff = trunk.shared_expert_ff = 640;
  trunk.num_heads = 24;
  trunk.num_kv_heads = 2;
  trunk.head_dim = 256;
  trunk.rotary_dim = 64;
  trunk.rope_theta = 1e7F;
  trunk.rope_sections = {11, 11, 10, 0};
  auto sidecar = trunk;
  sidecar.nextn_layers = 1;
  Require(sidecar.MtpMatches(trunk), "matching MTP constants rejected");
  for (auto member : {&qfn::Config::hc_low_rank, &qfn::Config::context_length,
                      &qfn::Config::rotary_dim, &qfn::Config::num_experts_used,
                      &qfn::Config::shared_expert_ff}) {
    auto wrong = sidecar;
    ++(wrong.*member);
    Require(!wrong.MtpMatches(trunk),
            "dimension-compatible MTP with different semantics accepted");
  }
  for (auto member : {&qfn::Config::rms_eps, &qfn::Config::rope_theta}) {
    auto wrong = sidecar;
    wrong.*member *= 2.0F;
    Require(!wrong.MtpMatches(trunk),
            "MTP numerical constant mismatch accepted");
  }
  auto wrong = sidecar;
  std::swap(wrong.rope_sections[0], wrong.rope_sections[2]);
  Require(!wrong.MtpMatches(trunk), "MTP RoPE partition mismatch accepted");
  sidecar.ple_layer = -1;
  trunk.ple_layer = 1;
  Require(sidecar.MtpMatches(trunk),
          "trunk-only PLE incorrectly required in MTP");

  // The MTP sidecar never carries rope scaling; the trunk's governs both.
  trunk.rope_scaling = {.factor = 2.5F, .original_context = 262144};
  Require(sidecar.MtpMatches(trunk), "YaRN trunk rejected an unscaled sidecar");
}

using Value = std::variant<std::uint32_t, float, bool, std::string,
                           std::vector<std::uint64_t>,
                           std::vector<std::int64_t>, std::vector<double>>;
using Metadata = std::map<std::string, Value>;

struct TensorHeader {
  std::string name;
  std::vector<std::uint64_t> dimensions;
  gufo::core::GgmlType type;
};

// Serialize metadata and shape declarations without any weight payload.
std::vector<std::uint8_t> MakeHeader(
    const Metadata& fields, std::span<const TensorHeader> tensors = {}) {
  std::vector<std::uint8_t> bytes;
  const auto pod = [&]<class T>(T value) {
    const auto begin = bytes.size();
    bytes.resize(begin + sizeof(value));
    std::memcpy(bytes.data() + begin, &value, sizeof(value));
  };
  const auto text = [&](const std::string& value) {
    pod(std::uint64_t{value.size()});
    bytes.insert(bytes.end(), value.begin(), value.end());
  };
  pod(std::uint32_t{0x46554747});
  pod(std::uint32_t{3});
  pod(std::uint64_t{tensors.size()});
  pod(std::uint64_t{fields.size()});
  for (const auto& [key, value] : fields) {
    text(key);
    std::visit(
        [&](const auto& item) {
          using T = std::decay_t<decltype(item)>;
          if constexpr (std::is_same_v<T, std::uint32_t>) {
            pod(std::uint32_t{4});
            pod(item);
          } else if constexpr (std::is_same_v<T, float>) {
            pod(std::uint32_t{6});
            pod(item);
          } else if constexpr (std::is_same_v<T, bool>) {
            pod(std::uint32_t{7});
            pod(static_cast<std::uint8_t>(item));
          } else if constexpr (std::is_same_v<T, std::string>) {
            pod(std::uint32_t{8});
            text(item);
          } else {
            pod(std::uint32_t{9});
            using E = typename T::value_type;
            pod(std::uint32_t{std::is_same_v<E, std::uint64_t>  ? 10U
                              : std::is_same_v<E, std::int64_t> ? 11U
                                                                : 12U});
            pod(std::uint64_t{item.size()});
            for (const auto entry : item)
              pod(entry);
          }
        },
        value);
  }
  std::uint64_t offset = 0;
  for (const auto& t : tensors) {
    text(t.name);
    pod(static_cast<std::uint32_t>(t.dimensions.size()));
    for (const auto n : t.dimensions)
      pod(n);
    pod(static_cast<std::uint32_t>(t.type));
    pod(offset);
    const gufo::core::GgufTensorInfo info{t.name, t.dimensions, t.type};
    offset +=
        (gufo::quant::EncodedSizeBytes(t.type, info.ElementCount()) + 31) / 32 *
        32;
  }
  bytes.resize((bytes.size() + 31) / 32 * 32);
  return bytes;
}

std::optional<qfn::Config> Parse(const Metadata& fields, bool trunk = true) {
  const auto bytes = MakeHeader(fields);
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  assert(reader && error.empty());
  const auto result = qfn::Config::FromGguf(*reader, trunk, &error);
  assert(result.has_value() == error.empty());
  return result;
}

Metadata ValidMetadata() {
  Metadata fields{{"general.architecture", std::string{"qwen4exp"}}};
  for (const auto& [key, value] :
       std::initializer_list<std::pair<const char*, std::uint32_t>>{
           {"block_count", 48},
           {"embedding_length", 2560},
           {"context_length", 262144},
           {"hyper_connection.count", 4},
           {"hyper_connection.low_rank", 320},
           {"full_attention_interval", 4},
           {"attention.head_count", 24},
           {"attention.head_count_kv", 2},
           {"attention.key_length", 256},
           {"rope.dimension_count", 64},
           {"attention.indexer.head_count", 4},
           {"attention.indexer.key_length", 128},
           {"attention.indexer.top_k", 2048},
           {"ssm.conv_kernel", 4},
           {"ssm.state_size", 128},
           {"ssm.group_count", 16},
           {"ssm.time_step_rank", 48},
           {"ssm.inner_size", 6144},
           {"expert_count", 512},
           {"expert_used_count", 10},
           {"expert_feed_forward_length", 640},
           {"expert_shared_feed_forward_length", 640}}) {
    fields[std::string{"qwen4exp."} + key] = value;
  }
  fields["qwen4exp.attention.layer_norm_rms_epsilon"] = 1e-6F;
  fields["qwen4exp.rope.freq_base"] = 1e7F;
  fields["qwen4exp.rope.dimension_sections"] =
      std::vector<std::uint64_t>{11, 11, 10, 0};
  std::vector<std::uint64_t> ratios(48);
  for (std::size_t i = 3; i < ratios.size(); i += 4)
    ratios[i] = 4;
  fields["qwen4exp.attention.compress_ratios"] = ratios;
  return fields;
}

void CheckMalformedMetadata() {
  const auto valid = ValidMetadata();
  assert(Parse(valid));
  auto unknown = valid;
  unknown["qwen4exp.attention.head_counts"] = 24U;
  Require(!Parse(unknown), "misspelled architecture key accepted");
  unknown.erase("qwen4exp.attention.head_counts");
  unknown["general.name"] = std::string{"metadata only"};
  Require(Parse(unknown).has_value(), "container metadata rejected");
  unknown["qwen4exp.nextn_predict_layers"] = std::string{"0"};
  Require(!Parse(unknown), "malformed optional count defaulted");
  auto grouped = valid;
  grouped["qwen4exp.ssm.group_count"] = 8U;
  assert(Parse(grouped));
  grouped["qwen4exp.ssm.group_count"] = 5U;
  assert(!Parse(grouped));
  for (const auto key : {"qwen4exp.rope.dimension_sections",
                         "qwen4exp.attention.compress_ratios"}) {
    auto wrong = valid;
    wrong.erase(key);
    assert(!Parse(wrong));
    for (const auto dim : {64U, 128U}) {
      auto narrow = valid;
      narrow["qwen4exp.attention.key_length"] = dim;
      narrow["qwen4exp.attention.value_length"] = dim;
      assert(Parse(narrow));
    }
    for (const Value value :
         {Value{std::uint32_t{4}}, Value{std::string{"4"}},
          Value{std::vector<std::uint64_t>{}},
          Value{std::vector<std::int64_t>{-1}}, Value{std::vector<double>{4.0}},
          Value{
              std::vector<double>{std::numeric_limits<double>::quiet_NaN()}}}) {
      wrong = valid;
      wrong[key] = value;
      assert(!Parse(wrong));
    }
  }
  for (const auto sections :
       {std::vector<std::uint64_t>{11, 11, 10},
        std::vector<std::uint64_t>{11, 11, 10, 0, 0},
        std::vector<std::uint64_t>{11, 11, 10, 1},
        std::vector<std::uint64_t>{11, 11, 11, 0},
        std::vector<std::uint64_t>{10, 11, 11, 0},
        std::vector<std::uint64_t>{0, 16, 16, 0},
        std::vector<std::uint64_t>{UINT64_MAX, 11, 10, 0}}) {
    auto wrong = valid;
    wrong["qwen4exp.rope.dimension_sections"] = sections;
    assert(!Parse(wrong));
  }
  for (const auto& [index, value] :
       std::initializer_list<std::pair<std::size_t, std::uint64_t>>{
           {0, 4}, {3, 0}, {7, 8}, {3, 4097}, {3, UINT64_MAX}}) {
    auto wrong = valid;
    auto& ratios = std::get<std::vector<std::uint64_t>>(
        wrong["qwen4exp.attention.compress_ratios"]);
    ratios[index] = value;
    assert(!Parse(wrong));
  }
  for (const auto& [key, value] :
       {std::pair{"attention.indexer.key_length", 32U},
        std::pair{"attention.indexer.head_count", 0U},
        std::pair{"attention.indexer.head_count", 8U},
        std::pair{"attention.indexer.key_length", 256U},
        std::pair{"attention.key_length", 96U},
        std::pair{"attention.value_length", 128U},
        std::pair{"embedding_length", UINT32_MAX},
        std::pair{"ssm.state_size", 64U}, std::pair{"expert_count", 2048U},
        std::pair{"expert_used_count", 33U},
        std::pair{"attention.indexer.top_k", 2047U},
        std::pair{"nextn_predict_layers", 48U}}) {
    auto wrong = valid;
    wrong[std::string{"qwen4exp."} + key] = value;
    assert(!Parse(wrong));
  }
  for (const Value value :
       {Value{std::string{"4"}}, Value{std::vector<std::int64_t>{-1}},
        Value{std::vector<std::uint64_t>{48}}}) {
    auto wrong = valid;
    wrong["qwen4exp.ple.layers"] = value;
    assert(!Parse(wrong));
  }
  auto sidecar = valid;
  sidecar["qwen4exp.block_count"] = std::uint32_t{49};
  sidecar["qwen4exp.nextn_predict_layers"] = std::uint32_t{1};
  std::get<std::vector<std::uint64_t>>(
      sidecar["qwen4exp.attention.compress_ratios"])
      .push_back(0);
  auto sparse_sidecar = sidecar;
  std::get<std::vector<std::uint64_t>>(
      sparse_sidecar["qwen4exp.attention.compress_ratios"])
      .back() = 4;
  assert(Parse(sparse_sidecar, false));
  std::get<std::vector<std::uint64_t>>(
      sparse_sidecar["qwen4exp.attention.compress_ratios"])
      .back() = 8;
  assert(!Parse(sparse_sidecar, false));
  const auto draft = Parse(sidecar, false);
  const auto trunk = Parse(valid);
  assert(draft && trunk && draft->MtpMatches(*trunk));
}

// Qwen4-35B-A3B: the same layer pattern and attention, smaller dimensions.
Metadata Qwen4Metadata() {
  auto fields = ValidMetadata();
  for (const auto& [key, value] :
       std::initializer_list<std::pair<const char*, std::uint32_t>>{
           {"block_count", 40},
           {"embedding_length", 2048},
           {"context_length", 1048576},
           {"hyper_connection.low_rank", 256},
           {"attention.head_count", 16},
           {"ssm.time_step_rank", 32},
           {"ssm.inner_size", 4096},
           {"expert_count", 256},
           {"expert_used_count", 8},
           {"expert_feed_forward_length", 512},
           {"expert_shared_feed_forward_length", 512}}) {
    fields[std::string{"qwen4exp."} + key] = value;
  }
  std::vector<std::uint64_t> ratios(40);
  for (std::size_t i = 3; i < ratios.size(); i += 4)
    ratios[i] = 4;
  fields["qwen4exp.attention.compress_ratios"] = ratios;
  return fields;
}

void AddPle(Metadata& fields, std::uint32_t head_dim) {
  fields["qwen4exp.ple.layers"] = std::vector<std::uint64_t>{1};
  for (const auto& [key, value] :
       std::initializer_list<std::pair<const char*, std::uint32_t>>{
           {"ple.ngram_size", 3},
           {"ple.heads_per_ngram", 8},
           {"ple.conv_kernel", 4},
           {"ple.eos_token_id", 248044},
           {"embedding_length_per_layer_input", head_dim}}) {
    fields[std::string{"qwen4exp."} + key] = value;
  }
  fields["qwen4exp.ple.layer_multipliers"] =
      std::vector<std::uint64_t>{23703573157769, 20109073645365, 8052911324071};
  std::vector<std::uint64_t> offsets, vocab;
  for (std::uint64_t h = 0; h < 16; ++h) {
    offsets.push_back(h * 10000000);
    vocab.push_back(10000019);
  }
  fields["qwen4exp.ple.head_offsets"] = offsets;
  fields["qwen4exp.ple.head_vocab_sizes"] = vocab;
}

std::vector<TensorHeader> DescribeWeights(const qfn::Config& c, bool combined) {
  using enum gufo::core::GgmlType;
  std::vector<TensorHeader> tensors;
  const auto add = [&](std::string name, std::vector<std::uint64_t> dims,
                       gufo::core::GgmlType type = kF32) {
    tensors.push_back({std::move(name), std::move(dims), type});
  };
  const auto hidden = c.hidden_size;
  const auto hc = c.HcDim();
  const auto rank = c.hc_low_rank;
  const auto mixer = [&](const std::string& prefix, bool inject) {
    add(prefix + "_norm.weight", {hc});
    if (inject && combined)
      add(prefix + "_down_inject.weight", {hc, rank + c.hc_count});
    else {
      add(prefix + "_down.weight", {hc, rank});
      if (inject)
        add(prefix + "_inject.weight", {hc, c.hc_count});
    }
    add(prefix + "_up.weight", {rank, hc});
  };
  add("token_embd.weight", {hidden, 248320});
  mixer("output_hc", false);
  add("per_layer_token_embd.weight", {c.ple_head_dim, c.ple_rows}, kBF16);
  for (const auto visit : c.Decoder().Layers()) {
    const auto i = visit.ordinal;
    const bool recurrent = visit.mixer.recurrent;
    const auto prefix = "blk." + std::to_string(i) + ".";
    qfn::VisitLayerFields(
        c, recurrent, c.IsPleLayer(i), false, [&](const qfn::LayerField& f) {
          const auto type = f.member == &qfn::LayerWeights::ple_conv1d
                                ? kF16
                                : (f.experts == 1 ? kF32 : kQ8_0);
          add(prefix + f.gguf, {f.cols, f.rows, f.experts}, type);
        });
    mixer(prefix + "hc_attn", true);
    mixer(prefix + "hc_ffn", true);
    if (recurrent) {
      if (combined) {
        add(prefix + "attn_qkv_gate.weight",
            {hidden, c.SsmConvChannels() + c.SsmValueDim()});
        add(prefix + "ssm_beta_alpha.weight", {hidden, 2 * c.ssm_num_v_heads});
      } else {
        add(prefix + "attn_qkv.weight", {hidden, c.SsmConvChannels()});
        add(prefix + "attn_gate.weight", {hidden, c.SsmValueDim()});
        add(prefix + "ssm_beta.weight", {hidden, c.ssm_num_v_heads});
        add(prefix + "ssm_alpha.weight", {hidden, c.ssm_num_v_heads});
      }
    } else {
      add(prefix + "indexer.q_proj.weight",
          {hidden, c.indexer_heads * c.indexer_head_dim});
      add(prefix + "indexer.k_proj.weight", {hidden, c.indexer_head_dim});
    }
  }
  return tensors;
}

void CheckDecoderGeometry(const Metadata& fields, std::uint32_t layers,
                          std::uint32_t hidden, std::uint32_t heads,
                          std::uint32_t experts, bool combined = false) {
  const auto c = Parse(fields);
  Require(c && c->num_layers == layers && c->hidden_size == hidden &&
              c->num_heads == heads && c->num_experts == experts,
          "decoder dimensions differ from GGUF metadata");

  const auto tensors = DescribeWeights(*c, combined);
  const auto header = MakeHeader(fields, tensors);
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenMemory(
      header.data(), header.size(), &error, {.tensor_headers_only = true});
  Require(reader && reader->GetTensorCount() == tensors.size(),
          "could not parse the GGUF descriptors");
  Require(std::ranges::all_of(reader->GetTensors(),
                              [](const auto& t) { return t.data == nullptr; }),
          "weight validation must not bind payloads");
  const bool valid_layout = qfn::ValidateGgufWeightLayout(*reader, &error);
  Require(valid_layout, error.c_str());
  Require(!qfn::ModelWeights::Bind(*reader, &error) &&
              error.find("truncated") != std::string::npos,
          "regular binding accepted descriptors without payloads");

  auto unsupported = tensors;
  const auto bank = std::ranges::find(unsupported, "blk.0.ffn_gate_exps.weight",
                                      &TensorHeader::name);
  Require(bank != unsupported.end(), "fixture omits the first expert bank");
  bank->type = gufo::core::GgmlType::kF32;
  const auto bad_header = MakeHeader(fields, unsupported);
  error.clear();
  const auto bad =
      gufo::core::GgufReader::OpenMemory(bad_header.data(), bad_header.size(),
                                         &error, {.tensor_headers_only = true});
  Require(bad && !qfn::ValidateGgufWeightLayout(*bad, &error) &&
              error.find("unsupported format") != std::string::npos,
          "unsupported storage must fail weight binding");
  const auto plan = gufo::families::decoder::TrunkPlan(c->Decoder());
  Require(plan.boundaries.size() == layers &&
              plan.graph.launches.size() == 2 * layers,
          "trunk must lower a mixer and expert block per layer");
  for (std::uint32_t i = 0; i < layers; ++i) {
    const auto& mixer = plan.graph.launches[plan.boundaries[i]];
    const bool recurrent = i % 4 != 3;
    Require(mixer.layer == i && mixer.reads.front().index == i &&
                mixer.kernel == (recurrent ? "recurrent" : "attention"),
            "trunk mixer or weight binding does not match the layer");

    std::map<std::string_view, qfn::LayerField> names;
    qfn::VisitLayerFields(*c, recurrent, c->IsPleLayer(i), false,
                          [&](const auto& field) {
                            Require(names.emplace(field.gguf, field).second,
                                    "duplicate GGUF name in the weight map");
                          });
    const auto& bank = names.at("ffn_gate_exps.weight");
    Require(bank.cols == hidden && bank.rows == c->expert_ff &&
                bank.experts == experts,
            "routed expert weight map does not match the config");
    if (recurrent) {
      const auto& output = names.at("ssm_out.weight");
      Require(output.rows == hidden && output.cols == c->SsmValueDim(),
              "recurrent weight map does not match the config");
    } else {
      const auto& query = names.at("attn_q.weight");
      Require(query.cols == hidden && query.rows == 2 * heads * c->head_dim,
              "attention weight map does not match the config");
    }
  }
}

void CheckQuantizedProjectionPlans(const Metadata& fields) {
  namespace decoder = gufo::families::decoder;
  using namespace gufo::core::weights;
  using enum gufo::core::GgmlType;
  using Family = decoder::DenseFamily;
  const auto config = Parse(fields);
  Require(config.has_value(), "synthetic projection geometry rejected");
  constexpr auto mat = decoder::DenseMatrix;
  constexpr auto noop =
      +[](void*, const gufo::core::plan::BoundLaunch&) { return true; };
  // Use the production program builder, with CPU handles for its reachable
  // launches. These handles verify plan binding without loading any kernels.
  const gufo::core::plan::KernelTable launches{
      {"head_q6", noop},    {"head_q6_tiled", noop}, {"half_gemm", noop},
      {"tiled_gemm", noop}, {"vec", noop},           {"pack_rows", noop},
      {"pack_batch", noop}, {"tile", noop},          {"half", noop}};

  for (const auto family : {kQ4_K, kQ8_0}) {
    const bool block_k = family == kQ4_K;
    auto tensors = DescribeWeights(*config, false);
    tensors.push_back({"output.weight",
                       {config->hidden_size, 248320},
                       block_k ? kQ6_K : kQ8_0});
    for (auto& tensor : tensors) {
      if (tensor.name.ends_with("ffn_gate_exps.weight") ||
          tensor.name.ends_with("ffn_up_exps.weight"))
        tensor.type = family;
      if (tensor.name.ends_with("indexer.q_proj.weight") ||
          tensor.name.ends_with("attn_output.weight") ||
          tensor.name.ends_with("ffn_up_shexp.weight"))
        tensor.type = block_k ? kQ5_K : kQ8_0;
      if (tensor.name == "token_embd.weight")
        tensor.type = block_k ? kQ6_K : kQ8_0;
    }
    const auto header = MakeHeader(fields, tensors);
    std::string error;
    const auto reader = gufo::core::GgufReader::OpenMemory(
        header.data(), header.size(), &error, {.tensor_headers_only = true});
    Require(reader != nullptr, error.c_str());
    const bool valid = qfn::ValidateGgufWeightLayout(*reader, &error);
    Require(valid, error.c_str());
    const auto check = [&](const char* name, UploadRole role, Family one,
                           Family wide) {
      const auto* tensor = reader->FindTensor(name);
      Require(tensor && tensor->dimensions.size() >= 2,
              "missing projection declaration");
      const auto rule = UploadEncodingFor(role, tensor->type);
      const auto type = ResidentType(rule, tensor->type);
      const auto* weight = decoder::kDenseRegistry.Resolve(
          rule == UploadEncoding::kNativeQ6K ? "native_head" : "dense", type,
          {static_cast<unsigned>(tensor->dimensions[1]),
           static_cast<unsigned>(tensor->dimensions[0])});
      Require(weight, "unregistered resident format");
      const decoder::DensePlans plans({*weight, false, false, false}, launches);
      const unsigned wide_key = mat | (role == UploadRole::kOutputHead
                                           ? unsigned{decoder::DenseWideHead}
                                           : 0U);
      Require(plans[0].layout.family == one &&
                  plans[wide_key].layout.family == wide &&
                  !plans[0].launches.empty() &&
                  !plans[wide_key].launches.empty(),
              "projection program did not bind expected launches");
    };
    check("output.weight", UploadRole::kOutputHead,
          block_k ? Family::kHead : Family::kVec,
          block_k ? Family::kTiledHead : Family::kTiledGemm);
    check("blk.3.indexer.q_proj.weight", UploadRole::kDenseMatrix, Family::kVec,
          Family::kTiledGemm);
    check("blk.3.attn_output.weight", UploadRole::kDenseMatrix, Family::kVec,
          Family::kTiledGemm);

    check("blk.0.ffn_up_shexp.weight", UploadRole::kDenseMatrix, Family::kVec,
          Family::kTiledGemm);

    tensors.back().type = kI32;
    const auto bad_header = MakeHeader(fields, tensors);
    const auto bad = gufo::core::GgufReader::OpenMemory(
        bad_header.data(), bad_header.size(), &error,
        {.tensor_headers_only = true});
    Require(bad && !qfn::ValidateGgufWeightLayout(*bad, &error) &&
                error.find("unsupported format") != std::string::npos,
            "unregistered output storage bypassed weight validation");
  }
}

void CheckTargetPlans(const Metadata& fields) {
  namespace decoder = gufo::families::decoder;
  using namespace gufo::core::plan;
  const auto config = Parse(fields);
  Require(config && config->ple_layer > 0, "missing synthetic PLE layer");
  constexpr auto names = std::to_array<std::string_view>(
      {"embed input", "attention", "recurrent", "feed forward", "output head"});
  const auto kernels = gufo::test::KernelTableFor(names);
  BlockTable blocks;
  for (const auto& [name, kernel] : kernels)
    blocks.emplace(name, BlockBinding{kernel});

  for (bool packed : {false, true}) {
    auto trunk = packed ? decoder::TrunkPlan<decoder::FeedOutput::Deferred>(
                              config->Decoder())
                        : decoder::TrunkPlan(config->Decoder());
    qfn::route::AddTargetIO(trunk, config->ple_layer, packed);
    const BlockProgram program(std::move(trunk), blocks);
    const auto launches = program.launches();
    Require(program.visits() == config->num_layers &&
                program.input_visit() == config->ple_layer &&
                launches.size() == 2 * config->num_layers + 2 &&
                launches.front().kernel == kernels.at("embed input") &&
                launches.back().kernel == kernels.at("output head"),
            "target program lost its input join or head");
    const auto ple = static_cast<unsigned>(config->ple_layer);
    const auto segment = program.Segment(ple, ple + 1);
    Require(
        segment.size() == 2 && segment.front().layer == ple &&
            launches.back().reads.size() == 1U + packed &&
            launches.back().reads.front().slot == "residual" &&
            (!packed || launches.back().reads.back().slot == "expert output") &&
            launches.back().writes.size() == 1 &&
            launches.back().writes.front().slot ==
                (packed ? "scores" : "head output"),
        "target program bound the wrong segment or output");
  }
}

void CheckDecoderSizes() {
  auto flash_fields = ValidMetadata();
  AddPle(flash_fields, 160);
  auto q4_fields = Qwen4Metadata();
  AddPle(q4_fields, 128);
  CheckDecoderGeometry(flash_fields, 48, 2560, 24, 512);
  CheckDecoderGeometry(q4_fields, 40, 2048, 16, 256, true);
  auto synthetic = flash_fields;
  synthetic["qwen4exp.block_count"] = 52U;
  synthetic["qwen4exp.embedding_length"] = 3072U;
  synthetic["qwen4exp.attention.head_count"] = 32U;
  synthetic["qwen4exp.expert_count"] = 384U;
  auto& ratios = std::get<std::vector<std::uint64_t>>(
      synthetic["qwen4exp.attention.compress_ratios"]);
  ratios.resize(52);
  ratios.back() = 4;
  CheckDecoderGeometry(synthetic, 52, 3072, 32, 384);
  CheckQuantizedProjectionPlans(synthetic);
  CheckTargetPlans(synthetic);

  const auto flash = Parse(flash_fields);
  const auto q4 = Parse(q4_fields);
  Require(q4 && q4->ssm_num_v_heads == 32 && q4->SsmValueDim() == 4096 &&
              q4->context_length == 1048576 && q4->ple_head_dim == 128,
          "Qwen4 dimensions misread");
  Require(flash && flash->ple_head_dim == 160, "Flash-Next PLE misread");

  // Geometry is validated by actual requirements. Mix and match legal
  // dimensions, but reject fractional query/SSM groups and invalid shapes.
  for (const auto& [key, value] :
       std::initializer_list<std::pair<const char*, std::uint32_t>>{
           {"embedding_length", 2560},
           {"hyper_connection.low_rank", 320},
           {"attention.head_count", 24},
           {"expert_count", 512},
           {"expert_used_count", 10},
           {"expert_feed_forward_length", 640},
           {"expert_shared_feed_forward_length", 640}}) {
    auto mixed = q4_fields;
    mixed[std::string{"qwen4exp."} + key] = value;
    Require(Parse(mixed).has_value(),
            "valid mixed decoder dimensions rejected");
  }
  auto router_edge = q4_fields;
  router_edge["qwen4exp.expert_count"] = 1024U;
  router_edge["qwen4exp.expert_used_count"] = 32U;
  Require(Parse(router_edge).has_value(), "router limit shape rejected");
  router_edge["qwen4exp.expert_count"] = 1025U;
  Require(!Parse(router_edge), "unsafe router shape accepted");
  auto mixed_ssm = q4_fields;
  mixed_ssm["qwen4exp.ssm.time_step_rank"] = 48U;
  mixed_ssm["qwen4exp.ssm.inner_size"] = 6144U;
  Require(Parse(mixed_ssm).has_value(), "valid recurrent shape rejected");
  mixed_ssm["qwen4exp.ssm.inner_size"] = 4096U;
  Require(!Parse(mixed_ssm), "inconsistent recurrent inner size accepted");
  AddPle(q4_fields, 160);
  Require(Parse(q4_fields).has_value(), "valid PLE width rejected");
  AddPle(flash_fields, 128);
  Require(Parse(flash_fields).has_value(), "valid PLE width rejected");
  AddPle(flash_fields, 0);
  Require(!Parse(flash_fields), "zero PLE width accepted");

  // The separate Qwen4 MTP sidecar: trunk plus one block.
  auto sidecar = Qwen4Metadata();
  sidecar["qwen4exp.block_count"] = std::uint32_t{41};
  sidecar["qwen4exp.nextn_predict_layers"] = std::uint32_t{1};
  std::get<std::vector<std::uint64_t>>(
      sidecar["qwen4exp.attention.compress_ratios"])
      .push_back(4);
  const auto draft = Parse(sidecar, false);
  Require(draft && draft->MtpMatches(*q4), "Qwen4 MTP sidecar rejected");
  // The unsloth main file carries the MTP block itself: 41 blocks, one nextn.
  const auto main_with_mtp = Parse(sidecar, true);
  Require(main_with_mtp && main_with_mtp->num_layers == 40 &&
              main_with_mtp->nextn_layers == 1,
          "Qwen4 main file with an MTP block rejected");
  Require(!draft->MtpMatches(*flash), "Qwen4 MTP matched a Flash-Next trunk");
}

void CheckWeightPrecision() {
  auto fields = ValidMetadata();
  Require(!Parse(fields)->narrow_weights_to_half, "default precision changed");
  fields["tokenizer.ggml.pre"] = std::string{"qwen4"};
  Require(Parse(fields)->narrow_weights_to_half, "legacy precision lost");
  fields["qwen4exp.weight_precision.narrow_to_half"] = false;
  Require(!Parse(fields)->narrow_weights_to_half, "explicit precision ignored");
  fields["qwen4exp.weight_precision.narrow_to_half"] = std::uint32_t{0};
  Require(!Parse(fields), "non-boolean precision accepted");
}

void CheckGenerationVocabulary() {
  using namespace gufo::core;
  using gufo::models::qwen::GgufGenerationVocabSize;
  const auto check = [](auto types, std::optional<std::uint32_t> expected) {
    auto reader = GgufReader::FromMetadata(
        {{"tokenizer.ggml.token_type", {GgufValueType::kArray, types}}});
    std::string error;
    Require(GgufGenerationVocabSize(*reader, 5, &error) == expected,
            "incorrect GGUF generation vocabulary");
    Require(error.empty() == expected.has_value(), "missing vocabulary error");
  };
  check(std::vector<std::int64_t>{1, 5, 3, 5, 5}, 3);
  check(std::vector<std::uint64_t>{1, 5, 5, 5, 6}, 5);
  check(std::vector<std::uint64_t>{1, 3, 6, 5, 5}, 3);
  check(std::vector<std::int64_t>{1, 5}, 5);
  check(std::vector<std::int64_t>(5, 5), std::nullopt);
  auto no_types = GgufReader::FromMetadata({});
  Require(GgufGenerationVocabSize(*no_types, 5, nullptr) == 5,
          "missing optional type table changed generation vocabulary");
}

void CheckScaledContext() {
  qfn::Config c;
  c.context_length = 262144;
  c.compress_ratio = 4;
  Require(c.MaxContextLength() == 262144, "scaling off must keep native");
  Require(c.SparseMaskWords(c.context_length) == 2048,
          "native mask row width changed");
  c.rope_scaling = {.factor = 1.5625F, .original_context = 262144};
  Require(c.MaxContextLength() == 409600, "YaRN 1.5625 must reach 409600");
  Require(c.SparseMaskWords(409600) == 3200, "mask rows must cover 409600");
  c.rope_scaling.factor = 2.5F;
  Require(c.MaxContextLength() == 655360, "YaRN 2.5 must reach 655360");
  Require(c.SparseMaskWords(655360) == 5120, "mask rows must cover 655360");
  const auto parsed = Parse(ValidMetadata());
  Require(parsed && parsed->rope_scaling == qfn::RopeScaling{},
          "the GGUF loader must default rope scaling off (it sets no such "
          "keys today)");
}

}  // namespace

int main() {
  CheckSidecarCompatibility();
  CheckMalformedMetadata();
  CheckDecoderSizes();
  CheckWeightPrecision();
  CheckGenerationVocabulary();
  CheckScaledContext();
  std::cout << "Flash-Next metadata checks passed.\n";
}
