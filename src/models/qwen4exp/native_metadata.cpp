#include "src/models/qwen4exp/native_metadata.hpp"

#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/core/config_schema.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/families/qwen/native_pack.hpp"
#include "src/models/qwen4exp/exl3_ngram.hpp"

namespace gufo::models::qwen4exp {
std::unique_ptr<core::GgufReader> OpenArtifactMetadata(
    const std::filesystem::path& path, std::string* error) {
  std::error_code ec;
  if (!std::filesystem::is_directory(path, ec)) {
    auto reader = core::GgufReader::OpenFile(path, error);
    if (reader && reader->FindMetadata(quant::exl3::kCheckpointKey)) {
      if (error)
        *error =
            "EXL3 metadata sidecar files are not supported; pass the EXL3 "
            "pack directory";
      return nullptr;
    }
    return reader;
  }
  try {
    const auto ngram_files = Exl3Ngram::PackFiles(path);
    std::vector<std::string> ngram_names;
    for (const auto& file : ngram_files)
      ngram_names.push_back(file.filename().string());
    const std::vector<std::string_view> required(ngram_names.begin(),
                                                 ngram_names.end());
    constexpr std::string_view kOptional[] = {
        "mtp_hyper_connection_mixer_patch.safetensors", "hc_q8.json"};
    qwen::NativePackMetadata pack(path, "qwen4_exp_text", required, kOptional);
    config::Object c(pack.text_config());
    auto ngram = Exl3Ngram::Open(ngram_files);
    pack.Text("general.architecture", "qwen4exp");
    using namespace gufo::config;
    auto ratios = pack.Decoder("qwen4exp.", c);
    // The display name follows the size profile of the pack's dimensions;
    // an unmatched pack fails Config::FromGguf below, naming its dimensions.
    const auto profile = MatchProfile(
        ProfileDims{.layers = c.UInt(num_hidden_layers),
                    .hidden = c.UInt(hidden_size),
                    .hc_low_rank = c.UInt(Field::Uint("hc_lowrank")),
                    .heads = c.UInt(num_attention_heads),
                    .ssm_v_heads = c.UInt(linear_num_value_heads),
                    .experts = c.UInt(num_experts),
                    .experts_used = c.UInt(num_experts_per_tok),
                    .expert_ff = c.UInt(moe_intermediate_size),
                    .shared_expert_ff = c.UInt(shared_expert_intermediate_size),
                    .ple_head_dim = ngram.dim},
        !c.Member("ple_layer_ids").require_array().empty());
    pack.Text("general.name",
              std::string(profile ? Traits(*profile).model_name : "qwen4exp"));
    if (c.Member("output_gate_type").require_string() != "sigmoid" ||
        c.Boolean("mtp_use_dedicated_embeddings") ||
        c.UInt(Field::Uint("indexer_kv_heads")) != 1)
      throw std::runtime_error("unsupported native layer contract");
    const auto layers = c.UInt(num_hidden_layers);
    const auto mtp = c.UInt(Field::Uint("mtp_num_hidden_layers"));
    pack.U32("qwen4exp.block_count", std::uint64_t{layers} + mtp);
    pack.U32("qwen4exp.nextn_predict_layers", mtp);
    const Field keys[] = {
        Field::Uint("hc_count", 2).Wire("hyper_connection.count"),
        Field::Uint("hc_lowrank", 1).Wire("hyper_connection.low_rank"),
        Field::Uint("indexer_n_heads", 1).Wire("attention.indexer.head_count"),
        Field::Uint("indexer_head_dim", 1).Wire("attention.indexer.key_length"),
        Field::Uint("indexer_budget", 1).Wire("attention.indexer.top_k"),
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        shared_expert_intermediate_size,
        Field::Uint("ngram_size").Wire("ple.ngram_size"),
        Field::Uint("heads_per_ngram").Wire("ple.heads_per_ngram"),
        Field::Uint("ple_conv_kernel_size").Wire("ple.conv_kernel"),
        eos_token_id.Wire("ple.eos_token_id")};
    for (auto field : keys)
      pack.U32(std::string("qwen4exp.") + field.wire, c.UInt(field));
    if (c.UInt(linear_key_head_dim) != c.UInt(linear_value_head_dim))
      throw std::runtime_error("unsupported SSM value dimension");
    pack.U32("qwen4exp.embedding_length_per_layer_input", ngram.dim);
    if (ngram.dim == 0 || ngram.offsets.size() > UINT32_MAX / ngram.dim ||
        c.UInt(Field::Uint("ple_embed_dim")) !=
            ngram.dim * ngram.offsets.size())
      throw std::runtime_error("PLE embedding width mismatch");
    const auto ratio = c.UInt(Field::Uint("indexer_compress_ratio", 1));
    for (auto& layer : ratios)
      layer *= ratio;
    if (mtp > 1)
      throw std::runtime_error("invalid native MTP layer count");
    if (mtp) {
      const auto& next = c.Member("mtp");
      CheckKeys(next, {"hybrid", num_hidden_layers.name, "layer_types",
                       "mtp_use_hidden_state_from_layer", rope_theta.name});
      if (!config::Boolean(next, "hybrid") ||
          UInt(next, num_hidden_layers) != mtp ||
          config::Member(next, "layer_types").size() != 1 ||
          config::Member(next, "layer_types").require_array()[0].str() !=
              "full_attention" ||
          !config::Member(next, "mtp_use_hidden_state_from_layer").is_null() ||
          Number(next, rope_theta) !=
              Number(c.Member("rope_parameters"), rope_theta))
        throw std::runtime_error("unsupported native MTP contract");
    }
    ratios.insert(ratios.end(), mtp, ratio);
    pack.Array("qwen4exp.attention.compress_ratios", std::move(ratios));
    std::vector<std::uint64_t> ple;
    for (const auto& v : c.Member("ple_layer_ids").require_array()) {
      const auto id = qwen::NativeUInt(v);
      if (id == 0)
        throw std::runtime_error("PLE layer IDs are one-based");
      ple.push_back(id - 1);
    }
    pack.Array("qwen4exp.ple.layers", std::move(ple));
    pack.Array("qwen4exp.ple.head_offsets", ngram.offsets);
    pack.Array("qwen4exp.ple.head_vocab_sizes", ngram.vocab);
    pack.Array("qwen4exp.ple.layer_multipliers", ngram.multipliers);

    for (Field field :
         {Field{"make_ngram_vocab_size_divisible_by"},
          Field{"ngram_vocab_size_base"}, Field{"split_ngram_parts"},
          Field::Real("router_aux_loss_coef", 0)})
      c.Optional(field);
    if (c.find("output_router_logits"))
      c.Boolean("output_router_logits");
    c.CheckKeys({}, true);
    auto result = pack.Finish();
    auto parsed = Config::FromGguf(*result, true, error);
    if (!parsed)
      return nullptr;
    ngram.Validate(*parsed);
    return result;
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}
}  // namespace gufo::models::qwen4exp
