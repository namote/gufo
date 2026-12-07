#include "src/models/qwen/native_metadata.hpp"

#include <stdexcept>
#include <utility>
#include <vector>

#include "src/core/config_schema.hpp"
#include "src/families/qwen/native_pack.hpp"

namespace gufo::models::qwen {

std::unique_ptr<core::GgufReader> OpenNativeMetadata(
    const std::filesystem::path& directory, std::string* error) {
  try {
    NativePackMetadata pack(directory, "qwen3_5_text");
    config::Object c(pack.text_config());
    auto full = pack.Decoder("qwen35.", c);
    if (!c.Boolean("attn_output_gate") ||
        (c.find("output_gate_type") &&
         c.Member("output_gate_type").require_string() != "swish") ||
        (c.find("mtp_use_dedicated_embeddings") &&
         c.Boolean("mtp_use_dedicated_embeddings")))
      throw std::runtime_error("unsupported native output gate");
    const auto name = directory.filename().empty()
                          ? directory.parent_path().filename()
                          : directory.filename();
    pack.Text("general.architecture", "qwen35");
    pack.Text("general.name", name.string());
    pack.U32("qwen35.block_count", full.size());
    pack.U32("qwen35.feed_forward_length", c.UInt(config::intermediate_size));
    for (auto& layer : full)
      layer = !layer;
    pack.Array("qwen35.attention.recurrent_layers", std::move(full));
    const auto bos = c.UInt(config::bos_token_id);
    if (c.find("mtp_num_hidden_layers"))
      c.UInt(config::Field::Uint("mtp_num_hidden_layers"));
    c.CheckKeys({}, true);
    return pack.Finish(bos);
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}

}  // namespace gufo::models::qwen
