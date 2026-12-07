#include "src/families/qwen/vision/config.hpp"

#include "src/core/config_schema.hpp"
#include "src/core/gguf_config_schema.hpp"

namespace gufo::models::qwen::vision {
namespace {
namespace gg = gufo::config::gguf;
using gufo::config::Field;

constexpr std::pair<Field, unsigned> dimensions[] = {
    {Field{"depth"}.Wire(config::num_hidden_layers.wire), 27},
    {config::hidden_size, 1152},
    {config::intermediate_size, 4304},
    {Field{"num_heads"}.Wire(config::num_attention_heads.wire), 16},
    {gg::patch_size, 16},
    {gg::spatial_merge_size, 2}};

}  // namespace

void ValidateVisionConfig(const json::Value& value, unsigned width,
                          std::initializer_list<unsigned> deepstack) {
  using namespace gufo::config;
  Object object(value);
  for (const auto& [field, expected] : dimensions)
    if (object.UInt(field) != expected)
      throw std::invalid_argument(
          std::string("incompatible vision dimension: ") + field.name);
  if (object.UInt({"num_position_embeddings"}) != 2304 ||
      object.UInt({"out_hidden_size"}) != width ||
      object.UInt({"temporal_patch_size"}) != 2 ||
      object.Member("hidden_act").require_string() != "gelu_pytorch_tanh" ||
      !std::ranges::equal(UIntArray(object.Member("deepstack_visual_indexes"),
                                    Field::Uint("deepstack_visual_indexes")),
                          deepstack))
    throw std::invalid_argument("incompatible vision geometry or activation");
  for (auto field :
       {Field::Uint("in_channels", 3, 3), Field::Uint("num_channels", 3, 3),
        Field::Real("layer_norm_eps", 1e-6, 1e-6),
        Field::Real("layernorm_eps", 1e-6, 1e-6),
        Field::Real(rope_theta.name, 10000, 10000)})
    if (object.find(field.name))
      object.Number(field);
  object.CheckKeys({}, true);
}

void ValidateProcessorConfig(const json::Value& processor,
                             std::initializer_list<std::string_view> required) {
  using namespace gufo::config;
  constexpr int min_pixels = 65536, max_pixels = 16777216;
  for (auto key : required)
    Member(processor, key);
  if (!Matches(processor,
               {{"patch_size", 16},
                {"temporal_patch_size", 2},
                {"merge_size", 2},
                {"image_mean", {0.5, 0.5, 0.5}},
                {"image_std", {0.5, 0.5, 0.5}}},
               {{"rescale_factor", 1.0 / 255.0},
                {"resample", 3},
                {"do_resize", true},
                {"do_rescale", true},
                {"do_normalize", true},
                {"do_convert_rgb", true},
                "size",
                {"processor_class", "Qwen3VLProcessor"},
                {"image_processor_type", "Qwen2VLImageProcessorFast"},
                {"crop_size", nullptr},
                {"data_format", "channels_first"},
                {"default_to_square", true},
                "device",
                "disable_grouping",
                Entry("do_center_crop", false).OrNull(),
                Entry("do_pad", false).OrNull(),
                Entry("input_data_format", "channels_last").OrNull(),
                Entry("max_pixels", max_pixels).OrNull(),
                Entry("min_pixels", min_pixels).OrNull(),
                {"pad_size", nullptr},
                "return_tensors"}) ||
      !Matches(Member(processor, "size"),
               {{"shortest_edge", min_pixels}, {"longest_edge", max_pixels}}))
    throw std::invalid_argument(
        "incompatible preprocessing geometry or normalization");
}

void ValidateVisionConfig(const core::GgufReader& reader, unsigned width) {
  gg::Reader clip(reader, "clip");
  gg::Reader vision(reader, "clip.vision");
  for (const auto& [field, expected] : dimensions)
    vision.Expect<unsigned>({{field, expected}});
  vision.Expect<unsigned>({{gg::projection_dim, width}, {gg::image_size, 768}});
  if ((width != 5120 && width != 2560 && width != 2048) ||
      reader.GetMetadataString("general.architecture") != "clip" ||
      reader.GetMetadataString("general.type") != "mmproj" ||
      !clip.Boolean("has_vision_encoder") || !clip.Boolean("use_gelu") ||
      clip.String("projector_type") != "qwen3vl_merger" ||
      vision.Float(gg::norm_eps) != 1e-6F)
    throw std::invalid_argument(
        "vision sidecar does not match the Qwen3.8 model");
  for (auto field : {gg::mean, gg::stddev}) {
    const auto values = vision.Reals(field);
    if (values.size() != 3 ||
        std::ranges::any_of(values, [](double v) { return v != 0.5; }))
      throw std::invalid_argument("unsupported Qwen image normalization");
  }
  const auto deepstack = vision.Array("is_deepstack_layers");
  if (deepstack.size() != 27 ||
      std::ranges::any_of(deepstack, [](auto v) { return v != 0; }))
    throw std::invalid_argument(
        "Qwen3.8 vision requires a final-layer-only merger");
  vision.CheckKeys();
  clip.CheckKeys({}, {"vision"});
}
}  // namespace gufo::models::qwen::vision
