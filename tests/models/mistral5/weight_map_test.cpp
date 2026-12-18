#include "src/models/mistral5/weight_map.hpp"

#include <map>
#include <set>

#include "tests/models/mistral5/fixture.hpp"

namespace m5 = gufo::models::mistral5;
namespace w = gufo::core::weights;

namespace {

using Shape = std::vector<std::uint64_t>;

void ReleasedMap() {
  const auto config = m5::Config::Parse(Fixture());
  const auto specs = m5::WeightMap(config);
  std::map<std::string, const m5::TensorSpec*> by_name;
  for (const auto& spec : specs)
    Check(by_name.emplace(spec.tensor.name, &spec).second,
          "unique name " + spec.tensor.name);
  // consolidated.safetensors.index.json lists 60861 tensors.
  Check(specs.size() == 60861, "tensor count " + std::to_string(specs.size()));
  const auto has = [&](const std::string& name, w::DType dtype, Shape shape,
                       m5::Tensor field, m5::Part part, m5::Scope scope,
                       std::uint32_t index, std::uint32_t expert = 0) {
    const auto it = by_name.find(name);
    Check(it != by_name.end() && it->second->tensor.dtype == dtype &&
              it->second->tensor.shape == shape && it->second->field == field &&
              it->second->part == part && it->second->scope == scope &&
              it->second->index == index && it->second->expert == expert,
          name);
  };
  using T = m5::Tensor;
  using P = m5::Part;
  using S = m5::Scope;
  has("layers.0.attention.wk.weight", w::DType::kBF16, {9216, 3072}, T::kGdpK,
      P::kWeight, S::kBlock, 0);
  has("layers.0.attention.v_conv1d.weight", w::DType::kBF16, {4608, 4},
      T::kGdpVConv, P::kWeight, S::kBlock, 0);
  has("layers.1.ffn.ffn.w1.qscale_weight", w::DType::kF32, {12288, 96},
      T::kDenseUp, P::kQscale, S::kBlock, 0);
  has("layers.5.attention.indexer.k_norm.bias", w::DType::kBF16, {128},
      T::kIndexerKNorm, P::kBias, S::kBlock, 3);
  has("layers.5.attention.wo.qscale_weight", w::DType::kF32, {3072, 128},
      T::kAttentionOut, P::kQscale, S::kBlock, 3);
  // Block 3's MoE sits at its mixer's sublayer 5.
  has("layers.5.experts.511.w2.weight_scale", w::DType::kU8, {768, 128},
      T::kExpertDown, P::kBlockScale, S::kBlock, 3, 511);
  has("layers.5.ffn_connection.writer.discount.retention_logit",
      w::DType::kBF16, {3}, T::kFfnRetention, P::kWeight, S::kBlock, 3);
  has("layers.5.router_biases", w::DType::kF32, {512}, T::kRouterBias,
      P::kWeight, S::kBlock, 3);
  has("mtp_linear.qscale_weight", w::DType::kF32, {3072, 192}, T::kMtpInput,
      P::kQscale, S::kMtp, 0);
  has("mtp_layers.0.experts.0.w1.weight", w::DType::kU8, {4096, 384},
      T::kExpertUp, P::kWeight, S::kMtp, 0);
  has("vision_encoder.transformer.layers.29.feed_forward.w3.weight",
      w::DType::kBF16, {6144, 2048}, T::kVisionUp, P::kWeight, S::kVision, 29);
  has("vision_encoder.patch_conv.weight", w::DType::kBF16, {2048, 3, 14, 14},
      T::kVisionPatch, P::kWeight, S::kVision, 0);
  has("patch_merger.merging_layer.weight", w::DType::kBF16, {2048, 8192},
      T::kVisionMerge, P::kWeight, S::kVision, 0);
  for (const auto& [name, spec] : by_name)
    Check(!name.starts_with("layers.6."), "E sublayer 6 holds nothing");

  auto params = Fixture();
  params["quantization"] = nullptr;
  for (const auto& spec : m5::WeightMap(m5::Config::Parse(params)))
    Check(spec.part != P::kQscale, "no qscale without quantization");
}

void Claims() {
  w::IndexedTensors checkpoint;
  checkpoint.files = {"a.safetensors"};
  checkpoint.tensors["x"] = {0, w::DType::kBF16, {2, 3}, 0, 12};
  checkpoint.tensors["y"] = {0, w::DType::kF32, {4}, 12, 28};
  checkpoint.tensors["z"] = {0, w::DType::kU8, {1}, 28, 29};
  const std::vector<w::ExpectedTensor> expected{
      {"x", w::DType::kBF16, {2, 3}},
      {"y", w::DType::kBF16, {4}},
      {"x", w::DType::kBF16, {2, 3}},
      {"missing", w::DType::kF32, {1}}};
  const auto problems = w::CheckClaims(checkpoint, expected);
  const std::set<std::string> got(problems.begin(), problems.end());
  Check(got == std::set<std::string>{"y: expected BF16[4], have F32[4]",
                                     "claimed twice: x", "missing: missing",
                                     "unclaimed: z"},
        "claim problems");
  Check(w::CheckClaims(
            checkpoint,
            std::vector<w::ExpectedTensor>{{"x", w::DType::kBF16, {2, 3}},
                                           {"y", w::DType::kF32, {4}},
                                           {"z", w::DType::kU8, {1}}})
            .empty(),
        "exact claims");
}

}  // namespace

int main() {
  try {
    ReleasedMap();
    Claims();
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
  return failures ? 1 : 0;
}
