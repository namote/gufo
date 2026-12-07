#include "src/models/qwen/model_config.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/hip/exl3_upload.hpp"
#include "src/core/platform/mapped_file.hpp"
#include "src/core/platform/pages.hpp"
#include "src/core/platform/prefault.hpp"
#include "src/core/quant/exl3/coverage.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/text/capacities.hpp"
#include "src/families/qwen/chat_template.hpp"
#include "src/families/qwen/native_pack.hpp"
#include "src/kernels/rocm/gemm/projection_ops.hpp"
#include "src/models/qwen/adaptation.hpp"
#include "src/models/qwen/exl3_weights.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/sampling_preset.hpp"
#include "src/models/qwen/weight_map.hpp"

namespace gufo::hip {
namespace {

// True when `tensor` is one of the alpha/beta copies folded at load.
bool IsFolded(const models::QwenModelWeights& weights,
              const models::QwenTensorRef& tensor) noexcept {
  if (weights.folded_weights == nullptr || tensor.data == nullptr) {
    return false;
  }
  const auto* begin = weights.folded_weights->data();
  const auto* pointer = static_cast<const std::uint8_t*>(tensor.data);
  return pointer >= begin && pointer < begin + weights.folded_weights->size();
}

// Copies the packed rotation signs and the alpha/beta matrices folded at
// load to device memory once and rebinds every pointer to the copy. Graph
// capture then sees fixed device pointers and no allocation happens during
// decode.
bool UploadRotationSigns(models::QwenModelWeights& weights,
                         core::hip::DeviceBuffer<>& device,
                         std::string* error_msg) {
  if (!weights.IsRotated() || weights.rotation_signs == nullptr) {
    return true;
  }
  const auto& host = *weights.rotation_signs;
  const std::size_t sign_bytes = host.size() * sizeof(std::uint32_t);
  // Folded matrices start on a 256-byte boundary like the GEMV kernels'
  // other weights in a well-aligned file.
  const std::size_t folded_offset = (sign_bytes + 255) / 256 * 256;
  const std::size_t folded_bytes =
      weights.folded_weights != nullptr ? weights.folded_weights->size() : 0;
  if (folded_bytes > SIZE_MAX - folded_offset) {
    if (error_msg)
      *error_msg = "rotation weight size overflow";
    return false;
  }
  if (!device.Allocate(folded_offset + folded_bytes, error_msg,
                       "rotation weights") ||
      !WeightUpload::Put({host.data()}, sign_bytes, device.get(), error_msg) ||
      (folded_bytes &&
       !WeightUpload::Put({weights.folded_weights->data()}, folded_bytes,
                          device.get() + folded_offset, error_msg)))
    return false;
  const auto* base = host.data();
  auto* device_base = device.As<std::uint32_t>();
  const auto rebind = [&](const std::uint32_t*& pointer) {
    if (pointer != nullptr) {
      pointer = device_base + (pointer - base);
    }
  };
  for (auto& layer : weights.layers) {
    rebind(layer.rotation.attn_in);
    rebind(layer.rotation.ssm_out_in);
    rebind(layer.rotation.attn_out_in);
    rebind(layer.rotation.ffn_in);
    rebind(layer.rotation.ffn_down_in);
  }
  rebind(weights.head_in_rotation);
  if (folded_bytes != 0) {
    const auto* folded_base = weights.folded_weights->data();
    auto* device_folded = device.As<std::uint8_t>() + folded_offset;
    for (auto& layer : weights.layers) {
      for (auto* tensor : {&layer.ssm_alpha, &layer.ssm_beta}) {
        if (IsFolded(weights, *tensor)) {
          const auto offset =
              static_cast<const std::uint8_t*>(tensor->data) - folded_base;
          tensor->data = device_folded + offset;
          tensor->available_bytes = folded_bytes - offset;
        }
      }
    }
  }
  return true;
}

std::vector<models::QwenTensorRef*> Exl3Refs(models::QwenModelWeights& w) {
  std::vector<models::QwenTensorRef*> refs;
  const auto add = [&](models::QwenTensorRef& t) {
    if (t.exl3 != nullptr)
      refs.push_back(&t);
  };
  add(w.output);
  for (auto& l : w.layers)
    models::qwen::VisitLayerWeights(
        w.config, l.is_full_attention,
        [&](const auto& field) { add(l.*field.member); });
  return refs;
}

// Uploads every EXL3 projection into one allocation (every trellis and scale
// vector 256-byte aligned), rebinds the references to the device descriptors
// and drops the host copies. Returns the device bytes, or 0 on failure.
std::size_t UploadExl3(models::QwenModelWeights& weights,
                       std::string* error_msg) {
  const auto refs = Exl3Refs(weights);
  auto storage = std::make_shared<models::QwenExl3Storage>();
  core::WeightBudget budget;
  for (const auto* ref : refs) {
    const auto& h = *ref->exl3;
    if (!quant::exl3::FastKernelsSupport(h.codebook, h.rate, h.k, h.n)) {
      if (error_msg)
        *error_msg = "unsupported EXL3 projection dimensions or trellis format";
      return 0;
    }
    budget.Add(Exl3LinearBytes(h));
  }
  auto buffer = std::make_shared<core::hip::DeviceBuffer<>>();
  if (!buffer->Allocate(budget.bytes, error_msg, "EXL3 projections"))
    return 0;
  auto* base = buffer->get();
  storage->device_bytes = buffer->bytes();
  storage->device_buffer = std::shared_ptr<void>(std::move(buffer), base);
  storage->device.reserve(refs.size());  // views must not move
  std::size_t offset = 0;
  try {
    for (auto* ref : refs) {
      quant::exl3::DeviceLinear view;
      core::weights::Exl3HostLinear host;
      host.view = *ref->exl3;
      if (!PutExl3Linear(host, nullptr, 0, base + offset, view, error_msg))
        return 0;
      offset += Exl3LinearBytes(view);
      storage->device.push_back(view);
      ref->exl3 = &storage->device.back();
      ref->data = view.trellis;
      ref->available_bytes = view.TrellisBytes();
    }
  } catch (const std::exception& e) {
    if (error_msg != nullptr)
      *error_msg = e.what();
    return 0;
  }
  weights.exl3_storage = storage;  // releases the host copies
  std::vector<const quant::exl3::DeviceLinear*> views;
  views.reserve(storage->device.size());
  for (const auto& view : storage->device)
    views.push_back(&view);
  quant::exl3::LogReferencePath("qwen", views);
  return storage->device_bytes;
}

}  // namespace

QwenGpuModel::QwenGpuModel(
    std::shared_ptr<const core::GgufReader> reader,
    models::QwenModelWeights weights,
    std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
    ResidentWeights weight_regions,
    std::shared_ptr<models::qwen::vision::Encoder> vision,
    core::hip::DeviceBuffer<> rotation_signs,
    std::shared_ptr<const adapt::AbliterationProfile> abliteration,
    core::hip::DeviceBuffer<float> abliteration_directions,
    sampling::TextModelPreset sampling_preset,
    std::unique_ptr<const QwenLoraDevice> lora)
    : reader_(std::move(reader)),
      weights_(std::move(weights)),
      tokenizer_(std::move(tokenizer)),
      weight_regions_(std::move(weight_regions)),
      vision_(std::move(vision)),
      rotation_signs_(std::move(rotation_signs)),
      abliteration_(std::move(abliteration)),
      abliteration_directions_(std::move(abliteration_directions)),
      row_terms_(abliteration_directions_.get(), weights_.config.num_layers,
                 weights_.config.hidden_size),
      lora_(std::move(lora)),
      terms_(weights_, lora_.get()),
      sampling_preset_(sampling_preset) {}

std::shared_ptr<const adapt::SessionLoras> QwenGpuModel::AllLoras() const {
  const auto registry = Loras();
  if (!registry)
    return nullptr;
  std::vector<adapt::LoraChoice> all;
  for (const auto& adapter : registry->adapters())
    all.push_back({adapter.name, std::nullopt});
  return std::make_shared<const adapt::SessionLoras>(registry->Select(all));
}

std::size_t QwenGpuModel::GetResidentBytes() const noexcept {
  core::WeightBudget total{weight_regions_.bytes()};
  total.Add(rotation_signs_.bytes());
  total.Add(abliteration_directions_.bytes());
  if (weights_.exl3_storage)
    total.Add(weights_.exl3_storage->device_bytes);
  if (vision_)
    total.Add(vision_->ResidentBytes());
  if (lora_)
    total.Add(lora_->WeightBytes());
  return total.bytes;
}

std::shared_ptr<const QwenGpuModel> QwenGpuModel::CreateFromGguf(
    std::shared_ptr<const core::GgufReader> reader, std::string* error_msg,
    std::shared_ptr<models::qwen::vision::Encoder> vision,
    const std::string& abliteration_profile,
    std::span<const adapt::LoraSpec> lora) {
  if (reader == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "GGUF reader must not be null";
    }
    return nullptr;
  }
  // The artifact as opened: a native pack's reader is replaced below.
  const auto artifact = reader;

  if (!tokenization::QwenChatTemplate::ValidateGgufTemplate(
          *reader, error_msg,
          models::qwen::RequiresPinnedChatTemplate(*reader))) {
    return nullptr;
  }

  std::optional<models::QwenModelWeights> weights_opt;
  if (reader->GetMetadataBool(quant::exl3::kNativeKey).value_or(false)) {
    // The projections retain EXL3 storage. Other tensors share one packed
    // region with the original typed metadata.
    auto loaded = models::qwen_exl3::LoadFromDirectory(*reader, error_msg);
    if (!loaded)
      return nullptr;
    reader = std::move(loaded->reader);
    weights_opt = std::move(loaded->weights);
  } else if (reader->FindMetadata(quant::exl3::kCheckpointKey)) {
    if (error_msg != nullptr)
      *error_msg =
          "EXL3 metadata sidecar files are not supported; pass the EXL3 pack "
          "directory";
    return nullptr;
  } else {
    weights_opt = models::QwenModelWeights::LoadFromGguf(*reader, error_msg);
  }
  if (!weights_opt.has_value()) {
    return nullptr;
  }
  std::shared_ptr<const adapt::AbliterationProfile> abliteration;
  try {
    // Only the explicit option loads a profile; none is discovered.
    if (!abliteration_profile.empty())
      abliteration = adapt::LoadAbliterationOption(
          abliteration_profile, weights_opt->config.hidden_size,
          weights_opt->config.num_layers,
          models::qwen::ArtifactIdentity(*artifact),
          adapt::kAbliterationWriterBeforeResidual);
    // Detection (dynamic profiles) runs only in the Flash-Next engine.
    if (abliteration && abliteration->additive)
      throw std::invalid_argument(
          "abliteration: Qwen3.8-27B applies no additive (\"mode\": \"add\") "
          "profile");
    if (abliteration && abliteration->trigger)
      throw std::invalid_argument(
          "abliteration: Qwen3.8-27B applies no profile 'trigger'; "
          "load a profile without one");
  } catch (const std::exception& e) {
    if (error_msg != nullptr)
      *error_msg = e.what();
    return nullptr;
  }

  auto tokenizer =
      tokenization::QwenTokenizer::CreateFromGguf(*reader, error_msg);
  if (!tokenizer)
    return nullptr;

  ResidentWeights weight_regions;
  if (!weight_regions.MapShards(*reader, error_msg)) {
    return nullptr;
  }

  const auto remap = [&](models::QwenTensorRef& tensor) {
    // Folded alpha/beta live in host memory until UploadRotationSigns; EXL3
    // projections are uploaded by UploadExl3.
    if (tensor.empty() || tensor.exl3 || IsFolded(*weights_opt, tensor))
      return true;
    const auto bytes = tensor.EncodedSizeBytes();
    if (!bytes)
      return false;
    tensor.data =
        weight_regions.Resolve(tensor.data, bytes, &tensor.available_bytes);
    return tensor.data != nullptr;
  };
  bool remapped = remap(weights_opt->token_embd) &&
                  remap(weights_opt->output_norm) && remap(weights_opt->output);
  for (auto& layer : weights_opt->layers) {
    models::qwen::VisitLayerWeights(
        weights_opt->config, layer.is_full_attention, [&](const auto& field) {
          remapped = remapped && remap(layer.*field.member);
        });
  }
  if (!remapped) {
    if (error_msg != nullptr) {
      *error_msg = "A Qwen tensor does not belong to any mapped GGUF shard";
    }
    return nullptr;
  }

  if (weights_opt->exl3_storage && !UploadExl3(*weights_opt, error_msg))
    return nullptr;

  // Before UploadRotationSigns: a rotated input group's A is folded with
  // the host sign vectors.
  std::unique_ptr<const QwenLoraDevice> lora_device;
  if (!lora.empty()) {
    std::string lora_error;
    try {
      auto registry = std::make_shared<const adapt::LoraRegistry>(
          lora, models::qwen::AdaptationSchemaFor(weights_opt->config));
      lora_device =
          UploadQwenLoras(std::move(registry), *weights_opt, &lora_error);
    } catch (const std::exception& e) {
      lora_error = e.what();
    }
    if (!lora_device) {
      if (error_msg != nullptr)
        *error_msg = lora_error.empty() ? "LoRA upload failed" : lora_error;
      return nullptr;
    }
  }

  core::hip::DeviceBuffer<> rotation_signs;
  if (!UploadRotationSigns(*weights_opt, rotation_signs, error_msg))
    return nullptr;
  core::hip::DeviceBuffer<float> abliteration_directions;
  if (abliteration) {
    const std::span rows(abliteration->directions);
    if (!abliteration_directions.Allocate(rows.size_bytes(), error_msg,
                                          "abliteration directions") ||
        !WeightUpload::Put({rows.data()}, rows.size_bytes(),
                           abliteration_directions.get(), error_msg))
      return nullptr;
  }

  std::shared_ptr<const tokenization::QwenTokenizer> shared_tokenizer(
      std::move(tokenizer));
  return std::make_shared<const QwenGpuModel>(
      std::move(reader), std::move(*weights_opt), std::move(shared_tokenizer),
      std::move(weight_regions), std::move(vision), std::move(rotation_signs),
      std::move(abliteration), std::move(abliteration_directions),
      models::qwen::SamplingPresetOf(*artifact), std::move(lora_device));
}

std::unique_ptr<QwenGpuExecutor> QwenGpuExecutor::Create(
    std::shared_ptr<const QwenGpuModel> model, std::string* error_msg,
    std::uint32_t max_context, QwenExecutionPolicy policy) {
  if (model == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "Qwen GPU model must not be null";
    }
    return nullptr;
  }
  if (const auto unsupported = QwenExecutionPolicyUnsupportedReason(policy);
      !unsupported.empty()) {
    if (error_msg != nullptr) {
      *error_msg = unsupported;
    }
    return nullptr;
  }

  const auto& config = model->GetConfig();
  const std::uint32_t model_context =
      config.context_length > 0 ? config.context_length : max_context;
  if (max_context == 0 || max_context > model_context) {
    if (error_msg != nullptr) {
      *error_msg = "Requested GPU context exceeds the model context length";
    }
    return nullptr;
  }

  return std::make_unique<QwenGpuExecutor>(std::move(model), max_context,
                                           policy);
}

std::unique_ptr<QwenGpuExecutor> QwenGpuExecutor::CreateFromGguf(
    std::shared_ptr<const core::GgufReader> reader, std::string* error_msg,
    std::uint32_t max_context, QwenExecutionPolicy policy,
    std::span<const adapt::LoraSpec> lora) {
  // Refuse before mapping weights; Create repeats the same check.
  if (const auto unsupported = QwenExecutionPolicyUnsupportedReason(policy);
      !unsupported.empty()) {
    if (error_msg != nullptr) {
      *error_msg = unsupported;
    }
    return nullptr;
  }
  auto model =
      QwenGpuModel::CreateFromGguf(std::move(reader), error_msg, {}, {}, lora);
  if (model == nullptr) {
    return nullptr;
  }
  auto executor = Create(model, error_msg, max_context, policy);
  if (executor != nullptr && !lora.empty()) {
    try {
      executor->ConfigureLora(model->AllLoras());
    } catch (const std::exception& e) {
      if (error_msg != nullptr)
        *error_msg = std::string("--lora: ") + e.what();
      return nullptr;
    }
  }
  return executor;
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
