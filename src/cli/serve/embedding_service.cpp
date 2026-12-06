#include "src/cli/serve/embedding_service.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/core/logging.hpp"
namespace gufo::server {

struct EmbeddingService::Impl {
  explicit Impl(EmbeddingServiceOptions supplied)
      : options(std::move(supplied)) {
    const auto entries = EmbeddingEntries();
    const auto entry = std::ranges::find_if(entries, [&](const auto& factory) {
      return (!options.validate_model && options.runner) ||
             (!options.validate_model && entries.size() == 1) ||
             factory.accepts(options.model_root.string());
    });
    if (entry == entries.end()) {
      initialization_error = "unsupported embedding model directory";
      return;
    }
    context = entry->context;
    if (options.model_id.empty())
      options.model_id = entry->model_id;
    if (!options.runner) {
      native = entry->open(options.model_root, &initialization_error);
      if (!native)
        return;
    }
    ready = true;
  }
  EmbeddingServiceOptions options;
  std::size_t context{};
  EmbeddingModelFactory::Runner native;
  std::string initialization_error;
  // Serializes the injected runner, which has no device turns of its own.
  std::mutex runner_mutex;
  std::atomic<bool> device_lost{false};
  bool ready{false};
};

bool LoadSentenceTransformerPrompts(const std::filesystem::path& model_root,
                                    std::map<std::string, std::string>* prompts,
                                    std::string* error) {
  prompts->clear();
  const auto path = model_root / "config_sentence_transformers.json";
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return true;
  }
  const std::string text((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  try {
    const json::Value root = json::parse(text);
    const json::Value* table =
        root.is_object() ? root.find("prompts") : nullptr;
    if (table == nullptr || table->is_null()) {
      return true;
    }
    if (!table->is_object()) {
      *error = path.string() + ": 'prompts' must be an object";
      return false;
    }
    for (const auto& [name, value] : table->members()) {
      if (!value.is_string()) {
        *error = path.string() + ": prompt '" + name + "' must be a string";
        return false;
      }
      prompts->emplace(name, value.str());
    }
  } catch (const std::exception& parse_error) {
    *error = path.string() + ": " + parse_error.what();
    return false;
  }
  return true;
}

EmbeddingService::EmbeddingService(EmbeddingServiceOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {
  const auto& name = impl_->options.default_prompt_name;
  if (impl_->ready && !name.empty() && !impl_->options.prompts.contains(name)) {
    impl_->ready = false;
    impl_->initialization_error =
        "--default-prompt-name '" + name + "' is not a prompt of this model";
  }
}

const std::string* EmbeddingService::prompt(const std::string& name) const {
  const auto it = impl_->options.prompts.find(name);
  return it == impl_->options.prompts.end() ? nullptr : &it->second;
}

const std::string& EmbeddingService::default_prompt_name() const {
  return impl_->options.default_prompt_name;
}

EmbeddingService::~EmbeddingService() = default;

std::size_t EmbeddingService::max_input_tokens() const noexcept {
  return impl_->context;
}

bool EmbeddingService::ready() const noexcept {
  return impl_->ready;
}

bool EmbeddingService::device_lost() const noexcept {
  return impl_->device_lost.load(std::memory_order_acquire);
}

std::string EmbeddingService::initialization_error() const {
  return impl_->initialization_error;
}

std::string EmbeddingService::model_id() const {
  return impl_->options.model_id;
}

std::string EmbeddingService::backend_name() const {
  return "native-hip";
}

EmbeddingStatus EmbeddingService::Embed(
    const std::vector<std::string>& texts,
    const std::function<bool()>& is_cancelled, EmbeddingBatch* batch,
    std::string* error) {
  std::vector<EmbeddingInput> inputs;
  for (const auto& text : texts)
    inputs.push_back({{{EmbeddingPart::Type::kText, text}}});
  return EmbedInputs(inputs, is_cancelled, batch, error);
}

EmbeddingStatus EmbeddingService::EmbedInputs(
    const std::vector<EmbeddingInput>& inputs,
    const std::function<bool()>& is_cancelled, EmbeddingBatch* batch,
    std::string* error, const EmbeddingRequestOptions& request) {
  *batch = {};
  if (!impl_->ready) {
    if (error != nullptr) {
      *error = impl_->initialization_error;
    }
    return EmbeddingStatus::kFailed;
  }
  EmbeddingStatus status = EmbeddingStatus::kFailed;
  if (impl_->options.runner) {
    const std::lock_guard lock(impl_->runner_mutex);
    if (is_cancelled && is_cancelled()) {
      if (error != nullptr) {
        *error = "embedding request cancelled";
      }
      return EmbeddingStatus::kCancelled;
    }
    status = impl_->options.runner(inputs, request, batch, error);
  } else {
    status = impl_->native(inputs, request, is_cancelled, batch, error);
  }
  if (status == EmbeddingStatus::kDeviceLost &&
      !impl_->device_lost.exchange(true, std::memory_order_acq_rel)) {
    Logger::Error("embedding",
                  "event=device_lost remedy=restart reason=" +
                      (error != nullptr ? *error : std::string("unknown")));
  }
  return status;
}

}  // namespace gufo::server
