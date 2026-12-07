#include "src/models/qwen_image_21/image_entry.hpp"

#include "src/models/qwen_image_21/model.hpp"
#include "src/models/qwen_image_21/weights.hpp"

namespace gufo::models::qwen_image_21 {
const media::image::Factory image_entry{
    "Qwen-Image-2.1", AcceptsPipeline,
    [](const std::filesystem::path& path) -> media::image::Runner {
      auto model = std::make_shared<Model>(path);
      return [model = std::move(model)](const Request& request,
                                        const CancellationCheck& cancelled) {
        return model->Generate(request, cancelled);
      };
    },
    ValidateRequest};
}  // namespace gufo::models::qwen_image_21
