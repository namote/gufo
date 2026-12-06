#ifndef GUFO_MODELS_QWEN_TEXT_RUNNER_HPP_
#define GUFO_MODELS_QWEN_TEXT_RUNNER_HPP_

#include "src/core/text/model_registry.hpp"
#include "src/models/qwen/hip/execution_policy.hpp"
namespace gufo::hip {
class QwenGpuModel;
}

namespace gufo::server {

TextModelBuilder BindTextModel(
    std::shared_ptr<const hip::QwenGpuModel> model,
    hip::QwenExecutionPolicy policy = hip::QwenExecutionPolicy::Production());

}  // namespace gufo::server

#endif  // GUFO_MODELS_QWEN_TEXT_RUNNER_HPP_
