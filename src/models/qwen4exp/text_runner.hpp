#ifndef GUFO_MODELS_QWEN4EXP_TEXT_RUNNER_HPP_
#define GUFO_MODELS_QWEN4EXP_TEXT_RUNNER_HPP_

#include "src/core/text/model_registry.hpp"
namespace gufo::models::qwen4exp {
class Model;
}

namespace gufo::server {

TextModelBuilder BindTextModel(std::shared_ptr<models::qwen4exp::Model> model);
std::shared_ptr<TextModelRunner> CreateQwenFlashNextTextRunner(
    std::shared_ptr<models::qwen4exp::Model>, std::uint32_t);

}  // namespace gufo::server

#endif  // GUFO_MODELS_QWEN4EXP_TEXT_RUNNER_HPP_
