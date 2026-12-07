#pragma once

#include <initializer_list>
#include <string_view>

namespace gufo::core {
class GgufReader;
}
namespace gufo::json {
class Value;
}
namespace gufo::models::qwen::vision {
void ValidateVisionConfig(const json::Value& object, unsigned output_width,
                          std::initializer_list<unsigned> deepstack = {});
void ValidateProcessorConfig(
    const json::Value& object,
    std::initializer_list<std::string_view> required = {});
void ValidateVisionConfig(const core::GgufReader& reader,
                          unsigned output_width);
}  // namespace gufo::models::qwen::vision
