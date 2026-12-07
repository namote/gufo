#pragma once

#include <string>
#include <string_view>

#include "src/core/chat/message.hpp"

namespace gufo::tokenization {

enum class JsonSpacing { kInsert, kPreserveExisting };

struct ToolSchemaStyle {
  JsonSpacing spacing;
  bool include_empty_description;
  bool escape_other_control_bytes;
};

std::string SpaceJsonSeparators(std::string_view json, JsonSpacing style);
std::string RenderToolSchema(const ChatTool& tool, ToolSchemaStyle style);

}  // namespace gufo::tokenization
