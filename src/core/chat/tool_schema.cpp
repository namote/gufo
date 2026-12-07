#include "src/core/chat/tool_schema.hpp"

#include <cstddef>

#include "src/core/json.hpp"

namespace gufo::tokenization {

std::string SpaceJsonSeparators(std::string_view json, JsonSpacing style) {
  std::string output;
  output.reserve(json.size() + json.size() / 8);
  bool in_string = false;
  bool escaped = false;
  for (std::size_t index = 0; index < json.size(); ++index) {
    const char byte = json[index];
    output.push_back(byte);
    if (in_string) {
      if (escaped)
        escaped = false;
      else if (byte == '\\')
        escaped = true;
      else if (byte == '"')
        in_string = false;
    } else if (byte == '"') {
      in_string = true;
    } else if (byte == ':' || byte == ',') {
      if (style == JsonSpacing::kInsert || index + 1 == json.size() ||
          json[index + 1] != ' ')
        output.push_back(' ');
    }
  }
  return output;
}

std::string RenderToolSchema(const ChatTool& tool, ToolSchemaStyle style) {
  if (!tool.definition_json.empty())
    return SpaceJsonSeparators(tool.definition_json, style.spacing);
  const auto control = style.escape_other_control_bytes
                           ? json::Value::ControlBytes::kEscape
                           : json::Value::ControlBytes::kKeepUnescaped;
  std::string output = "{\"type\": \"function\", \"function\": {\"name\": ";
  output.append(json::Value::quote(tool.name, control));
  if (style.include_empty_description || !tool.description.empty()) {
    output.append(", \"description\": ");
    output.append(json::Value::quote(tool.description, control));
  }
  output.append(", \"parameters\": ");
  output.append(tool.parameters_json.empty()
                    ? "{}"
                    : SpaceJsonSeparators(tool.parameters_json, style.spacing));
  output.append("}}");
  return output;
}

}  // namespace gufo::tokenization
