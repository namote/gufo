#pragma once

#include <string_view>

namespace gufo::server {

struct TextModelOption {
  std::string_view flag;
  std::string_view help;
  std::string_view invalid_value;
  bool (*accepts)(std::string_view);
  std::string_view metavar{"MODE"};
};

}  // namespace gufo::server
