#include "src/core/platform/env.hpp"

#include <cstdlib>
#include <string>

namespace gufo::platform {

std::optional<std::string> GetEnv(std::string_view name) {
#if defined(_WIN32)
  char* value = nullptr;
  std::size_t length = 0;
  if (::_dupenv_s(&value, &length, std::string(name).c_str()) != 0 ||
      value == nullptr)
    return std::nullopt;
  std::string result(value);
  std::free(value);
  return result;
#else
  const char* value = std::getenv(std::string(name).c_str());
  if (value == nullptr)
    return std::nullopt;
  return std::string(value);
#endif
}

bool SetEnv(std::string_view name, std::string_view value) {
#if defined(_WIN32)
  return ::_putenv_s(std::string(name).c_str(), std::string(value).c_str()) ==
         0;
#else
  return ::setenv(std::string(name).c_str(), std::string(value).c_str(), 1) ==
         0;
#endif
}

bool UnsetEnv(std::string_view name) {
#if defined(_WIN32)
  return ::_putenv(std::string(name).append("=").c_str()) == 0;
#else
  return ::unsetenv(std::string(name).c_str()) == 0;
#endif
}

}  // namespace gufo::platform
