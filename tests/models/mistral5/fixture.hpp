#ifndef GUFO_TESTS_MODELS_MISTRAL5_FIXTURE_HPP_
#define GUFO_TESTS_MODELS_MISTRAL5_FIXTURE_HPP_

// The released params.json, copied beside the tests so the CPU checks run
// without the checkpoint.

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "src/core/json_file.hpp"

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::cerr << "FAIL: " << what << "\n";
  }
}

[[maybe_unused]] gufo::json::Value Fixture() {
  return gufo::json::parse_file(MISTRAL5_PARAMS_FIXTURE, 1U << 20,
                                gufo::json::ParseMode::kUtf8);
}

// Runs `parse` and checks that it throws a message containing `reason`.
template<class Parse>
void Rejects(Parse parse, const std::string& reason, const std::string& what) {
  try {
    parse();
    Check(false, what + ": accepted");
  } catch (const std::exception& e) {
    Check(std::string(e.what()).find(reason) != std::string::npos,
          what + ": expected \"" + reason + "\", got \"" + e.what() + "\"");
  }
}

}  // namespace

#endif  // GUFO_TESTS_MODELS_MISTRAL5_FIXTURE_HPP_
