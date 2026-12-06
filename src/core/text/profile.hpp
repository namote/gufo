#ifndef GUFO_CORE_TEXT_PROFILE_HPP_
#define GUFO_CORE_TEXT_PROFILE_HPP_

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace gufo::server {

/// A refused runtime profile update (`--allow-profile-updates`): the HTTP
/// status and OpenAI-style error code the server returns.
class ProfileUpdateError : public std::runtime_error {
public:
  ProfileUpdateError(int status, std::string code, const std::string& message)
      : std::runtime_error(message), status_(status), code_(std::move(code)) {}
  [[nodiscard]] int status() const noexcept { return status_; }
  [[nodiscard]] const std::string& code() const noexcept { return code_; }

private:
  int status_;
  std::string code_;
};

/// A loaded runtime abliteration profile as requests and /props see it:
/// geometry and defaults, never the direction vectors.
struct AbliterationInfo {
  /// The profile file name without `.json`; requests select it by this.
  std::string name;
  std::string schema;
  /// SHA-256 of the profile file.
  std::string identity;
  std::uint32_t layers{0};
  /// The default direction layer; empty for a v1 profile, whose one direction
  /// cannot be changed per request.
  std::optional<std::uint32_t> direction_layer;
  std::vector<float> attention;
  std::vector<float> mlp;
  std::vector<float> residual;
  /// Direction kinds a request may name in `direction_kind`; `rank` bounds
  /// the request's `directions`; then the profile defaults.
  std::vector<std::string> direction_kinds{"mean_diff"};
  std::uint32_t rank{1};
  std::string direction_kind{"mean_diff"};
  std::uint32_t direction_count{1};
  bool preserve_norm{false};
  /// An additive (steering, R5) profile: signed strengths.
  bool additive{false};
  /// "pca", "som" or empty.
  std::string subspace_method;
  /// Profiles a detection of this profile turns ON with it (`trigger.with`).
  std::vector<std::string> trigger_with;
  /// A dynamic profile's detector layer and threshold; empty for a profile
  /// that turns ON only when a request asks for it.
  std::optional<std::uint32_t> trigger_layer;
  std::optional<float> trigger_threshold;
  /// Its threshold for generated rows; empty: only the last prompt row
  /// turns the profile ON.
  std::optional<float> trigger_decode_threshold;
};

}  // namespace gufo::server

#endif  // GUFO_CORE_TEXT_PROFILE_HPP_
