#ifndef GUFO_SERVER_COLLECTION_JOBS_HPP_
#define GUFO_SERVER_COLLECTION_JOBS_HPP_

// In-server activation collection (`gufo serve --collect-dir DIR`):
// `POST /v1/abliteration/jobs` schedules collect, answers or segments records
// on the loaded runner at low priority. It writes manifest.json, <id>.json and
// <id>.f32 under DIR/<name>. `GET /v1/abliteration/jobs/{key}?since=n` polls
// it.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/core/json.hpp"
#include "src/core/text/collection.hpp"

namespace gufo::server {

/// Jobs kept in memory, finished ones included; the oldest finished job is
/// forgotten to admit a new one. Files on disk stay.
inline constexpr std::size_t kMaxCollectionJobs = 64;
/// The largest job body an authorized client may send.
inline constexpr std::size_t kMaxCollectionJobBytes = std::size_t{64} << 20;

/// A refused job request: the HTTP status and error code.
class CollectionJobError : public std::runtime_error {
public:
  CollectionJobError(int status, std::string code, const std::string& message)
      : std::runtime_error(message), status_(status), code_(std::move(code)) {}
  [[nodiscard]] int status() const noexcept { return status_; }
  [[nodiscard]] const std::string& code() const noexcept { return code_; }

private:
  int status_;
  std::string code_;
};

struct CollectionJobOptions {
  /// `--collect-dir`: collections are written to root/<name>.
  std::filesystem::path root;
  std::shared_ptr<CollectionRunner> runner;
  std::size_t max_jobs{kMaxCollectionJobs};
  /// Tests: deterministic keys. Default: 128 random bits as hex.
  std::function<std::string()> key_factory;
};

/// Keyed collection jobs, run one at a time on a worker thread in arrival
/// order. Thread-safe.
class CollectionJobService {
public:
  explicit CollectionJobService(CollectionJobOptions options);
  ~CollectionJobService();
  CollectionJobService(const CollectionJobService&) = delete;
  CollectionJobService& operator=(const CollectionJobService&) = delete;

  /// Validates a `POST /v1/abliteration/jobs` body and queues the job:
  /// {"job": key, "status": "queued"}. Throws CollectionJobError.
  [[nodiscard]] json::Value Create(std::string_view body);
  /// The job with the results after sequence `since`. Throws
  /// CollectionJobError (404) for an unknown key.
  [[nodiscard]] json::Value Get(std::string_view key, std::size_t since) const;
  /// Every kept job without its results, newest first.
  [[nodiscard]] json::Value List() const;
  /// Cancels a queued or running job (its snapshot), or forgets a finished
  /// one ({"job": key, "deleted": true}). Throws CollectionJobError (404).
  [[nodiscard]] json::Value Delete(std::string_view key);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] bool IsCollectionJobsPath(std::string_view path) noexcept;
[[nodiscard]] HttpResponse HandleCollectionJobsRequest(
    const HttpRequest& request, CollectionJobService& service);

}  // namespace gufo::server

#endif  // GUFO_SERVER_COLLECTION_JOBS_HPP_
