#ifndef GUFO_SERVER_IMAGE_API_HPP_
#define GUFO_SERVER_IMAGE_API_HPP_

#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "src/core/media/image_generation.hpp"

namespace gufo::server {

struct HttpRequest;
struct HttpResponse;

class ImageService {
public:
  using Request = media::image::Request;
  using Result = media::image::Result;
  using CancellationCheck = media::image::CancellationCheck;
  using Runner =
      std::function<Result(const Request&, const CancellationCheck&)>;

  explicit ImageService(const std::filesystem::path& model_root,
                        std::optional<std::string> model_id = std::nullopt,
                        Runner runner = {});
  ~ImageService();
  const std::string& model_id() const { return model_id_; }
  Result Generate(const Request& request, const CancellationCheck& cancelled);

private:
  std::string model_id_;
  Runner runner_;
  const media::image::Factory* factory_{};
  std::timed_mutex gate_;
};

HttpResponse HandleImageApiRequest(const HttpRequest& request,
                                   ImageService& service);

}  // namespace gufo::server
#endif
