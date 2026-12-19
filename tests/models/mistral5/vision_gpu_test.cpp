// A 2 x 2 image has both axes, both row delimiters and a partial encoder
// chunk. Check the encoder and both consumers against the scalar definition.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <span>
#include <vector>

#include "src/models/mistral5/image.hpp"
#include "src/models/mistral5/reference.hpp"
#include "src/models/mistral5/runtime/executor.hpp"
#include "tests/models/mistral5/fixture.hpp"

namespace m5 = gufo::models::mistral5;
namespace rt = m5::runtime;

namespace {
using Row = std::span<const float>;

double LogSum(Row row) {
  const double high = *std::ranges::max_element(row);
  double sum = 0;
  for (const auto x : row)
    sum += std::exp(x - high);
  return high + std::log(sum);
}

double Kl(Row ref, Row device) {
  const auto a = LogSum(ref), b = LogSum(device);
  double sum = 0;
  for (std::size_t i = 0; i < ref.size(); ++i)
    sum += std::exp(ref[i] - a) * ((ref[i] - a) - (device[i] - b));
  return sum;
}

void CompareFeatures(Row ref, Row device) {
  double aa = 0, bb = 0, ab = 0, diff = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double a = ref[i], b = device[i];
    aa += a * a;
    bb += b * b;
    ab += a * b;
    diff += (b - a) * (b - a);
  }
  const auto cosine = ab / std::sqrt(aa * bb);
  const auto error = std::sqrt(diff / aa);
  std::cout << "image feature cosine=" << cosine << " relative L2=" << error
            << '\n';
  Check(cosine > 0.99 && error < 0.15, "vision embedding versus F32");
}

void Run(const char* root, hipStream_t stream) {
  const auto weights = m5::CheckpointWeights::Open(root);
  const auto& c = weights->config;
  const auto& v = c.vision.value();
  m5::ImagePixels image{};
  image.grid = {2, 2};
  const auto side = 2 * v.patch * v.merge;
  for (unsigned y = 0; y < side; ++y)
    for (unsigned x = 0; x < side; ++x) {
      image.rgb.push_back(3.5F * x / side - 1.8F);
      image.rgb.push_back(y >= side / 2 ? 1.7F : -1.2F);
      image.rgb.push_back((x + 3 * y) % 11 / 3.F - 1.5F);
    }
  const std::vector<std::int32_t> tokens{1, 3, 10, 10, 12, 10, 10, 13, 1091, 4};
  const std::int32_t anchor = 1268;
  m5::Reference ref(*weights, {.threads = 8});
  const auto features = ref.EncodeImage(image);
  const auto at = [&](std::size_t i) -> Row {
    if (i != 2 && i != 3 && i != 5 && i != 6)
      return {};
    const auto row = i < 5 ? i - 2 : i - 3;
    return Row(features).subspan(row * c.hidden, c.hidden);
  };
  std::vector<float> target(tokens.size() * c.vocab), draft(c.vocab),
      h(c.hidden);
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    ref.Step(tokens[i], std::span(target).subspan(i * c.vocab, c.vocab), at(i));
    ref.MtpStep(i + 1 < tokens.size() ? tokens[i + 1] : anchor, ref.Hidden(),
                draft, h, at(i + 1));
  }
  const auto model = rt::LoadDeviceModel(root, {.context = 128,
                                                .chunk_rows = 10,
                                                .all_row_logits = true,
                                                .draft_tokens = 3,
                                                .draft_vocab = 0,
                                                .kvarn_bits = 4});
  auto* tower = rt::VisionOf(*model);
  if (!tower)
    throw std::runtime_error("missing vision encoder");
  const auto text_bytes = rt::ResidentBytes(*model),
             pending = tower->PendingBytes();
  Check(pending && !tower->ResidentBytes(), "lazy vision weights");
  Rejects(
      [&] { tower->Encode(2, 2, 2, image.rgb, stream, [] { return true; }); },
      "cancelled", "cancel before uploading");
  Check(pending == tower->PendingBytes(), "cancel did not upload weights");
  std::vector<rt::EncodedImage> images;
  images.push_back(tower->Encode(2, 2, 2, image.rgb, stream));
  Check(!tower->PendingBytes() &&
            rt::ResidentBytes(*model) == text_bytes + pending,
        "vision weight accounting");
  std::vector<float> got(features.size());
  if (hipMemcpy(got.data(), images[0].features.get(),
                got.size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess)
    throw std::runtime_error("copying vision features");
  for (std::size_t i = 0; i < features.size(); i += c.hidden)
    CompareFeatures(Row(features).subspan(i, c.hidden),
                    Row(got).subspan(i, c.hidden));

  rt::Session session(model, stream);
  images.push_back(
      {2, 2, 2, gufo::core::hip::DeviceBuffer<float>(features.size())});
  Rejects([&] { session.Forward(tokens, {}, images); }, "layout",
          "overlapping images");
  images.pop_back();
  auto invalid = tokens;
  invalid[4] = 13;
  Rejects([&] { session.Forward(invalid, {}, images); }, "disagree",
          "wrong row delimiter");
  Check(!session.position(), "invalid inputs did not advance");

  const auto verify = [&](std::initializer_list<unsigned> ends) {
    session.Reset();
    std::vector<float> actual(target.size()), next(c.vocab);
    std::size_t start = 0;
    for (const auto end : ends) {
      // As in serving, a text-only chunk has no image bindings.
      const bool visual = start < 8 && end > 2;
      session.Forward(
          std::span(tokens).subspan(start, end - start),
          {.all_rows = true, .logits = actual.data() + start * c.vocab},
          visual ? rt::ImageRows(images) : rt::ImageRows{});
      start = end;
    }
    session.Draft(anchor, next);
    double sum = 0;
    for (std::size_t i = 0; i < target.size(); i += c.vocab)
      sum +=
          Kl(Row(target).subspan(i, c.vocab), Row(actual).subspan(i, c.vocab));
    const auto mean = sum / tokens.size(), mtp = Kl(draft, next);
    std::cout << "image chunks=" << ends.size() << " F32 mean KL=" << mean
              << " MTP KL=" << mtp << '\n';
    Check(mean < 0.02 && mtp < 0.05,
          "image prompt target and draft versus F32");
    return actual;
  };
  const auto whole = verify({10});
  const auto split = verify({2, 3, 6, 8, 10});
  for (std::size_t i = 0; i < whole.size(); i += c.vocab)
    Check(Kl(Row(whole).subspan(i, c.vocab), Row(split).subspan(i, c.vocab)) <
              0.001,
          "split image rows agree");
}
}  // namespace

int main() {
  const char* root = std::getenv("GUFO_MISTRAL5_MODEL");
  if (!root || !*root)
    return 77;
  hipStream_t stream{};
  if (hipStreamCreate(&stream) != hipSuccess)
    return 1;
  try {
    Run(root, stream);
  } catch (const std::exception& e) {
    Check(false, e.what());
  }
  (void)hipStreamDestroy(stream);
  return failures ? 1 : 0;
}
