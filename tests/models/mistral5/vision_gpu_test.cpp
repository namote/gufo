// A 2 x 2 image has both axes, both row delimiters and a partial encoder
// chunk. Check the encoder and both consumers against the scalar definition.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <utility>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/host_convert.hpp"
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
  Check(cosine > 0.999 && error < 0.03, "vision embedding versus F32");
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
  // Independent tekken v15 ids for low effort, the image, "What is 2+2?"
  // and the assistant's first [THINK]. The draft predicts after this anchor.
  const std::vector<std::int32_t> tokens{
      1,     36,    3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
      2358,  23665, 37,   3,     10,   10,   12,   10,   10,   13,
      14603, 1460,  1032, 1050,  1043, 1050, 1063, 4};
  constexpr std::int32_t anchor = 34;
  constexpr unsigned first = 14, end_image = first + 6;
  m5::Reference ref(*weights, {.threads = 8});
  const auto features = ref.EncodeImage(image);
  const auto at = [&](std::size_t i) -> Row {
    if (i < first || i >= end_image || tokens[i] != 10)
      return {};
    const auto row = (i - first) / 3 * 2 + (i - first) % 3;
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
      [&] {
        tower->Encode(first, 2, 2, image.rgb, stream, [] { return true; });
      },
      "cancelled", "cancel before uploading");
  Check(pending == tower->PendingBytes(), "cancel did not upload weights");
  std::vector<rt::EncodedImage> images;
  images.push_back(tower->Encode(first, 2, 2, image.rgb, stream));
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
  images[0].first = 0;
  auto invalid = std::vector<std::int32_t>(tokens.begin() + first,
                                           tokens.begin() + end_image);
  images.push_back(
      {0, 2, 2, gufo::core::hip::DeviceBuffer<float>(features.size())});
  Rejects([&] { session.Forward(invalid, {}, images); }, "layout",
          "overlapping images");
  images.pop_back();
  invalid[2] = 13;
  Rejects([&] { session.Forward(invalid, {}, images); }, "disagree",
          "wrong row delimiter");
  Check(!session.position(), "invalid inputs did not advance");

  images[0].first = first;
  struct Scores {
    std::vector<float> logits, draft;
  };
  using Ends = std::initializer_list<unsigned>;
  const auto score = [&](const std::vector<std::int32_t>& ids, Ends ends,
                         bool inject) {
    session.Reset();
    // Reset rewinds these planes. Poison their rows so an omitted write
    // cannot inherit the preceding control's expected embedding.
    const auto cache = session.MtpCache();
    for (auto* plane : {cache.key, cache.value})
      if (hipMemsetAsync(plane, 0xff, ids.size() * cache.kv_row, stream) !=
          hipSuccess)
        throw std::runtime_error("poisoning MTP rows");
    Scores scores{std::vector<float>(target.size()),
                  std::vector<float>(c.vocab)};
    std::size_t start = 0;
    for (const auto end : ends) {
      // As in serving, a text-only chunk has no image bindings.
      const bool visual = inject && start < end_image && end > first;
      session.Forward(
          std::span(ids).subspan(start, end - start),
          {.all_rows = true, .logits = scores.logits.data() + start * c.vocab},
          visual ? rt::ImageRows(images) : rt::ImageRows{});
      start = end;
    }
    Check(session.mtp_position() == ids.size() - 1,
          "exactly the final MTP entry is owed");
    session.Draft(anchor, scores.draft);
    return scores;
  };

  // The six visual input rows include forced patch and delimiter positions
  // inside the picture. Report their error separately from the text and
  // the decision actually consumed by generation.
  const auto verify = [&](Ends ends) {
    const auto actual = score(tokens, ends, true);
    double text = 0, visual = 0, peak = 0;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const auto error = Kl(Row(target).subspan(i * c.vocab, c.vocab),
                            Row(actual.logits).subspan(i * c.vocab, c.vocab));
      if (i >= first && i < end_image)
        visual += error;
      else {
        text += error;
        peak = std::max(peak, error);
      }
    }
    text /= tokens.size() - (end_image - first);
    visual /= end_image - first;
    const auto last = Row(actual.logits).last(c.vocab);
    const auto final_kl = Kl(Row(target).last(c.vocab), last);
    const auto mtp = Kl(draft, actual.draft);
    std::cout << "image chunks=" << ends.size() << " F32 KL text=" << text
              << " max_text=" << peak << " visual=" << visual
              << " last=" << final_kl << " draft=" << mtp << '\n';
    Check(text < .02 && peak < .05 && visual < .30 && mtp < .05,
          "image prompt target and draft versus F32");
    Check(final_kl < .001 &&
              std::ranges::max_element(last) - last.begin() == anchor,
          "the prompt predicts the reasoning opener");
    return actual;
  };
  const Ends together{10, 20, 28}, divided{10, 15, 17, 20, 28},
      single{10, 14, 15, 17, 19, 28};
  const auto whole = verify(together);
  const auto split = verify(divided);
  for (std::size_t i = 0; i < target.size(); i += c.vocab)
    Check(Kl(Row(whole.logits).subspan(i, c.vocab),
             Row(split.logits).subspan(i, c.vocab)) < .001,
          "split prefill rows agree");
  const auto mixed = verify(single);
  Check(Kl(Row(whole.logits).last(c.vocab), Row(mixed.logits).last(c.vocab)) <
            .001,
        "single-row and multi-row passes agree at the generation frontier");

  // Check feature placement independently of differences between the
  // decoder's one-row and prefill arithmetic. Replacing four word ids with
  // their BF16 embeddings as an image must preserve all logits and the
  // shifted MTP cache at identical pass boundaries.
  auto words = tokens;
  std::vector<float> values;
  for (const auto& [offset, id] :
       {std::pair{0, 1046}, {1, 2425}, {3, 1349}, {4, 1785}}) {
    words[first + offset] = id;
    for (std::size_t k = 0; k < c.hidden; ++k) {
      std::uint16_t bits;
      std::memcpy(&bits, weights->embedding.data + 2 * (id * c.hidden + k), 2);
      values.push_back(gufo::quant::Bf16ToFloat(bits));
    }
  }
  if (hipMemcpy(images[0].features.get(), values.data(),
                values.size() * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess)
    throw std::runtime_error("uploading test features");
  const auto mtp_rows = [&] {
    const auto cache = session.MtpCache();
    const auto bytes = (tokens.size() - 1) * cache.kv_row;
    std::vector<std::uint16_t> rows(2 * bytes / sizeof(std::uint16_t));
    if (hipMemcpy(rows.data(), cache.key, bytes, hipMemcpyDeviceToHost) !=
            hipSuccess ||
        hipMemcpy(rows.data() + rows.size() / 2, cache.value, bytes,
                  hipMemcpyDeviceToHost) != hipSuccess)
      throw std::runtime_error("copying MTP rows");
    return rows;
  };
  for (const auto& ends : {together, divided, single}) {
    const auto plain = score(words, ends, false);
    const auto reference = mtp_rows();
    const auto injected = score(tokens, ends, true);
    const auto cache = mtp_rows();
    for (std::size_t i = 0; i < target.size(); i += c.vocab)
      Check(Kl(Row(plain.logits).subspan(i, c.vocab),
               Row(injected.logits).subspan(i, c.vocab)) < 1.e-7,
            "word embeddings on the visual path");
    Check(Kl(plain.draft, injected.draft) < 1.e-7,
          "draft after substituted image");
    double diff = 0, norm = 0;
    for (std::size_t i = 0; i < cache.size(); ++i) {
      const double a = gufo::quant::Fp16ToFloat(reference[i]);
      const double b = gufo::quant::Fp16ToFloat(cache[i]);
      diff += (a - b) * (a - b);
      norm += a * a;
    }
    Check(norm > 0 && std::sqrt(diff / norm) < 1.e-5,
          "shifted MTP image keys and values");
  }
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
