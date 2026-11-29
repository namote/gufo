#include "src/models/inkling2/dspark_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <system_error>
#include <thread>
#include <vector>

namespace gufo::models::inkling2 {
namespace {

bool Fail(std::string* why, std::string message) {
  if (why != nullptr)
    *why = std::move(message);
  return false;
}

}  // namespace

std::optional<DraftMatrixType> ClassifyDraftMatrices(
    const DraftTensorLookup& find, std::string* why) {
  std::optional<core::GgmlType> common;
  for (int l = 0; l < kDraftLayers; ++l) {
    for (const auto& m : kDraftMatrices) {
      const std::string name =
          "blk." + std::to_string(l) + "." + std::string(m.suffix);
      const auto t = find(name);
      if (!t) {
        Fail(why, "missing tensor " + name);
        return std::nullopt;
      }
      if (t->elements != m.elements) {
        Fail(why, "unexpected tensor " + name + " (" +
                      std::to_string(t->elements) + " values, expected " +
                      std::to_string(m.elements) + ")");
        return std::nullopt;
      }
      if (t->type != core::GgmlType::kQ8_0 &&
          t->type != core::GgmlType::kBF16) {
        Fail(why, name + " is " + std::string(core::ToString(t->type)) +
                      ", expected Q8_0 or BF16");
        return std::nullopt;
      }
      if (common && *common != t->type) {
        Fail(why, name + " is " + std::string(core::ToString(t->type)) +
                      ", the other layer matrices " +
                      std::string(core::ToString(*common)));
        return std::nullopt;
      }
      common = t->type;
    }
  }
  return *common == core::GgmlType::kQ8_0 ? DraftMatrixType::kQ8_0
                                          : DraftMatrixType::kBF16;
}

std::optional<DraftMatrixType> ClassifyDraftMatrices(
    const core::GgufReader& reader, std::string* why) {
  return ClassifyDraftMatrices(
      [&](std::string_view name) -> std::optional<DraftTensorMeta> {
        const auto* t = reader.FindTensor(name);
        if (t == nullptr)
          return std::nullopt;
        return DraftTensorMeta{t->type, t->ElementCount()};
      },
      why);
}

namespace {

/// IEEE binary16 bits of a finite F32, round to nearest even (as F16C's
/// _cvtss_sh(x, 0), which ggml's FP32_TO_FP16 uses), overflow to infinity.
std::uint16_t F32ToF16Rne(float f) {
  std::uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  const std::uint32_t sign = (x >> 16) & 0x8000u;
  const std::uint32_t mag = x & 0x7FFFFFFFu;
  if (mag >= 0x47800000u)  // >= 65536 (or inf / NaN): not reached here
    return static_cast<std::uint16_t>(sign |
                                      (mag > 0x7F800000u ? 0x7E00u : 0x7C00u));
  if (mag < 0x38800000u) {  // below 2^-14: a subnormal half (or zero)
    if (mag < 0x33000000u)  // below 2^-25: rounds to zero
      return static_cast<std::uint16_t>(sign);
    const std::uint32_t m = (mag & 0x7FFFFFu) | 0x800000u;
    const int shift = 126 - static_cast<int>(mag >> 23);  // 14..24
    const std::uint32_t q = m >> shift, rem = m & ((1u << shift) - 1),
                        half = 1u << (shift - 1);
    const std::uint32_t r = q + (rem > half || (rem == half && (q & 1u)));
    return static_cast<std::uint16_t>(sign | r);
  }
  // normal: rebias and round the 13 dropped bits (a carry into the exponent
  // is right, up to infinity)
  const std::uint32_t r =
      ((mag - 0x38000000u) + 0xFFFu + ((mag >> 13) & 1u)) >> 13;
  return static_cast<std::uint16_t>(sign | r);
}

}  // namespace

void QuantizeBf16ToQ8_0(const std::uint16_t* src, std::uint64_t n,
                        std::uint8_t* dst) {
  for (std::uint64_t b = 0; b < n / 32; ++b) {
    float x[32];
    float amax = 0.f;
    for (int j = 0; j < 32; ++j) {
      const std::uint32_t u = static_cast<std::uint32_t>(src[b * 32 + j]) << 16;
      std::memcpy(&x[j], &u, 4);
      amax = std::max(amax, std::fabs(x[j]));
    }
    const float d = amax / ((1 << 7) - 1);
    const float id = d != 0.f ? 1.0f / d : 0.0f;
    std::uint8_t* blk = dst + b * 34;
    const std::uint16_t dh = F32ToF16Rne(d);
    std::memcpy(blk, &dh, 2);
    for (int j = 0; j < 32; ++j) {
      const float x0 = x[j] * id;
      blk[2 + j] =
          static_cast<std::uint8_t>(static_cast<std::int8_t>(std::roundf(x0)));
    }
  }
}

void QuantizeBf16ToQ8_0Parallel(const std::uint16_t* src, std::uint64_t n,
                                std::uint8_t* dst) {
  const std::uint64_t blocks = n / 32;
  const unsigned nt = static_cast<unsigned>(std::clamp<std::uint64_t>(
      std::min<std::uint64_t>(std::thread::hardware_concurrency(), blocks), 1,
      16));
  const auto slice = [&](unsigned i) {
    const std::uint64_t b0 = blocks * i / nt, b1 = blocks * (i + 1) / nt;
    QuantizeBf16ToQ8_0(src + b0 * 32, (b1 - b0) * 32, dst + b0 * 34);
  };
  std::vector<std::thread> pool;
  pool.reserve(nt);
  unsigned started = 0;
  try {
    for (; started + 1 < nt; ++started)
      pool.emplace_back(slice, started);
  } catch (const std::system_error&) {
    // no more threads: this one quantizes the slices not started
  }
  for (unsigned i = started; i < nt; ++i)
    slice(i);
  for (auto& th : pool)
    th.join();
}

bool DraftTargetSupported(core::GgmlType token_embd, core::GgmlType output,
                          std::string* why) {
  const auto ok = [](core::GgmlType t) {
    return t == core::GgmlType::kQ8_0 || t == core::GgmlType::kBF16;
  };
  if (!ok(token_embd))
    return Fail(why, "DSpark needs a Q8_0 or BF16 token embedding, not " +
                         std::string(core::ToString(token_embd)));
  if (!ok(output))
    return Fail(why, "DSpark needs a Q8_0 or BF16 LM head, not " +
                         std::string(core::ToString(output)));
  return true;
}

}  // namespace gufo::models::inkling2
