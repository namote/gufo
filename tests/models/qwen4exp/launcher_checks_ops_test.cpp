// Launchers refuse shapes their kernels do not cover before any launch: a
// throw (or a false return where the contract has one) instead of a silent
// return that leaves stale output or launches garbage.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace {

void ExpectInvalid(const char* name, const std::function<void()>& call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error(std::string(name) +
                           " accepted an unsupported shape");
}

void CheckNoLaunch(const char* name) {
  // The refused calls queue nothing: the default stream stays clean.
  if (hipDeviceSynchronize() != hipSuccess || hipGetLastError() != hipSuccess)
    throw std::runtime_error(std::string(name) + " left a launch error");
}

}  // namespace

int main() {
  try {
    // Never dereferenced: every refused call throws before its first launch.
    auto* f = reinterpret_cast<float*>(std::uintptr_t{256});
    auto* h = reinterpret_cast<__half*>(std::uintptr_t{256});
    auto* u = reinterpret_cast<std::uint32_t*>(std::uintptr_t{256});
    auto* i = reinterpret_cast<std::int32_t*>(std::uintptr_t{256});

    // Positive dimensions and a complete GQA mapping are required.
    ExpectInvalid("Attention empty head", [&] {
      q::Attention(f, h, h, u, 1, f, nullptr, 1, 1, u, 24, 2, 0, 4, nullptr, u,
                   u, 16);
    });
    ExpectInvalid("Attention fractional GQA", [&] {
      q::Attention(f, h, h, u, 1, f, nullptr, 1, 1, u, 11, 2, 256, 4, nullptr,
                   u, u, 16);
    });
    ExpectInvalid("Attention zero selection ratio", [&] {
      q::Attention(f, h, h, u, 1, f, nullptr, 1, 1, u, 20, 2, 256, 0, nullptr);
    });
    ExpectInvalid("Attention no KV heads", [&] {
      q::Attention(f, h, h, u, 1, f, nullptr, 1, 1, u, 24, 0, 256, 4, nullptr);
    });
    CheckNoLaunch("Attention");

    ExpectInvalid("SelectBlocks zero heads", [&] {
      q::SelectBlocks(f, h, u, f, 1, u, 0, 0, 128, 4, 16, 1, 32, nullptr);
    });
    ExpectInvalid("SelectBlocks zero dim", [&] {
      q::SelectBlocks(f, h, u, f, 1, u, 0, 4, 0, 4, 16, 1, 32, nullptr);
    });
    ExpectInvalid("RotateKvRows unsupported width", [&] {
      q::RotateKvRows(h, h, 1, 5, u, nullptr, q::kKvarnRingRows, 96);
    });
    q::RotateKvRows(h, h, 0, 2, u, nullptr);  // empty pass: nothing to do
    CheckNoLaunch("SelectBlocks/RotateKvRows");

    // In-place inject partials need the vec4 partial stride.
    const std::uint32_t hidden = 2048;
    const std::uint32_t vec4_parts = q::HcInjectPartsVec4(hidden);
    ExpectInvalid("HcCombineF16 in-place inject stride", [&] {
      q::HcCombineF16(f, f, f, vec4_parts + 1, f, h, u, 1, hidden, 4, 1e-6F,
                      nullptr, f, f, f);
    });
    ExpectInvalid("HcCombineMoeF16 in-place inject stride", [&] {
      q::HcCombineMoeF16(f, h, f, f, f, 9, 8, f, vec4_parts + 1, f, h, u, 1,
                         hidden, 4, 1e-6F, nullptr, f, f, f, f);
    });
    ExpectInvalid("HcMixEpilogue 9 streams", [&] {
      q::HcMixEpilogue(f, f, f, f, f, 1, hidden, 9, nullptr);
    });
    ExpectInvalid("HcMixEpilogue 0 streams", [&] {
      q::HcMixEpilogue(f, f, f, f, f, 1, hidden, 0, nullptr);
    });
    CheckNoLaunch("HC");

    // Router and routed glue capacities.
    ExpectInvalid("RouterTopK 1025 experts",
                  [&] { q::RouterTopK(f, 1026, i, f, 1, 1025, 8, nullptr); });
    ExpectInvalid("RouterTopK k 33",
                  [&] { q::RouterTopK(f, 513, i, f, 1, 512, 33, nullptr); });
    ExpectInvalid("RouterTopK k > experts",
                  [&] { q::RouterTopK(f, 9, i, f, 1, 8, 9, nullptr); });
    ExpectInvalid("RouterTopKTiles 1025 experts", [&] {
      q::RouterTopKTiles(f, 1026, i, f, 1, 1025, 8, nullptr, u, u, 8, nullptr);
    });
    ExpectInvalid("RoutedCompact unrepresentable slot offsets", [&] {
      q::RoutedCompact(i, u, i, i, i, i, ~0U, 8, 1025, nullptr);
    });
    ExpectInvalid("MoeEpilogueVec4F16 dim 2046", [&] {
      q::MoeEpilogueVec4F16(h, f, f, f, 9, f, 1, 8, 2046, nullptr);
    });
    ExpectInvalid("MoeEpilogueVec4F16 misaligned rows", [&] {
      q::MoeEpilogueVec4F16(h + 1, f, f, f, 9, f, 1, 8, 2048, nullptr);
    });
    ExpectInvalid("QuantizeQ8Tiled k 48",
                  [&] { q::QuantizeQ8Tiled(f, u, 1, 48, nullptr); });
    CheckNoLaunch("router/MoE");

    // GatedDeltaNet's kernels take 128-wide heads only.
    bool fused = true;
    if (q::GatedDeltaNet(f, 768, f, 256, f, f, f, f, f, f, f, f, f, f, f, f,
                         nullptr, q::RollbackRows{}, q::RollbackRows{}, 1, 2, 4,
                         64, 4, false, false, 1e-6F, nullptr, nullptr, {}, 0,
                         nullptr, nullptr, false, nullptr,
                         q::GdnStateFormat::kFp32, nullptr, {}, &fused) ||
        fused)
      throw std::runtime_error("GatedDeltaNet accepted d = 64");
    CheckNoLaunch("GatedDeltaNet");
  } catch (const std::exception& error) {
    std::cerr << "launcher checks failed: " << error.what() << "\n";
    return 1;
  }
  std::cout << "Launcher shape checks: passed\n";
  return 0;
}
