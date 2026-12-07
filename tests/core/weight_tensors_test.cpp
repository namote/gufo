#include "src/core/weight_tensors.hpp"

#include <array>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "src/core/weights/reencode.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {

void Check(bool ok) {
  if (!ok)
    throw std::runtime_error("unexpected tensor shard contents");
}

void WriteShard(const std::filesystem::path& path, std::string header,
                char byte) {
  std::ofstream out(path, std::ios::binary);
  std::uint64_t size = header.size();
  for (unsigned i = 0; i < 8; ++i) {
    out.put(static_cast<char>(size & 255));
    size >>= 8;
  }
  out << header;
  out.put(byte);
  Check(out.good());
}

}  // namespace

int main() {
  using namespace gufo::core::weights;
  using gufo::core::GgmlType;
  // Two padded F16 destination rows from deliberately byte-aligned BF16.
  std::array<std::uint8_t, 9> input{0, 0x80, 0x3f, 0x00, 0xc0,
                                    0, 0x40, 0,    0x3f};
  std::array<std::uint16_t, 6> output;
  output.fill(0xffff);
  DecodeFloatRows(GgmlType::kBF16, GgmlType::kF16, input.data() + 1, 4, 2, 2,
                  reinterpret_cast<std::uint8_t*>(output.data()), 6, 2);
  Check((output ==
         std::array<std::uint16_t, 6>{0x3c00, 0xc000, 0, 0x4000, 0x3800, 0}));
  TemporaryDirectory directory("gufo-tensor-shards");
  const auto first = directory.path() / "first",
             second = directory.path() / "second";
  WriteShard(
      first,
      R"({"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"unused":0})",
      'a');
  WriteShard(second, R"({"w":{"dtype":"u8","data_offsets":[0,1]}})", 'b');
  {
    MappedWeights weights;
    bool rejected = false;
    try {
      weights.LoadShard(first, {});
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    Check(rejected && weights.store->size() == 0 && weights.mappings.empty());
    weights.LoadShard(first, {.skip_invalid_entries = true});
    const auto* w = weights.store->Find("w");
    Check(w && *w->data == std::byte{'a'} && w->NumElements() == 1);
    rejected = false;
    try {
      weights.LoadShard(second, {.allow_lowercase_dtype = true});
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    Check(rejected && weights.store->size() == 1 &&
          weights.mappings.size() == 1);
    weights.LoadShard(
        second, {.allow_lowercase_dtype = true, .allow_duplicates = true});
    Check(weights.store->size() == 2 && weights.store->Find("w") == w);
    const auto regions = weights.RegionsFor("w");
    Check(regions.size() == 2 && weights.RegionsFor("unused").empty());
    Check(regions[0].size > 0 &&
          regions[0].data[regions[0].size - 1] == std::byte{'a'});
    Check(regions[1].size > 0 &&
          regions[1].data[regions[1].size - 1] == std::byte{'b'});
  }
}
