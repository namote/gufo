#include "src/core/quant/exl3/checkpoint.hpp"

#include <bit>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

#include "src/core/config_schema.hpp"
#include "src/core/mapped_safetensors.hpp"
#include "src/core/safetensors_reader.hpp"

namespace gufo::quant::exl3 {

struct Checkpoint::Shard {
  platform::ReadOnlyMappedFile file;
  std::filesystem::path path;
};

namespace {

[[noreturn]] void Fail(const std::string& message) {
  throw std::runtime_error("EXL3 checkpoint: " + message);
}

json::Value ReadJson(const std::filesystem::path& path) {
  return json::parse_file(path, SIZE_MAX, json::ParseMode::kUtf8);
}

DType ParseDType(const std::string& name) {
  if (name == "F16")
    return DType::kF16;
  if (name == "BF16")
    return DType::kBF16;
  if (name == "F32")
    return DType::kF32;
  if (name == "I16")
    return DType::kI16;
  if (name == "I32")
    return DType::kI32;
  if (name == "U8")
    return DType::kU8;
  return DType::kOther;
}

std::size_t ElementBytes(DType dtype) {
  switch (dtype) {
    case DType::kF16:
    case DType::kBF16:
    case DType::kI16:
      return 2;
    case DType::kF32:
    case DType::kI32:
      return 4;
    case DType::kU8:
      return 1;
    case DType::kOther:
      return 0;
  }
  return 0;
}

std::int64_t Integer(const json::Value& value, const std::string& what) {
  if (!value.is_number()) {
    Fail(what + " is not a number");
  }
  const double d = value.as_double();
  if (d < 0 || d > 9.0e15 ||
      d != static_cast<double>(static_cast<std::int64_t>(d))) {
    Fail(what + " is not a non-negative integer");
  }
  return static_cast<std::int64_t>(d);
}

QuantizationConfig ParseConfig(const json::Value& config,
                               const std::filesystem::path& path) {
  constexpr char key[] = "quantization_config";
  const auto* text = config.find("text_config");
  const auto* nested = text ? text->find(key) : nullptr;
  const auto* q = config.find(key);
  if (q && nested)
    Fail("duplicate quantization_config");
  if (!q)
    q = nested;
  if (q == nullptr || !q->is_object()) {
    Fail(path.string() + " has no quantization_config");
  }
  using namespace gufo::config;
  Object schema(*q);
  QuantizationConfig out;
  out.quant_method = schema.Member("quant_method").require_string();
  if (out.quant_method != "exl3")
    Fail(path.string() + ": unsupported quantization method " +
         out.quant_method);
  const auto string = [&](const char* key) {
    const auto* v = schema.find(key);
    return v ? v->require_string() : std::string{};
  };
  out.version = string("version");
  out.codebook = string("codebook");
  out.out_scales = string("out_scales");
  if (q->find("out_scales") && out.out_scales != "always" &&
      out.out_scales != "never" && out.out_scales != "auto")
    Fail("unknown output scale policy " + out.out_scales);
  if (q->find("codebook") && out.codebook != "mul1" && out.codebook != "mcg" &&
      out.codebook != "3inst")
    Fail("unknown codebook " + out.codebook);
  out.bits = schema.Optional(Field::Real("bits", 0));
  out.head_bits =
      static_cast<int>(schema.Optional(Field::Uint("head_bits", 0, INT32_MAX)));
  out.mtp_bits =
      static_cast<int>(schema.Optional(Field::Uint("mtp_bits", 0, INT32_MAX)));
  schema.Optional(Field::Uint("vision_bits"));
  for (auto key : {"vision_storage", "mtp_bits_mode"})
    string(key);
  if (schema.find("mtp_bits_legacy_default_only"))
    schema.Boolean("mtp_bits_legacy_default_only");
  if (const auto* v = schema.find("calibration")) {
    Object calibration(*v);
    for (auto key : {"rows", "cols", "max_columns", "total_tokens"})
      if (const auto* count = calibration.find(key))
        count->require_uint64();
    for (auto key : {"format", "sha256", "tokenizer_sha256", "template_sha256"})
      if (const auto* label = calibration.find(key))
        label->require_string();
    if (calibration.find("variable_length"))
      calibration.Boolean("variable_length");
    for (auto key : {"source_tokens", "length_counts"})
      if (const auto* counts = calibration.find(key))
        for (const auto& [name, count] : counts->require_object())
          count.require_uint64();
    calibration.CheckKeys();
  }
  if (const auto* v = schema.find("mtp_calibration")) {
    Object mtp(*v);
    for (auto key :
         {"rows", "source_tokens", "valid_pairs", "fc_hidden_H_count"})
      if (const auto* count = mtp.find(key))
        count->require_uint64();
    for (auto key : {"semantics", "calibration_sha256",
                     "completion_receipt_sha256", "quality_status"})
      if (const auto* label = mtp.find(key))
        label->require_string();
    mtp.CheckKeys();
  }
  if (const auto* recipe = schema.find("mtp_bits_by_projection"))
    for (const auto& [name, rate] : recipe->require_object())
      CheckedNumber(rate, Field::Real("mtp_bits_by_projection", 0));
  schema.CheckKeys();
  return out;
}

const std::uint16_t* U16(const Tensor& tensor) {
  return reinterpret_cast<const std::uint16_t*>(tensor.data);
}

}  // namespace

std::optional<core::GgmlType> Tensor::FloatType() const noexcept {
  switch (dtype) {
    case DType::kF16:
      return core::GgmlType::kF16;
    case DType::kBF16:
      return core::GgmlType::kBF16;
    case DType::kF32:
      return core::GgmlType::kF32;
    default:
      return std::nullopt;
  }
}

std::int64_t Tensor::Elements() const noexcept {
  std::int64_t count = 1;
  for (const auto dim : shape) {
    if (dim == 0 || count > std::numeric_limits<std::int64_t>::max() / dim)
      return 0;
    count *= dim;
  }
  return count;
}

float Tensor::Value(std::size_t i) const {
  if (dtype == DType::kF32) {
    float value;
    std::memcpy(&value, data + i * 4, 4);
    return value;
  }
  if (dtype != DType::kBF16 && dtype != DType::kF16)
    throw std::logic_error("EXL3 tensor element of a non-float dtype");
  std::uint16_t bits;
  std::memcpy(&bits, data + i * 2, 2);
  if (dtype == DType::kBF16)
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
  return static_cast<float>(HalfToDouble(bits));
}

Checkpoint::Checkpoint() = default;
Checkpoint::Checkpoint(Checkpoint&&) noexcept = default;
Checkpoint& Checkpoint::operator=(Checkpoint&&) noexcept = default;
Checkpoint::~Checkpoint() = default;

bool Checkpoint::IsExl3(const std::filesystem::path& directory) {
  const auto path = directory / "config.json";
  try {
    if (!std::filesystem::is_regular_file(path))
      return false;
    ParseConfig(ReadJson(path), path);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

Checkpoint Checkpoint::Open(
    const std::filesystem::path& directory,
    std::span<const std::filesystem::path> supplementary) {
  Checkpoint checkpoint;
  checkpoint.config_ = ParseConfig(ReadJson(directory / "config.json"),
                                   directory / "config.json");

  std::set<std::filesystem::path> shard_names;
  std::map<std::string, std::string> indexed;
  const auto index_path = directory / "model.safetensors.index.json";
  std::error_code ec;
  if (std::filesystem::is_regular_file(index_path, ec)) {
    const auto index = ReadJson(index_path);
    const json::Value* map = index.find("weight_map");
    if (map == nullptr || !map->is_object()) {
      Fail(index_path.string() + " has no weight_map");
    }
    for (const auto& [name, file] : map->members()) {
      if (!file.is_string() || file.str().find('/') != std::string::npos ||
          file.str().find("..") != std::string::npos) {
        Fail("invalid shard name for " + name);
      }
      shard_names.insert(directory / file.str());
      indexed.emplace(name, file.str());
    }
  } else {
    shard_names.insert(directory / "model.safetensors");
  }

  for (const auto& path : supplementary) {
    if (!shard_names.insert(path).second)
      Fail("duplicate supplementary shard " + path.string());
  }
  for (const auto& path : shard_names) {
    auto shard = std::make_unique<Shard>();
    shard->path = path;
    const auto reader =
        core::MappedSafetensors::ReadFile(path, shard->file, 64U << 20);
    const auto* base = shard->file.data();
    for (const auto& [name, entry] : reader.header.members()) {
      if (name == "__metadata__")
        continue;
      const auto layout = core::SafetensorsReader::Decode(
          entry, [&](const auto& number) { return Integer(number, name); });
      if (!layout)
        Fail(path.string() + ": invalid entry " + name);
      if (!layout->InBounds(reader.payload_size))
        Fail(path.string() + ": tensor " + name + " lies outside the payload");
      Tensor tensor;
      tensor.dtype_name = layout->dtype;
      tensor.dtype = ParseDType(tensor.dtype_name);
      tensor.shape.assign(layout->shape.begin(), layout->shape.end());
      tensor.data = base + reader.payload_offset + layout->begin;
      tensor.bytes = layout->end - layout->begin;
      tensor.shard = static_cast<std::uint32_t>(checkpoint.shards_.size());
      tensor.file_offset = reader.payload_offset + layout->begin;
      const auto expected = indexed.find(name);
      if (expected != indexed.end() && expected->second != path.filename())
        Fail("tensor " + name + " is in the wrong indexed shard");
      if (tensor.Elements() == 0)
        Fail(path.string() + ": invalid/overflowed shape " + name);
      const std::size_t element = ElementBytes(tensor.dtype);
      if (element != 0 && static_cast<std::uint64_t>(tensor.Elements()) >
                              std::numeric_limits<std::size_t>::max() / element)
        Fail(path.string() + ": overflowed tensor bytes " + name);
      if (element != 0 &&
          tensor.bytes !=
              static_cast<std::size_t>(tensor.Elements()) * element) {
        Fail(path.string() + ": tensor " + name + " size does not match shape");
      }
      if (!checkpoint.tensors_.emplace(name, std::move(tensor)).second) {
        Fail("duplicate tensor " + name);
      }
    }
    checkpoint.shards_.push_back(std::move(shard));
  }
  for (const auto& [name, file] : indexed) {
    if (checkpoint.Find(name) == nullptr)
      Fail("indexed tensor " + name + " is missing from " + file);
  }
  return checkpoint;
}

std::vector<core::GgufMappedRegion> Checkpoint::GetMappedRegions() const {
  std::vector<core::GgufMappedRegion> regions;
  regions.reserve(shards_.size());
  for (const auto& shard : shards_)
    regions.push_back({shard->file.data(), shard->file.size(),
                       shard->file.PlatformHandle(), shard->path});
  return regions;
}

const Tensor* Checkpoint::Find(std::string_view name) const noexcept {
  const auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

bool Checkpoint::IsQuantized(std::string_view module) const noexcept {
  return Find(std::string(module) + ".trellis") != nullptr;
}

Linear Checkpoint::GetLinear(std::string_view module) const {
  const std::string m(module);
  const Tensor* trellis = Find(m + ".trellis");
  if (trellis == nullptr) {
    Fail(m + ": no trellis tensor");
  }
  if (trellis->dtype != DType::kI16 || trellis->shape.size() != 3) {
    Fail(m + ".trellis: expected I16 [k/16, n/16, 16K], found " +
         trellis->dtype_name);
  }
  const auto rate =
      BitRateFromTileWords(static_cast<std::size_t>(trellis->shape[2]));
  if (!rate) {
    Fail(m + ".trellis: unsupported tile width " +
         std::to_string(trellis->shape[2]));
  }
  Linear linear;
  linear.name = m;
  linear.rate = *rate;
  linear.in_features = static_cast<std::size_t>(trellis->shape[0]) * 16;
  linear.out_features = static_cast<std::size_t>(trellis->shape[1]) * 16;
  linear.trellis = U16(*trellis);

  const bool mcg = Find(m + ".mcg") != nullptr;
  const bool mul1 = Find(m + ".mul1") != nullptr;
  if (mcg && mul1) {
    Fail(m + ": both mcg and mul1 markers are present");
  }
  for (const auto* marker : {Find(m + ".mcg"), Find(m + ".mul1")}) {
    if (marker != nullptr && (marker->dtype != DType::kI32 ||
                              !marker->shape.empty() || marker->bytes != 4))
      Fail(m + ": codebook marker must be an I32 scalar");
  }
  linear.codebook =
      mul1 ? Codebook::kMul1 : (mcg ? Codebook::kMcg : Codebook::k3Inst);
  if (!Supports(linear.codebook, linear.rate)) {
    Fail(m + ": half-integer bit rates require the mul1 codebook");
  }
  if (linear.in_features % kHadamardSize != 0 ||
      linear.out_features % kHadamardSize != 0) {
    Fail(m + ": in and out features must be multiples of 128");
  }

  auto vector = [&](const char* suffix,
                    std::size_t length) -> const std::uint16_t* {
    const Tensor* t = Find(m + suffix);
    if (t == nullptr) {
      return nullptr;
    }
    if (t->dtype != DType::kF16 || t->shape.size() != 1 ||
        static_cast<std::size_t>(t->shape[0]) != length) {
      Fail(m + suffix + ": expected F16 [" + std::to_string(length) + "]");
    }
    return U16(*t);
  };
  linear.suh = vector(".suh", linear.in_features);
  linear.svh = vector(".svh", linear.out_features);
  linear.bias = vector(".bias", linear.out_features);
  if (linear.suh == nullptr || linear.svh == nullptr) {
    if (Find(m + ".su") != nullptr || Find(m + ".sv") != nullptr) {
      Fail(m +
           ": packed su/sv sign bitfields are not supported (suh/svh only)");
    }
    Fail(m + ": suh or svh is missing");
  }
  return linear;
}

Linear Checkpoint::GetLinear(std::string_view module, std::size_t in,
                             std::size_t out, bool with_bias) const {
  auto linear = GetLinear(module);
  if (linear.in_features != in || linear.out_features != out ||
      (linear.bias != nullptr) != with_bias)
    Fail("invalid projection geometry or bias for " + std::string(module));
  return linear;
}

}  // namespace gufo::quant::exl3
