#include "src/cache/persistence_identity.hpp"

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/crypto/sha256.hpp"
#include "src/core/device_code_identity.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/platform/mapped_file.hpp"

namespace {

using gufo::core::FindElfSection;
using gufo::server::TextCompatibilityIdentity;

void CheckContinuationIdentity() {
  using namespace gufo::server;
  const std::string artifact(64, 'a'), reference(64, 'b');
  ContinuationIdentityFields fields{
      .model_kind = "flash-next",
      .artifact_scheme = gufo::core::kNativeIdentityScheme,
      .artifact_fingerprint = artifact,
      .template_id = "template",
      .template_sha256 = reference,
      .state_abi_version = 5,
      .payload_layout = "qfn-rocm-session-snapshot",
      .payload_version = 23,
      .position_policy = "absolute-v1",

      .recurrent_state = "fp32",
      .layout = {{"hc_mode", "fp16"}}};
  const DraftIdentity draft{"qfn-mtp-v1", artifact, 7};
  const auto key = [&](auto fields) {
    return TextCompatibilityIdentity(fields, draft);
  };
  const auto first = key(fields);
  const std::string text(first.begin(), first.end());
  const auto require = [](bool value) {
    if (!value)
      throw std::logic_error("incorrect continuation identity");
  };
  require(first == key(fields) &&
          first != TextCompatibilityIdentity(fields, std::nullopt));
  require(text.find("state_abi_version=5\n") != std::string::npos &&
          text.find("device_code=") == std::string::npos &&
          text.find("context_tokens=") == std::string::npos &&
          text.find("concurrency=") == std::string::npos);
  const auto plain = AdaptedInputIdentity(first, {});
  require(plain == first);
  const auto lora = AdaptedInputIdentity(first, {.lora = artifact});
  const auto steer = AdaptedInputIdentity(first, {.steering = artifact});
  const auto project = AdaptedInputIdentity(first, {.abliteration = artifact});
  require(lora != steer && lora != project && steer != project &&
          lora != first);
  require(AdaptedInputIdentity(
              first, {.lora = artifact, .steering = reference}) != lora);
  auto local = fields;
  local.artifact_fingerprint = {};
  local.process_instance = &fields;
  const auto instance = key(local);
  local.process_instance = &local;
  require(instance != key(local) && instance != first);
  auto changed = fields;
  changed.layout = {{"field", "one\nlayout.x=two"}};
  const auto encoded = key(changed);
  changed.layout = {{"field", "one"}, {"x", "two"}};
  require(encoded != key(changed) && first != key(changed));
  changed = fields;
  changed.layout.front().value = "other";
  require(first != key(changed));
  changed.layout.front().value.clear();
  try {
    (void)key(changed);
    throw std::logic_error("empty compute mode was accepted");
  } catch (const std::invalid_argument&) {
  }
  changed = fields;
  changed.state_abi_version++;
  require(first != key(changed));
  for (auto field : {&ContinuationIdentityFields::model_kind,
                     &ContinuationIdentityFields::template_id,
                     &ContinuationIdentityFields::position_policy,
                     &ContinuationIdentityFields::recurrent_state}) {
    changed = fields;
    changed.*field = "other";
    require(first != key(changed));
    changed.*field = {};
    try {
      (void)key(changed);
    } catch (const std::invalid_argument&) {
      continue;
    }
    throw std::logic_error("missing identity field was accepted");
  }
}

template<typename T>
void Put(std::vector<std::uint8_t>& image, std::size_t offset, T value) {
  std::memcpy(image.data() + offset, &value, sizeof(value));
}

// A minimal ELF64 image: null, .shstrtab and .hip_fatbin section headers.
std::vector<std::uint8_t> ElfImage(std::string_view payload) {
  const std::string names = std::string("\0.shstrtab\0.hip_fatbin\0", 23);
  const std::size_t names_offset = 64;
  const std::size_t payload_offset = names_offset + names.size();
  const std::size_t headers = payload_offset + payload.size();
  std::vector<std::uint8_t> image(headers + 3 * 64);
  const std::uint8_t ident[] = {0x7f, 'E', 'L', 'F', 2, 1, 1};
  std::memcpy(image.data(), ident, sizeof(ident));
  Put<std::uint64_t>(image, 0x28, headers);
  Put<std::uint16_t>(image, 0x3a, 64);
  Put<std::uint16_t>(image, 0x3c, 3);
  Put<std::uint16_t>(image, 0x3e, 1);
  std::memcpy(image.data() + names_offset, names.data(), names.size());
  std::memcpy(image.data() + payload_offset, payload.data(), payload.size());
  const auto section = [&](std::size_t index, std::uint32_t name,
                           std::uint64_t offset, std::uint64_t size) {
    const auto base = headers + index * 64;
    Put<std::uint32_t>(image, base, name);
    Put<std::uint32_t>(image, base + 4, 1);
    Put<std::uint64_t>(image, base + 0x18, offset);
    Put<std::uint64_t>(image, base + 0x20, size);
  };
  section(1, 1, names_offset, names.size());
  section(2, 11, payload_offset, payload.size());
  return image;
}

void FindsElfSections() {
  const auto image = ElfImage("device code");
  const auto found = FindElfSection(image, gufo::core::kHipFatbinSection);
  assert(found && std::string_view(reinterpret_cast<const char*>(found->data()),
                                   found->size()) == "device code");
  assert(!FindElfSection(image, ".hip_fat"));
  assert(!FindElfSection(image, ".hip_fatbinx"));
  // Truncated section headers and images that are not ELF64 find nothing.
  const std::vector<std::uint8_t> truncated(image.begin(), image.end() - 64);
  assert(!FindElfSection(truncated, gufo::core::kHipFatbinSection));
  auto pe = image;
  pe[0] = 'M';
  pe[1] = 'Z';
  assert(!FindElfSection(pe, gufo::core::kHipFatbinSection));
  assert(!FindElfSection({}, gufo::core::kHipFatbinSection));
  // A section past the image end, or a name table index out of range.
  auto beyond = image;
  const std::uint64_t headers = beyond.size() - 3 * 64;
  Put<std::uint64_t>(beyond, headers + 2 * 64 + 0x20, beyond.size());
  assert(!FindElfSection(beyond, gufo::core::kHipFatbinSection));
  auto index = image;
  Put<std::uint16_t>(index, 0x3e, 3);
  assert(!FindElfSection(index, gufo::core::kHipFatbinSection));
  // SHT_NOBITS occupies no file bytes.
  auto nobits = image;
  Put<std::uint32_t>(nobits, headers + 2 * 64 + 4, 8);
  const auto empty = FindElfSection(nobits, gufo::core::kHipFatbinSection);
  assert(empty && empty->empty());
}

void ExecutableHashIsStable() {
  const auto& hash = gufo::core::ExecutableDeviceCodeSha256();
  assert(hash.empty() || gufo::server::IsSha256Hex(hash));
  assert(&hash == &gufo::core::ExecutableDeviceCodeSha256());
}

}  // namespace

int main(int argc, char** argv) {
  // Optional: print the device code hash of another executable.
  if (argc == 2) {
    const auto file = gufo::platform::ReadOnlyMappedFile::Open(argv[1]);
    const auto section = FindElfSection({file.data(), file.size()},
                                        gufo::core::kHipFatbinSection);
    std::cout << (section ? gufo::crypto::Sha256Hex(*section) : "none") << '\n';
    return section ? 0 : 1;
  }
  CheckContinuationIdentity();
  FindsElfSections();
  ExecutableHashIsStable();
  std::cout << "persistence identity tests passed\n";
  return 0;
}
