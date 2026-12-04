#include "src/models/qwen4exp/runtime/device_model.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <initializer_list>
#include <map>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/core/hip/managed_alloc.hpp"
#include "src/core/hip/weight_upload.hpp"
#include "src/core/platform/fs.hpp"
#include "src/models/qwen4exp/exl3_weights.hpp"
#include "src/models/qwen4exp/host_reencode.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "src/models/qwen4exp/kernels/rocm/mmq/qfn_mmq.h"
#include "src/models/qwen4exp/profiles.hpp"
#include "src/models/qwen4exp/route_policy.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

/// The quantized GEMM tier reads whole 256-element k-iterations, so a row
/// whose length is only a multiple of 32 over-reads into the next row and,
/// on the last row, past the tensor. Every upload carries this tail so the
/// over-read stays inside the allocation (the extra bytes meet zeroed
/// activation padding and contribute nothing).
constexpr std::size_t kTailMargin = 4096;

/// Host re-encoding (CopyAsQ8_0): at most this many Q8_0 bytes are built at a
/// time, by at most this many threads.
constexpr std::size_t kReencodeChunkBytes = 64U << 20;
constexpr std::size_t kReencodeWorkers = 16;

struct Conversion {
  void* source;
  void* destination;
  std::size_t count;
  /// Q8_0 conversions only: the F16 source has no other reader and is
  /// released once converted.
  bool release_source{false};
};

/// The trunk and the optional MTP block as one traversal's output.
struct Uploaded {
  DeviceTensor token_embd;
  DeviceTensor output;
  /// The Q6_K head as stored, when the native kernel reads it.
  DeviceTensor output_q6k;
  DeviceMixer hc_head;
  std::vector<DeviceLayer> layers;
  DeviceLayer mtp;
};

/// Walks the model's tensors in upload order. With `weights` null the walk
/// only measures: it sums the bytes every allocation would request and does
/// no device work, so the weight placement can be decided from the tensors.
struct Uploader {
  hip::WeightUpload& stager;
  const hip::WeightAllocator* weights;
  std::vector<Conversion>& conversions;
  std::vector<void*>& allocations;
  std::size_t& bytes;
  std::size_t& max_half_cols;
  std::size_t& max_q8_cols;
  std::string* error;
  std::deque<std::vector<quant::exl3::DeviceLinear>>& descriptors;
  std::map<const Exl3HostLinear*, DeviceTensor> linear_cache;
  std::uint32_t checkpoint_base{0}, mtp_checkpoint_base{0};
  /// EXL3 pack: under HcMode::kQ8 its F16 HC up weights are replaced by
  /// Q8_0 copies.
  bool exl3_model{false};
  /// Keep the router's F32 weights (Flash-Next narrows them to F16): a
  /// 256-expert router is sensitive to F16 rounding, which flips near-tied
  /// top-k choices against the F32 reference.
  bool f32_router{false};
  /// Dense BF16 projections (Qwen4) upload as F16: the wide route then
  /// rounds activations to F16 (11 mantissa bits) instead of BF16 (8).
  bool bf16_as_f16{false};
  /// Device tensors converted in place from BF16 to F16 after the upload.
  std::vector<std::pair<void*, std::size_t>> bf16_conversions;
  /// The mapped shards in upload order (Upload's `shards`): the host
  /// re-encoding reads its source through their file handles.
  std::span<const core::GgufMappedRegion> regions;
  /// An MTP draft head is loaded: a native Q6_K output head then also gets
  /// the Q8_0 copy its draft tables read (route::NeedsQ8DraftHeadCopy).
  bool draft_head{false};
  /// Source rows and Q8_0 output of the current host re-encoding chunk,
  /// reused across tensors so the resident host memory stays bounded.
  std::vector<std::uint8_t> reencode_source;
  std::vector<std::uint8_t> reencode_buffer;
  /// Places every mixer's down/up weights, the draft block's included.
  HcMode hc_mode{kDefaultHcMode};
  bool ok{true};
  std::uint32_t shard_base{0};
  std::uint64_t requested{0};
  /// F16 mixer down weights to quantize into their Q8_0 copies once the
  /// upload has drained (count = elements).
  std::vector<Conversion> q8_conversions;

  [[nodiscard]] bool Measuring() const noexcept { return weights == nullptr; }

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  [[nodiscard]] hipError_t Allocate(void** pointer, std::size_t size) {
    requested += size;
    if (Measuring()) {
      return hipSuccess;
    }
    return weights->Allocate(pointer, size);
  }

  DeviceTensor CopyExl3(const TensorRef& t) {
    const auto found = linear_cache.find(t.exl3.data());
    if (found != linear_cache.end()) {
      auto result = found->second;
      result.rows = static_cast<std::uint32_t>(t.rows);
      result.output_begin = t.output_begin;
      return result;
    }
    const auto align = [](std::size_t bytes) {
      return (bytes + 255) / 256 * 256;
    };
    std::size_t size = 0;
    for (const auto& h : t.exl3)
      size += align(h.view.TrellisBytes()) + align(h.view.k * 2) +
              align(h.view.n * 2);
    const auto descriptor_offset = size;
    size += align(t.exl3.size() * sizeof(quant::exl3::DeviceLinear));
    void* slab = nullptr;
    if (Allocate(&slab, size) != hipSuccess) {
      Fail("EXL3 weight slab allocation failed");
      return {};
    }
    DeviceTensor d;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    d.output_begin = t.output_begin;
    if (Measuring()) {
      linear_cache.emplace(t.exl3.data(), d);
      return d;
    }
    allocations.push_back(slab);
    bytes += size;
    descriptors.emplace_back();
    auto& linears = descriptors.back();
    linears.reserve(t.exl3.size());
    std::size_t offset = 0;
    for (const auto& h : t.exl3) {
      auto l = h.view;
      auto* base = static_cast<std::uint8_t*>(slab);
      const auto copy = [&](std::uint64_t source, std::size_t count,
                            std::size_t dest) {
        if (ok && !stager.Copy(checkpoint_base + h.shard, source, count,
                               base + dest, error))
          Fail("EXL3 slab upload failed");
      };
      l.trellis = reinterpret_cast<const std::uint16_t*>(base + offset);
      if (h.input_blocks.empty() && h.output_blocks.empty()) {
        copy(h.trellis_offset, l.TrellisBytes(), offset);
      } else {
        const auto tile_bytes =
            static_cast<std::size_t>(l.rate.TileWords()) * 2;
        const auto tiles_n = l.n / 16;
        for (std::uint32_t tk = 0; tk < l.k / 16; ++tk) {
          const auto dk =
              h.input_blocks.empty() ? tk : h.input_blocks[tk / 8] * 8 + tk % 8;
          if (h.output_blocks.empty()) {
            copy(h.trellis_offset + std::size_t{tk} * tiles_n * tile_bytes,
                 tiles_n * tile_bytes,
                 offset + std::size_t{dk} * tiles_n * tile_bytes);
          } else {
            for (std::uint32_t bn = 0; bn < l.n / 128; ++bn)
              copy(h.trellis_offset +
                       (std::size_t{tk} * tiles_n + bn * 8) * tile_bytes,
                   8 * tile_bytes,
                   offset +
                       (std::size_t{dk} * tiles_n + h.output_blocks[bn] * 8) *
                           tile_bytes);
          }
        }
      }
      offset += align(l.TrellisBytes());
      const auto scales = [&](std::uint64_t source, std::uint32_t width,
                              const std::vector<std::uint32_t>& blocks) {
        if (blocks.empty())
          copy(source, width * 2, offset);
        else
          for (std::uint32_t b = 0; b < width / 128; ++b)
            copy(source + b * 256, 256, offset + blocks[b] * 256);
        const auto* pointer =
            reinterpret_cast<const std::uint16_t*>(base + offset);
        offset += align(width * 2);
        return pointer;
      };
      l.suh = scales(h.suh_offset, l.k, h.input_blocks);
      l.svh = scales(h.svh_offset, l.n, h.output_blocks);
      linears.push_back(l);
    }
    d.data = const_cast<std::uint16_t*>(linears[0].trellis);
    d.exl3 = linears.data();
    d.device_exl3 = reinterpret_cast<const quant::exl3::DeviceLinear*>(
        static_cast<std::uint8_t*>(slab) + descriptor_offset);
    if (hipMemcpyAsync(const_cast<quant::exl3::DeviceLinear*>(d.device_exl3),
                       linears.data(), linears.size() * sizeof(linears[0]),
                       hipMemcpyHostToDevice, nullptr) != hipSuccess)
      Fail("EXL3 descriptor upload failed");
    linear_cache.emplace(t.exl3.data(), d);
    return d;
  }

  DeviceTensor Copy(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok) {
      return d;
    }
    if (!t.exl3.empty())
      return CopyExl3(t);
    const std::size_t size = t.SizeBytes();
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name) + " (" +
           std::to_string(size) + " bytes)");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    const bool copied =
        t.memory_owned
            ? hipMemcpyAsync(ptr, t.data, size, hipMemcpyHostToDevice,
                             nullptr) == hipSuccess
            : stager.Copy(
                  (t.safetensors ? checkpoint_base : shard_base) + t.shard,
                  t.file_offset, size, ptr, error);
    if (!copied) {
      Fail("upload failed for " + std::string(t.name) +
           (error != nullptr ? ": " + *error : std::string()));
      return d;
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    d.data = ptr;
    d.type = t.type;
    // Matrices only: a BF16 vector (norm, bias) is read through `.f32()` and
    // would be corrupted by an in-place conversion to half bits.
    if (bf16_as_f16 && t.type == core::GgmlType::kBF16 && t.experts == 1 &&
        t.rows > 1) {
      d.type = core::GgmlType::kF16;
      bf16_conversions.emplace_back(ptr, t.cols * t.rows);
    }
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    if (t.type == core::GgmlType::kBF16 || t.type == core::GgmlType::kF16) {
      max_half_cols = std::max<std::size_t>(max_half_cols, t.cols);
    }
    if (t.type == core::GgmlType::kQ8_0 && t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    return d;
  }

  /// `t` re-encoded to Q8_0 on the host (host_reencode.hpp) and uploaded.
  /// Rows are converted in chunks of at most kReencodeChunkBytes output by up
  /// to kReencodeWorkers threads, each chunk copied to the device before the
  /// next is built. The source rows are read from the shard's file handle and
  /// their page cache is dropped after each chunk (as the stager does); a
  /// memory image without a handle is read through its mapping.
  DeviceTensor CopyAsQ8_0(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok)
      return d;
    if (!CanEncodeQ8_0(t.type) || t.memory_owned || t.safetensors ||
        !t.exl3.empty()) {
      Fail("no host Q8_0 re-encoding for " + std::string(t.name));
      return d;
    }
    const std::size_t rows = t.rows * t.experts;
    const std::size_t size = Q8_0Bytes(rows, t.cols);
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name) + " (" +
           std::to_string(size) + " bytes as Q8_0)");
      return d;
    }
    if (Measuring())
      return d;
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    const std::size_t row_bytes = Q8_0Bytes(1, t.cols);
    const std::size_t src_row_bytes = t.RowBytes();
    const std::size_t chunk_rows =
        std::max<std::size_t>(1, kReencodeChunkBytes / row_bytes);
    const std::size_t shard = shard_base + t.shard;
    const platform::PlatformFile file = shard < regions.size()
                                            ? regions[shard].file_descriptor
                                            : platform::kInvalidFile;
    const bool from_file = file != platform::kInvalidFile;
    reencode_buffer.resize(std::min(rows, chunk_rows) * row_bytes);
    if (from_file)
      reencode_source.resize(std::min(rows, chunk_rows) * src_row_bytes);
    const std::size_t workers = std::clamp<std::size_t>(
        std::thread::hardware_concurrency(), 1, kReencodeWorkers);
    for (std::size_t first = 0; first < rows; first += chunk_rows) {
      const std::size_t count = std::min(chunk_rows, rows - first);
      const std::uint64_t offset = t.file_offset + first * src_row_bytes;
      const std::size_t length = count * src_row_bytes;
      const std::uint8_t* src =
          static_cast<const std::uint8_t*>(t.data) + first * src_row_bytes;
      if (from_file) {
        std::size_t done = 0;
        while (done < length) {
          std::error_code ec;
          const std::size_t got = platform::ReadAt(
              file, offset + done, reencode_source.data() + done, length - done,
              ec);
          if (got == 0 && ec == std::errc::interrupted)
            continue;  // EINTR: retry, as the stager's ReadFully does
          if (got == 0) {
            Fail("read failed for " + std::string(t.name) +
                 (ec ? ": " + ec.message() : std::string(": end of file")));
            return d;
          }
          done += got;
        }
        src = reencode_source.data();
      }
      EncodeRowsQ8_0Parallel(t.type, src, src_row_bytes, count, t.cols,
                             reencode_buffer.data(), workers);
      if (from_file)
        (void)platform::Advise(file, platform::AdviseHint::kDontNeed, offset,
                               length);
      if (hipMemcpy(static_cast<std::uint8_t*>(ptr) + first * row_bytes,
                    reencode_buffer.data(), count * row_bytes,
                    hipMemcpyHostToDevice) != hipSuccess) {
        Fail("upload failed for " + std::string(t.name));
        return d;
      }
    }
    if (hipMemset(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin) !=
        hipSuccess) {
      Fail("tail clear failed for " + std::string(t.name));
      return d;
    }
    d.data = ptr;
    d.type = core::GgmlType::kQ8_0;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    if (t.experts == 1)
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    return d;
  }

  /// Whether DecodeF32 reads `t`: a GGUF tensor of a decodable format.
  [[nodiscard]] static bool HostDecodable(const TensorRef& t) {
    return CanDecodeF32(t.type) && !t.memory_owned && !t.safetensors &&
           t.exl3.empty() && t.experts == 1;
  }

  /// The values of `t` (HostDecodable) decoded to F32 on the host
  /// (host_reencode.hpp DecodeRowsF32), for small tensors only (HC inject
  /// rows, DeltaNet alpha/beta rows): read in one piece from the shard's
  /// file handle, or the mapping without one. Empty after a Fail.
  std::vector<float> DecodeF32(const TensorRef& t) {
    const std::size_t src_row_bytes = t.RowBytes();
    const std::size_t length = src_row_bytes * t.rows;
    const std::size_t shard = shard_base + t.shard;
    const platform::PlatformFile file = shard < regions.size()
                                            ? regions[shard].file_descriptor
                                            : platform::kInvalidFile;
    const std::uint8_t* src = static_cast<const std::uint8_t*>(t.data);
    std::vector<std::uint8_t> source;
    if (file != platform::kInvalidFile) {
      source.resize(length);
      std::size_t done = 0;
      while (done < length) {
        std::error_code ec;
        const std::size_t got =
            platform::ReadAt(file, t.file_offset + done, source.data() + done,
                             length - done, ec);
        if (got == 0 && ec == std::errc::interrupted)
          continue;  // EINTR: retry, as the stager's ReadFully does
        if (got == 0) {
          Fail("read failed for " + std::string(t.name) +
               (ec ? ": " + ec.message() : std::string(": end of file")));
          return {};
        }
        done += got;
      }
      src = source.data();
    }
    std::vector<float> values(std::size_t{t.rows} * t.cols);
    DecodeRowsF32(t.type, src, src_row_bytes, t.rows, t.cols, values.data());
    return values;
  }

  /// `t` decoded to F32 on the host (DecodeF32) and uploaded.
  DeviceTensor CopyAsF32(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok)
      return d;
    if (!HostDecodable(t)) {
      Fail("no host F32 decoding for " + std::string(t.name));
      return d;
    }
    const std::size_t size = std::size_t{t.rows} * t.cols * sizeof(float);
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name) + " (" +
           std::to_string(size) + " bytes as F32)");
      return d;
    }
    if (Measuring())
      return d;
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    const std::vector<float> values = DecodeF32(t);
    if (!ok)
      return d;
    if (hipMemcpy(ptr, values.data(), size, hipMemcpyHostToDevice) !=
            hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin) !=
            hipSuccess) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
    d.data = ptr;
    d.type = core::GgmlType::kF32;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    return d;
  }

  /// `t` placed as route::UploadEncodingFor decides for its role. A format
  /// no kernel of the role reads is refused. kNativeQ6K uploads the bytes as
  /// stored; Model() adds the head's Q8_0 draft copy.
  DeviceTensor Projection(const TensorRef& t, route::UploadRole role) {
    if (t.empty() || !ok || !t.exl3.empty())
      return Copy(t);
    switch (route::UploadEncodingFor(role, t.type)) {
      case route::UploadEncoding::kAsStored:
        return Copy(t);
      case route::UploadEncoding::kNativeQ6K:
        // HeadQ6K quantizes up to eight activation rows into s_.x_q8, which
        // is sized from max_q8_cols; a Q6_K head must count like a Q8_0 one.
        max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
        return Copy(t);
      case route::UploadEncoding::kQ8_0:
        return CopyAsQ8_0(t);
      case route::UploadEncoding::kF32:
        return CopyAsF32(t);
      case route::UploadEncoding::kUnsupported:
        break;
    }
    Fail("unsupported HIP tensor format " +
         std::string(core::ToString(t.type)) + " for " + std::string(t.name));
    return {};
  }

  /// A dense or HC mixer matrix (route::UploadRole::kDenseMatrix).
  DeviceTensor Dense(const TensorRef& t) {
    return Projection(t, route::UploadRole::kDenseMatrix);
  }

  // GGUF packs [fc_embedding | fc_hidden] across each row. Split on a
  // quantization-block boundary of the uploaded format (a re-encoded Q5_K
  // matrix is split as Q8_0) without changing any uploaded weight.
  void SplitMtpProjection(const TensorRef& t, DeviceTensor& embedding,
                          DeviceTensor& hidden) {
    if (t.empty() || !ok)
      return;
    const bool reencoded =
        t.exl3.empty() &&
        route::UploadEncodingFor(route::UploadRole::kDenseMatrix, t.type) ==
            route::UploadEncoding::kQ8_0;
    const auto combined = Dense(t);
    if (!ok || (!Measuring() && !stager.Finish(error))) {
      Fail("MTP projection upload failed");
      return;
    }
    const std::size_t full_row_bytes =
        reencoded ? Q8_0Bytes(1, t.cols) : t.SizeBytes() / t.rows;
    const std::size_t row_bytes = full_row_bytes / 2;
    const std::size_t part_bytes = row_bytes * t.rows;
    for (std::uint32_t part = 0; part < 2; ++part) {
      auto& dst = part == 0 ? embedding : hidden;
      dst = combined;
      dst.cols /= 2;
      if (Allocate(&dst.data, part_bytes + kTailMargin) != hipSuccess) {
        Fail("MTP split projection allocation failed");
        return;
      }
      if (Measuring()) {
        continue;
      }
      allocations.push_back(dst.data);
      bytes += part_bytes + kTailMargin;
      const auto* src =
          static_cast<const std::uint8_t*>(combined.data) + part * row_bytes;
      if (hipMemcpy2D(dst.data, row_bytes, src, 2 * row_bytes, row_bytes,
                      t.rows, hipMemcpyDeviceToDevice) != hipSuccess ||
          hipMemset(static_cast<std::uint8_t*>(dst.data) + part_bytes, 0,
                    kTailMargin) != hipSuccess) {
        Fail("MTP split projection copy failed");
        return;
      }
    }
    if (Measuring()) {
      return;
    }
    // A BF16 matrix converted to F16 after upload (bf16_as_f16) was queued
    // for conversion in the combined buffer freed below: the halves hold its
    // BF16 bytes, so convert them instead (an elementwise conversion).
    const auto queued = std::ranges::find_if(
        bf16_conversions,
        [&](const auto& entry) { return entry.first == combined.data; });
    if (queued != bf16_conversions.end()) {
      bf16_conversions.erase(queued);
      for (const DeviceTensor* half : {&embedding, &hidden})
        bf16_conversions.emplace_back(half->data,
                                      std::size_t{half->cols} * half->rows);
    }
    std::erase(allocations, combined.data);
    (void)hipFree(combined.data);
    bytes -= full_row_bytes * t.rows + kTailMargin;
  }

  /// How Stack stores its rows on the device.
  enum class StackStorage : std::uint8_t {
    /// F32 narrowed to F16 (the wide-batch GEMM tier runs F16 at speed);
    /// Q8_0 and F16 as stored (a Q8_0 stack merges projections of one input
    /// into a single decode GEMV).
    kNative,
    /// F32 kept (the router under PrecisionPolicy::router_f32: near-tied
    /// top-k choices flip at F16); otherwise kNative.
    kKeepF32,
    /// F16 whatever the stored format: a Q8_0 stack is decoded to F32 on the
    /// host first, then narrowed like an F32 one. The DeltaNet alpha/beta
    /// rows: the fused GGUF decode launch projects them only from F32, F16 or
    /// BF16 rows, and the wide prefill shares the F16 input of the stacked
    /// SSM in-projection only with an F16 alpha/beta (upstream gufo
    /// `device_model.cpp@816c2f8a` stacks them the same way, `expand_q8`).
    kHalf
  };

  /// Uploads matrices of one type stacked along rows; every input shares
  /// `cols`. F32 stacks are the router logits and GDN alpha/beta (the only
  /// unquantized projections); `storage` picks the device format.
  DeviceTensor Stack(std::initializer_list<const TensorRef*> parts,
                     StackStorage storage = StackStorage::kNative) {
    DeviceTensor d;
    if (!ok) {
      return d;
    }
    std::size_t rows = 0;
    std::size_t size = 0;
    const core::GgmlType type = (*parts.begin())->type;
    const bool decode_q8 =
        storage == StackStorage::kHalf && type == core::GgmlType::kQ8_0;
    for (const TensorRef* t : parts) {
      if (t->empty() || t->type != type || t->cols != (*parts.begin())->cols ||
          (type != core::GgmlType::kF32 && type != core::GgmlType::kQ8_0 &&
           type != core::GgmlType::kF16) ||
          (decode_q8 && !HostDecodable(*t))) {
        Fail("stacked upload needs F32, F16 or Q8_0 tensors of one shape");
        return d;
      }
      rows += t->rows;
      size += decode_q8 ? std::size_t{t->rows} * t->cols * sizeof(float)
                        : t->SizeBytes();
    }
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (!Measuring()) {
      allocations.push_back(ptr);
      bytes += size + kTailMargin;
      std::size_t offset = 0;
      for (const TensorRef* t : parts) {
        if (decode_q8) {
          const std::vector<float> values = DecodeF32(*t);
          if (!ok)
            return d;
          const std::size_t part = values.size() * sizeof(float);
          if (hipMemcpy(static_cast<std::uint8_t*>(ptr) + offset, values.data(),
                        part, hipMemcpyHostToDevice) != hipSuccess) {
            Fail("upload failed for " + std::string(t->name));
            return d;
          }
          offset += part;
          continue;
        }
        const bool copied =
            t->memory_owned
                ? hipMemcpyAsync(static_cast<std::uint8_t*>(ptr) + offset,
                                 t->data, t->SizeBytes(), hipMemcpyHostToDevice,
                                 nullptr) == hipSuccess
                : stager.Copy((t->safetensors ? checkpoint_base : shard_base) +
                                  t->shard,
                              t->file_offset, t->SizeBytes(),
                              static_cast<std::uint8_t*>(ptr) + offset, error);
        if (!copied) {
          Fail("upload failed for " + std::string(t->name));
          return d;
        }
        offset += t->SizeBytes();
      }
    }
    if ((type == core::GgmlType::kQ8_0 && !decode_q8) ||
        type == core::GgmlType::kF16 ||
        (type == core::GgmlType::kF32 && storage == StackStorage::kKeepF32)) {
      if (Measuring()) {
        return d;
      }
      (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0,
                           kTailMargin, nullptr);
      d.data = ptr;
      d.type = type;
      d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
      d.rows = static_cast<std::uint32_t>(rows);
      if (type == core::GgmlType::kQ8_0)
        max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
      else if (type == core::GgmlType::kF16)
        max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
      return d;
    }
    const std::size_t count = size / sizeof(float);
    void* half = nullptr;
    if (Allocate(&half, count * sizeof(std::uint16_t) + kTailMargin) !=
        hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(half);
    bytes += count * sizeof(std::uint16_t) + kTailMargin;
    // Keep the small F32 stacks until the disk pipeline drains. Converting
    // each router immediately would serialize every layer's uploads.
    conversions.push_back({ptr, half, count});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(half) + count * 2, 0,
                         kTailMargin, nullptr);
    d.data = half;
    d.type = core::GgmlType::kF16;
    d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
    d.rows = static_cast<std::uint32_t>(rows);
    max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
    return d;
  }

  /// A Q8_0 copy of the uploaded F16 matrix `half`, quantized once the
  /// upload has drained; empty on failure or while measuring.
  DeviceTensor Q8Copy(const DeviceTensor& half, const TensorRef& source,
                      bool release_source) {
    const std::size_t count =
        static_cast<std::size_t>(source.cols) * source.rows;
    const std::size_t size = count / 32 * 34;
    void* q8 = nullptr;
    if (Allocate(&q8, size + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for the Q8_0 copy of " +
           std::string(source.name));
      return {};
    }
    if (Measuring())
      return {};
    allocations.push_back(q8);
    bytes += size + kTailMargin;
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(q8) + size, 0, kTailMargin,
                         nullptr);
    q8_conversions.push_back({half.data, q8, count, release_source});
    DeviceTensor d;
    d.data = q8;
    d.type = core::GgmlType::kQ8_0;
    d.cols = half.cols;
    d.rows = half.rows;
    max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
    return d;
  }

  DeviceMixer Mixer(const HcMixer& m) {
    // An absent mixer (a trunk layer's nextn_head) has no weights under any
    // mode.
    if (m.norm.empty() && m.down.empty() && m.up.empty() && m.inject.empty() &&
        m.down_q8.empty() && m.up_q8.empty())
      return {};
    if (m.down_q8.empty() != m.up_q8.empty()) {
      Fail("incomplete calibrated HC pair");
      return {};
    }
    const auto f16 = [](const TensorRef& t) {
      return !t.empty() && t.exl3.empty() && t.type == core::GgmlType::kF16 &&
             t.cols % 32 == 0;
    };
    const HcMixerPlan plan = PlanHcMixer(hc_mode, !m.down_q8.empty(),
                                         f16(m.down), f16(m.up), exl3_model);
    if (!plan.valid) {
      Fail("HC mixer weights do not match --hc-mode " +
           std::string(HcModeName(hc_mode)));
      return {};
    }
    DeviceMixer d{Copy(m.norm),
                  Dense(m.down),
                  plan.calibrated ? Copy(m.up_q8) : Dense(m.up),
                  Projection(m.inject, route::UploadRole::kHcInject),
                  {}};
    if (plan.calibrated) {
      d.down_q8 = Copy(m.down_q8);
      return d;
    }
    // fp16, GGUF and stored non-F16 operands keep the uploaded weights:
    // every HC reader takes F16 down and up (executor_hc.cpp HcMix,
    // HcMixBatch).
    if (!ok || !plan.convert_down)
      return d;
    // q8: the EXL3 down projection runs W8A8 (prefill) or the Q8_0 GEMV
    // (decode/verify) on a Q8_0 copy; an unnormed prefill input still reads
    // the F16 rows.
    d.down_q8 = Q8Copy(d.down, m.down, false);
    // The up projection then reads Q8_0 weights in place of the F16 rows
    // (the Q8_0 GEMV of decode, the Q8_0 x F16 GEMM of prefill).
    if (ok && plan.convert_up) {
      const DeviceTensor up = Q8Copy(d.up, m.up, true);
      if (up.data != nullptr)
        d.up = up;
    }
    return d;
  }

  DeviceLayer Layer(const LayerWeights& l) {
    DeviceLayer d;
    d.linear = l.linear;
    d.hc_attn = Mixer(l.hc_attn);
    d.hc_ffn = Mixer(l.hc_ffn);
    // Projections of one input are stacked into one Q8_0 GEMV where the
    // quantization allows; otherwise they stay separate.
    const auto stackable = [](std::initializer_list<const TensorRef*> parts) {
      for (const TensorRef* t : parts) {
        if (t->empty() || t->type != core::GgmlType::kQ8_0 ||
            t->cols != (*parts.begin())->cols) {
          return false;
        }
      }
      return true;
    };
    if (l.linear && stackable({&l.ssm_qkv, &l.ssm_gate})) {
      d.ssm_in = Stack({&l.ssm_qkv, &l.ssm_gate});
    } else {
      d.ssm_qkv = Dense(l.ssm_qkv);
      d.ssm_gate = Dense(l.ssm_gate);
    }
    d.ssm_conv1d = Copy(l.ssm_conv1d);
    if (l.linear) {
      d.ssm_alpha_beta =
          Stack({&l.ssm_alpha, &l.ssm_beta}, StackStorage::kHalf);
    }
    d.ssm_dt = Copy(l.ssm_dt);
    d.ssm_a = Copy(l.ssm_a);
    d.ssm_norm = Copy(l.ssm_norm);
    d.ssm_out = Dense(l.ssm_out);
    if (!l.linear && stackable({&l.attn_q, &l.attn_k, &l.attn_v})) {
      d.attn_qkv = Stack({&l.attn_q, &l.attn_k, &l.attn_v});
    } else {
      d.attn_q = Dense(l.attn_q);
      d.attn_k = Dense(l.attn_k);
      d.attn_v = Dense(l.attn_v);
    }
    d.attn_out = Dense(l.attn_out);
    d.attn_q_norm = Copy(l.attn_q_norm);
    d.attn_k_norm = Copy(l.attn_k_norm);
    d.indexer_q = Dense(l.indexer_q);
    d.indexer_k = Dense(l.indexer_k);
    d.indexer_q_norm = Copy(l.indexer_q_norm);
    d.indexer_k_norm = Copy(l.indexer_k_norm);
    d.ple_key = Dense(l.ple_key);
    d.ple_value = Dense(l.ple_value);
    d.ple_norm_key = Copy(l.ple_norm_key);
    d.ple_norm_query = Copy(l.ple_norm_query);
    d.ple_norm_conv = Copy(l.ple_norm_conv);
    d.ple_conv1d = Copy(l.ple_conv1d);
    d.router =
        Stack({&l.router, &l.shexp_gate_inp},
              f32_router ? StackStorage::kKeepF32 : StackStorage::kNative);
    d.ffn_gate_exps =
        Projection(l.ffn_gate_exps, route::UploadRole::kRoutedExperts);
    d.ffn_up_exps =
        Projection(l.ffn_up_exps, route::UploadRole::kRoutedExperts);
    d.ffn_down_exps =
        Projection(l.ffn_down_exps, route::UploadRole::kRoutedExperts);
    d.shexp_gate = Dense(l.shexp_gate);
    d.shexp_up = Dense(l.shexp_up);
    d.shexp_down = Dense(l.shexp_down);
    d.nextn_enorm = Copy(l.nextn_enorm);
    d.nextn_hnorm = Copy(l.nextn_hnorm);
    if (!l.nextn_fc_embedding.empty()) {
      d.nextn_fc_embedding = Dense(l.nextn_fc_embedding);
      d.nextn_fc_hidden = Dense(l.nextn_fc_hidden);
    } else {
      SplitMtpProjection(l.nextn_eh_proj, d.nextn_fc_embedding,
                         d.nextn_fc_hidden);
    }
    d.nextn_head = Mixer(l.nextn_head);
    return d;
  }

  Uploaded Model(const ModelWeights& w, const MtpWeights* mtp,
                 std::uint32_t trunk_shards) {
    Uploaded u;
    u.token_embd = Projection(w.token_embd, route::UploadRole::kTokenEmbedding);
    const route::UploadEncoding head =
        w.output.exl3.empty()
            ? route::UploadEncodingFor(route::UploadRole::kOutputHead,
                                       w.output.type)
            : route::UploadEncoding::kAsStored;
    if (w.output.data == w.token_embd.data) {
      u.output = u.token_embd;
    } else if (head == route::UploadEncoding::kNativeQ6K) {
      // Every target logit reads the Q6_K head (Executor::HeadQ6K). output()
      // is its Q8_0 copy only when a draft head will read that copy.
      u.output_q6k = Projection(w.output, route::UploadRole::kOutputHead);
      u.output = route::NeedsQ8DraftHeadCopy(head, draft_head)
                     ? CopyAsQ8_0(w.output)
                     : u.output_q6k;
    } else {
      u.output = Projection(w.output, route::UploadRole::kOutputHead);
    }
    u.hc_head = Mixer(w.hc_head);
    u.layers.reserve(w.layers.size());
    for (const auto& l : w.layers) {
      u.layers.push_back(Layer(l));
      if (!ok) {
        return u;
      }
    }
    if (mtp != nullptr) {
      shard_base = trunk_shards;
      checkpoint_base = mtp_checkpoint_base;
      u.mtp = Layer(mtp->block);
    }
    return u;
  }
};

}  // namespace

DeviceModel::~DeviceModel() {
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
}

bool DeviceModel::SetDraftVocab(std::uint32_t prefix_rows,
                                std::vector<std::int32_t> specials,
                                std::string* error_msg) {
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  if (output_.empty() || output_.rows == 0 ||
      (output_.exl3 == nullptr && output_bytes_ % output_.rows != 0))
    return fail("draft vocabulary needs a row-addressable output head");
  if (prefix_rows == 0 || prefix_rows >= config_.GenerationVocabSize())
    return fail("draft vocabulary prefix must leave rows out");
  if (output_.exl3 != nullptr && prefix_rows % 128 != 0)
    return fail("EXL3 draft prefix must cover complete Hadamard segments");
  for (const auto id : specials) {
    if (id < static_cast<std::int32_t>(prefix_rows) ||
        static_cast<std::uint32_t>(id) >= config_.GenerationVocabSize())
      return fail("draft special tokens must lie above the prefix");
  }
  if (draft_copy_bytes_ != 0)
    return fail("draft vocabulary is already set");
  draft_output_ = output_;
  draft_output_.rows = prefix_rows;
  const bool exl3_copy = output_.exl3 != nullptr && output_.output_begin == 0 &&
                         output_.cols % 256 == 0 &&
                         output_.exl3->k == output_.cols;
  // A Q8_0 head (UD-Q4_K_XL's output.weight) also gets the copy (upstream
  // #1459): 267 -> 142 MB read per draft over the 98,304-row prefix.
  const bool q8_copy = output_.exl3 == nullptr &&
                       output_.type == core::GgmlType::kQ8_0 &&
                       output_.cols % 256 == 0;
  if (exl3_copy || q8_copy) {
    // Drafts read a 4-bit (GGML Q4_K) copy of the head's prefix (upstream
    // #1209 on EXL3, #1459 on Q8_0): the head is the larger part of each
    // draft step's weight traffic, and its proposals are verified, so this
    // changes acceptance only. The table rows above the prefix keep the
    // head. Optional: without it the draft reads the head prefix in place.
    const std::size_t bytes =
        std::size_t{prefix_rows} * (output_.cols / 256) * 144;
    const std::size_t scratch_floats =
        exl3_copy ? DraftHeadQ4KChunkFloats(output_.cols) : 0;
    void* q4k = nullptr;
    float* scratch_a = nullptr;
    float* scratch_b = nullptr;
    std::string failure;
    if (hip::AllocateDevice(&q4k, bytes + kTailMargin) != hipSuccess ||
        (exl3_copy &&
         (hip::AllocateDevice(&scratch_a, scratch_floats * sizeof(float)) !=
              hipSuccess ||
          hip::AllocateDevice(&scratch_b, scratch_floats * sizeof(float)) !=
              hipSuccess))) {
      failure = "device allocation failed";
    } else {
      try {
        if (exl3_copy)
          BuildDraftHeadQ4K(*output_.exl3, prefix_rows, q4k, scratch_a,
                            scratch_b, nullptr);
        else
          QuantizeQ8_0ToQ4K(output_.data, q4k, prefix_rows,
                            static_cast<std::uint32_t>(output_.cols), nullptr);
        if (hipMemsetAsync(static_cast<std::uint8_t*>(q4k) + bytes, 0,
                           kTailMargin, nullptr) != hipSuccess)
          failure = "tail clear failed";
      } catch (const std::exception& e) {
        failure = e.what();
      }
    }
    // Queued kernels may still read the scratch until this returns.
    if (hipStreamSynchronize(nullptr) != hipSuccess && failure.empty())
      failure = "quantization failed";
    (void)hipGetLastError();
    (void)hipFree(scratch_a);
    (void)hipFree(scratch_b);
    if (failure.empty()) {
      allocations_.push_back(q4k);
      bytes_ += bytes + kTailMargin;
      draft_copy_bytes_ = bytes + kTailMargin;
      draft_output_.data = q4k;
      draft_output_.type = core::GgmlType::kQ4_K;
      draft_output_.exl3 = nullptr;
      draft_output_.device_exl3 = nullptr;
      BuildDraftSketch();
    } else {
      (void)hipFree(q4k);
      // The "qwen38_flash_next:" prefix is the package's old name, kept so
      // the user-visible log line stays byte-identical.
      std::fprintf(stderr,
                   "qwen38_flash_next: Q4_K draft head copy skipped (%s); "
                   "drafts read the head prefix in place\n",
                   failure.c_str());
    }
  }
  draft_specials_ = std::move(specials);
  return true;
}

void DeviceModel::BuildDraftSketch() noexcept {
  // Greedy drafts that read only the rows near the argmax exactly find them
  // in a two-bit sketch of the copy and rescore those (upstream #1459:
  // 71 MB instead of 142 MB per draft). Optional, like the copy.
  const std::size_t rows = draft_output_.rows;
  const auto cols = static_cast<std::uint32_t>(draft_output_.cols);
  if (cols % 256 != 0 || cols > 3072 || rows == 0)
    return;
  const std::size_t groups = rows * (cols / 32);
  const std::size_t code_bytes = groups * sizeof(DraftSketchGroup);
  const std::size_t bytes =
      code_bytes + rows * sizeof(float) + groups + kTailMargin;
  void* sketch = nullptr;
  std::string failure;
  if (hip::AllocateDevice(&sketch, bytes) != hipSuccess) {
    failure = "device allocation failed";
  } else {
    auto* codes = static_cast<DraftSketchGroup*>(sketch);
    auto* row_scales = reinterpret_cast<float*>(
        static_cast<std::uint8_t*>(sketch) + code_bytes);
    auto* scales = reinterpret_cast<std::uint8_t*>(row_scales + rows);
    try {
      SketchQ4K(draft_output_.data, codes, scales, row_scales, rows, cols,
                nullptr);
      if (hipMemsetAsync(scales + groups, 0, kTailMargin, nullptr) !=
          hipSuccess)
        failure = "tail clear failed";
    } catch (const std::exception& e) {
      failure = e.what();
    }
    if (hipStreamSynchronize(nullptr) != hipSuccess && failure.empty())
      failure = "sketch failed";
    (void)hipGetLastError();
    if (failure.empty()) {
      allocations_.push_back(sketch);
      bytes_ += bytes;
      draft_sketch_bytes_ = bytes;
      draft_sketch_ = {codes, scales, row_scales};
      return;
    }
  }
  (void)hipFree(sketch);
  // Old package name kept in the log prefix (see the copy warning above).
  std::fprintf(stderr,
               "qwen38_flash_next: draft head sketch skipped (%s); greedy "
               "drafts read the Q4_K copy\n",
               failure.c_str());
}

std::size_t DeviceModel::DraftHeadCopyBytes() const noexcept {
  return draft_copy_bytes_ == 0 ? 0 : draft_copy_bytes_ + draft_sketch_bytes_;
}

std::size_t DeviceModel::ReleaseDraftHeadCopy() noexcept {
  const std::size_t bytes = DraftHeadCopyBytes();
  if (bytes == 0)
    return 0;
  void* copy = draft_output_.data;
  void* sketch = const_cast<void*>(draft_sketch_.codes);
  (void)hipDeviceSynchronize();
  (void)hipFree(copy);
  std::erase(allocations_, copy);
  if (sketch != nullptr) {
    (void)hipFree(sketch);
    std::erase(allocations_, sketch);
  }
  bytes_ -= bytes;
  draft_copy_bytes_ = 0;
  draft_sketch_bytes_ = 0;
  draft_sketch_ = {};
  const auto rows = draft_output_.rows;
  draft_output_ = output_;
  draft_output_.rows = rows;
  return bytes;
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const ModelWeights& w, const core::GgufReader& reader,
    const MtpWeights* mtp, const core::GgufReader* mtp_reader,
    std::string* error_msg) {
  // The metadata loader recognizes more size profiles than the kernels are
  // validated for; refuse those before allocating device weights.
  const ProfileTraits traits = Traits(w.config.profile);
  if (!traits.kernels_qualified) {
    if (error_msg != nullptr) {
      *error_msg = "no validated HIP kernels for the " +
                   std::string(traits.name) + " size profile";
    }
    return nullptr;
  }
  std::unique_ptr<DeviceModel> m(new DeviceModel());
  m->config_ = w.config;
  const auto regions = reader.GetMappedRegions();
  std::vector<core::GgufMappedRegion> shards(regions.begin(), regions.end());
  const auto shard_count = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr) {
    if (mtp_reader == nullptr) {
      if (error_msg)
        *error_msg = "MTP weights require their bound reader";
      return nullptr;
    }
    const auto extra = mtp_reader->GetMappedRegions();
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  const auto checkpoint_base = static_cast<std::uint32_t>(shards.size());
  if (w.exl3_storage) {
    const auto extra = w.exl3_storage->checkpoint->GetMappedRegions();
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  const auto mtp_checkpoint_base = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr && mtp->exl3_storage) {
    const auto extra = mtp->exl3_storage->checkpoint->GetMappedRegions();
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  auto stager = hip::WeightUpload::Create(shards, error_msg);
  if (!stager) {
    return nullptr;
  }
  const PrecisionPolicy precision = traits.precision;
  // Measure first: the placement is decided once, from the bytes this walk
  // will request of the device heap.
  std::uint64_t measured = 0;
  {
    std::vector<Conversion> conversions;
    std::vector<void*> allocations;
    std::size_t bytes = 0;
    std::size_t max_half_cols = 1;
    std::size_t max_q8_cols = 32;
    std::deque<std::vector<quant::exl3::DeviceLinear>> descriptors;
    Uploader measure{*stager,     nullptr,   conversions,
                     allocations, bytes,     max_half_cols,
                     max_q8_cols, error_msg, descriptors};
    measure.checkpoint_base = checkpoint_base;
    measure.mtp_checkpoint_base = mtp_checkpoint_base;
    measure.exl3_model = w.exl3_storage != nullptr;
    measure.hc_mode = w.hc_mode;
    measure.f32_router = precision.router_f32;
    measure.regions = shards;
    measure.draft_head = mtp != nullptr;
    measure.bf16_as_f16 = precision.bf16_matrices_as_f16;
    (void)measure.Model(w, mtp, shard_count);
    if (!measure.ok) {
      return nullptr;
    }
    measured = measure.requested;
  }
  const hip::WeightAllocator weights(measured);
  std::vector<Conversion> conversions;
  Uploader up{*stager,         &weights,  conversions,
              m->allocations_, m->bytes_, m->max_half_cols_,
              m->max_q8_cols_, error_msg, m->exl3_linears_};
  up.checkpoint_base = checkpoint_base;
  up.mtp_checkpoint_base = mtp_checkpoint_base;
  up.exl3_model = w.exl3_storage != nullptr;
  up.hc_mode = w.hc_mode;
  up.f32_router = precision.router_f32;
  up.regions = shards;
  up.draft_head = mtp != nullptr;
  up.bf16_as_f16 = precision.bf16_matrices_as_f16;
  Uploaded uploaded = up.Model(w, mtp, shard_count);
  if (!up.ok || !stager->Finish(error_msg)) {
    return nullptr;
  }
  assert(up.requested == measured);
  m->token_embd_ = uploaded.token_embd;
  m->output_ = uploaded.output;
  m->output_q6k_ = uploaded.output_q6k;
  // The row stride of the head as uploaded (re-encoded to Q8_0, or BF16
  // converted to F16 in place); an EXL3 head keeps the file's size.
  m->output_bytes_ =
      uploaded.output.exl3 != nullptr
          ? w.output.SizeBytes()
          : std::size_t{uploaded.output.rows} *
                UploadedRowBytes(uploaded.output.type, uploaded.output.cols);
  m->hc_head_ = uploaded.hc_head;
  m->layers_ = std::move(uploaded.layers);
  m->mtp_ = uploaded.mtp;
  m->has_mtp_ = mtp != nullptr;
  for (const auto& c : conversions) {
    NarrowActivations(static_cast<const float*>(c.source), c.destination, false,
                      c.count, nullptr);
  }
  for (const auto& c : up.q8_conversions)
    QuantizeHalfQ8_0(c.source, c.destination, c.count, nullptr);
  for (const auto& [data, count] : up.bf16_conversions)
    ConvertBf16ToF16InPlace(data, count, nullptr);
  const auto status = hipDeviceSynchronize();
  if (status != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg =
          "weight conversion failed: " + std::string(hipGetErrorString(status));
    }
    return nullptr;
  }
  for (const auto& c : conversions) {
    std::erase(m->allocations_, c.source);
    (void)hipFree(c.source);
    m->bytes_ -= c.count * sizeof(float) + kTailMargin;
  }
  for (const auto& c : up.q8_conversions) {
    if (!c.release_source)
      continue;
    std::erase(m->allocations_, c.source);
    (void)hipFree(c.source);
    m->bytes_ -= c.count * sizeof(std::uint16_t) + kTailMargin;
  }
  return m;
}

}  // namespace gufo::models::qwen4exp::rocm
