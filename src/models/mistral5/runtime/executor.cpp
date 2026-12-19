#include "src/models/mistral5/runtime/executor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <thread>

#include "src/core/hip/device_buffer.hpp"
#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/quant/host_convert.hpp"
#include "src/core/speculative/draft_vocab.hpp"
#include "src/core/weights/reencode.hpp"
#include "src/families/decoder/residual.hpp"
#include "src/kernels/rocm/activation/squared_relu.hpp"
#include "src/kernels/rocm/attention/selected.hpp"
#include "src/kernels/rocm/embedding/lookup_ops.hpp"
#include "src/kernels/rocm/gemm/fp32_projection.hpp"
#include "src/kernels/rocm/gemm/prefill_fp16.hpp"
#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/kernels/rocm/kv/cell.hpp"
#include "src/kernels/rocm/kv/quantize_groups.hpp"
#include "src/kernels/rocm/kv/store.hpp"
#include "src/kernels/rocm/moe/exl3_projection.hpp"
#include "src/kernels/rocm/moe/group.hpp"
#include "src/kernels/rocm/moe/half.hpp"
#include "src/kernels/rocm/moe/mxfp4.hpp"
#include "src/kernels/rocm/moe/route.hpp"
#include "src/kernels/rocm/norm/projection_ops.hpp"
#include "src/kernels/rocm/recurrent/gdn.hpp"
#include "src/kernels/rocm/residual/wide.hpp"
#include "src/kernels/rocm/w8a8/projection_ops.hpp"
#include "src/kernels/rocm/w8a8/shape.hpp"
#include "src/models/mistral5/checkpoint_weights.hpp"
#include "src/models/mistral5/runtime/plan.hpp"

namespace gufo::models::mistral5::runtime {

namespace {

namespace decoder = families::decoder;
using core::GgmlType;
using core::plan::BoundLaunch;
using core::plan::FamilyKernel;
using core::weights::DType;
using Bytes = core::hip::DeviceBuffer<std::byte>;

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Mistral 5: ") + what + ": " +
                             hipGetErrorString(status));
}
void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error("Mistral 5: " + what);
}

Bytes Device(std::size_t bytes) {
  Bytes b;
  std::string error;
  if (!b.Allocate(std::max<std::size_t>(bytes, 16), &error))
    throw std::runtime_error("Mistral 5: device allocation: " + error);
  return b;
}
Bytes Upload(const void* host, std::size_t bytes) {
  auto b = Device(bytes);
  Check(hipMemcpy(b.data(), host, bytes, hipMemcpyHostToDevice), "upload");
  return b;
}
Bytes Upload(std::span<const float> v) {
  return Upload(v.data(), v.size_bytes());
}

GgmlType Stored(DType d) {
  switch (d) {
    case DType::kBF16:
      return GgmlType::kBF16;
    case DType::kF32:
      return GgmlType::kF32;
    case DType::kF16:
      return GgmlType::kF16;
    default:
      throw std::runtime_error("Mistral 5: a dense linear is not BF16/F16/F32");
  }
}

}  // namespace

// ------------------------------------------------------------ resident

/// A Q8_0 matrix [rows][cols] (34-byte blocks of 32 inputs): read by the
/// packed Q8_1 row GEMV (decode rows) and the W8A8 WMMA GEMM (prompt
/// chunks) of the shared dense plan.
struct Q8Matrix {
  Bytes w;
  std::uint32_t rows{}, cols{};
};
/// A 16/32-bit matrix kept as stored, read by gemm::ProjectFp32 or the GDN
/// alpha/beta rows: small outputs whose selection or gates want the stored
/// precision.
struct WideMatrix {
  Bytes w;
  GgmlType type{};
  std::uint32_t rows{}, cols{};
};
/// Routed experts, resident MXFP4 rows (core/quant/mxfp4.hpp), expert e at
/// e * rows * Mxfp4RowBytes(cols).
struct ExpertBank {
  Bytes w;
  std::uint32_t rows{}, cols{}, experts{};
};

struct ResidentConnection {
  Bytes table;  ///< [read | decay | gain] F32, streams each
  Bytes norm;
};

struct ResidentBlock {
  ResidentConnection mixer, ffn;
  Bytes shortcut_read, shortcut_norm;  ///< expert blocks
  // GDP
  Q8Matrix qkv, gate, gdp_out;
  WideMatrix alpha;
  Bytes conv, a, dt, head_norm;
  // MQA and indexer
  Q8Matrix wq, wk, wv, wo, index_q;
  WideMatrix index_k, index_w;
  Bytes index_q_norm, index_q_bias, index_k_norm, index_k_bias;
  // dense FFN
  Q8Matrix dense_up, dense_down;
  // latent MoE
  WideMatrix router;
  Bytes router_bias, latent_norm;
  Q8Matrix latent_down, latent_up, shared_up, shared_down;
  ExpertBank experts_up, experts_down;
};

/// The MTP module (DEFINITION h): its input projection over [e; hh], its
/// norms, and one block's sparse MQA and latent MoE (ResidentBlock's
/// attention and expert fields).
struct ResidentMtp {
  Q8Matrix input;
  /// The draft head (LoadOptions::draft_vocab rows of the output head) and
  /// the token id of each of its rows; without it drafts read the head.
  std::optional<Q8Matrix> draft_head;
  std::vector<std::int32_t> draft_ids;
  Bytes norm_embedding, norm_hidden, attention_norm, ffn_norm, norm;
  ResidentBlock block;
};

class DeviceModel {
public:
  Config config;
  LoadOptions options;
  hip::kv::KvarnQuantizers quantizers{};
  std::uint32_t KvPlaneRows() const {
    return options.kvarn_bits
               ? std::min(options.context, hip::attention::kKvarnPlaneTokens)
               : options.context;
  }
  WideMatrix embedding;
  Q8Matrix head;
  Bytes readout, final_norm;
  std::vector<ResidentBlock> blocks;
  std::optional<ResidentMtp> mtp;
  std::unique_ptr<VisionEncoder> vision;
  std::size_t bytes{};
};

namespace {

class Encoder {
public:
  Encoder(const Config& c, const LoadOptions& o, std::size_t& bytes)
      : c_(c), o_(o), bytes_(bytes) {
    workers_ = o.workers ? o.workers
                         : std::max(1U, std::thread::hardware_concurrency());
  }

  /// Q8_0 rows of one or more stacked linears sharing their input width.
  Q8Matrix Q8(std::initializer_list<const Linear*> parts) {
    std::uint32_t rows = 0;
    auto host = Q8Host(parts, rows);
    return UploadQ8(host, rows, (*parts.begin())->cols);
  }
  Q8Matrix Q8(const Linear& m) { return Q8({&m}); }
  /// The encoded host rows, before their upload.
  std::vector<std::uint8_t> Q8Host(std::initializer_list<const Linear*> parts,
                                   std::uint32_t& rows) {
    rows = 0;
    const std::uint32_t cols = (*parts.begin())->cols;
    for (const auto* m : parts) {
      Require(m->cols == cols, "stacked Q8_0 parts differ in input width");
      rows += static_cast<std::uint32_t>(m->rows);
    }
    std::vector<std::uint8_t> host(core::weights::Q8_0Bytes(rows, cols));
    std::size_t row = 0;
    for (const auto* m : parts) {
      auto* dst = host.data() + core::weights::Q8_0Bytes(row, cols);
      const auto* src = reinterpret_cast<const std::uint8_t*>(m->data);
      Require(m->dtype == DType::kBF16, "Q8_0 linears must be stored BF16");
      if (m->qscale)
        core::weights::EncodeScaledE4m3RowsQ8_0(
            src, std::size_t{cols} * 2,
            reinterpret_cast<const float*>(m->qscale),
            c_.quantization->block_in, m->rows, cols, dst, workers_);
      else
        core::weights::EncodeRowsQ8_0Parallel(GgmlType::kBF16, src,
                                              std::size_t{cols} * 2, m->rows,
                                              cols, dst, workers_);
      row += m->rows;
    }
    return host;
  }
  Q8Matrix UploadQ8(const std::vector<std::uint8_t>& host, std::uint32_t rows,
                    std::uint32_t cols) {
    bytes_ += host.size();
    return {Upload(host.data(), host.size()), rows, cols};
  }
  /// The MTP draft head: the `keep` head rows of highest prior
  /// (speculative::HeadPriorRows) gathered from the encoded head `host`,
  /// and their ids.
  Q8Matrix DraftHead(const std::vector<std::uint8_t>& host, std::uint32_t rows,
                     std::uint32_t cols, std::uint32_t keep,
                     std::vector<std::int32_t>& ids) {
    const auto row_bytes = core::weights::Q8_0Bytes(1, cols);
    ids = core::speculative::HeadPriorRows(
        rows, cols, keep,
        [&](std::uint32_t first, std::uint32_t count, float* dst) {
          core::weights::DecodeRowsF32(GgmlType::kQ8_0,
                                       host.data() + first * row_bytes,
                                       row_bytes, count, cols, dst);
        },
        workers_);
    std::vector<std::uint8_t> subset(row_bytes * keep);
    for (std::uint32_t i = 0; i < keep; ++i)
      std::memcpy(
          subset.data() + i * row_bytes,
          host.data() +
              std::size_t{static_cast<std::uint32_t>(ids[i])} * row_bytes,
          row_bytes);
    return UploadQ8(subset, keep, cols);
  }

  WideMatrix Wide(std::initializer_list<const Linear*> parts) {
    const auto type = Stored((*parts.begin())->dtype);
    std::uint32_t rows = 0, cols = (*parts.begin())->cols;
    for (const auto* m : parts) {
      Require(Stored(m->dtype) == type && m->cols == cols && !m->qscale,
              "stacked 16-bit parts differ");
      rows += static_cast<std::uint32_t>(m->rows);
    }
    const std::size_t row_bytes = core::weights::UploadedRowBytes(type, cols);
    std::vector<std::uint8_t> host(row_bytes * rows);
    std::size_t row = 0;
    for (const auto* m : parts) {
      std::memcpy(host.data() + row * row_bytes, m->data, m->rows * row_bytes);
      row += m->rows;
    }
    bytes_ += host.size();
    return {Upload(host.data(), host.size()), type, rows, cols};
  }
  WideMatrix Wide(const Linear& m) { return Wide({&m}); }

  ExpertBank Experts(const std::vector<Linear>& experts) {
    const auto rows = static_cast<std::uint32_t>(experts.front().rows);
    const auto cols = static_cast<std::uint32_t>(experts.front().cols);
    const auto per = rows * quant::Mxfp4RowBytes(cols);
    std::vector<std::uint8_t> host(per * experts.size());
    for (std::size_t e = 0; e < experts.size(); ++e) {
      const auto& m = experts[e];
      Require(m.rows == rows && m.cols == cols && m.block_scale,
              "routed experts must be MXFP4 of one shape");
      Require(quant::LayMxfp4Rows(
                  reinterpret_cast<const std::uint8_t*>(m.data),
                  reinterpret_cast<const std::uint8_t*>(m.block_scale), rows,
                  cols, o_.nibbles, host.data() + e * per),
              "MXFP4 expert rows");
    }
    bytes_ += host.size();
    return {Upload(host.data(), host.size()), rows, cols,
            static_cast<std::uint32_t>(experts.size())};
  }

  Bytes Table(std::span<const float> v) {
    bytes_ += v.size_bytes();
    return Upload(v);
  }
  ResidentConnection Connect(const Connection& c) {
    const auto t = decoder::WideCoefficients::Connection(
        c.read, c.write, c.retention, c_.residual.max_forget);
    return {Table(t.table), Table(c.norm)};
  }
  Bytes Reader(std::span<const float> read) {
    return Table(decoder::WideCoefficients::Reader(read).table);
  }
  /// A sparse MQA mixer and its indexer.
  void Attention(ResidentBlock& r, const AttentionWeights& a) {
    r.wq = Q8(a.q);
    r.wk = Q8(a.k);
    r.wv = Q8(a.v);
    r.wo = Q8(a.out);
    r.index_q = Q8(a.index_q);
    r.index_k = Wide(a.index_k);
    r.index_w = Wide(a.index_weights);
    r.index_q_norm = Table(a.index_q_norm);
    r.index_q_bias = Table(a.index_q_bias);
    r.index_k_norm = Table(a.index_k_norm);
    r.index_k_bias = Table(a.index_k_bias);
  }
  /// A latent shortcut MoE block and its shortcut norm.
  void Moe(ResidentBlock& r, const MoeWeights& m) {
    r.shortcut_norm = Table(m.shortcut_norm);
    r.router = Wide(m.router);
    r.router_bias = Table(m.router_bias);
    r.latent_norm = Table(m.latent_norm);
    r.latent_down = Q8(m.latent_down);
    r.latent_up = Q8(m.latent_up);
    r.shared_up = Q8(m.shared_up);
    r.shared_down = Q8(m.shared_down);
    r.experts_up = Experts(m.expert_up);
    r.experts_down = Experts(m.expert_down);
  }

private:
  const Config& c_;
  const LoadOptions& o_;
  std::size_t& bytes_;
  unsigned workers_{};
};

}  // namespace

namespace {
/// kPrefillPassRows (at least a verification pass), halved while the
/// session memory that grows with the pass width would take more than
/// 1 / kSessionsBeside of the device memory free beside the resident
/// weights and hip::kDispatchReserve. The context-sized part (KV, indexer
/// keys) does not shrink with the width and is not counted.
std::uint32_t PassRows(DeviceModel& model) {
  std::size_t free = 0, total = 0;
  Check(hipMemGetInfo(&free, &total), "device memory");
  const std::size_t room =
      free > hip::kDispatchReserve ? free - hip::kDispatchReserve : 0;
  Require(model.options.draft_tokens < kPrefillPassRows,
          "a verification pass (1 + draft tokens rows) exceeds the default "
          "prefill pass");
  const std::uint32_t least = std::max(model.options.batch_sessions, 1U) *
                              (model.options.draft_tokens + 1);
  auto& rows = model.options.chunk_rows;
  rows = 1;
  const std::size_t fixed = Session::DeviceBytes(model);
  for (rows = kPrefillPassRows; rows / 2 >= least; rows /= 2)
    if (Session::DeviceBytes(model) - fixed <= room / kSessionsBeside)
      break;
  return rows;
}
}  // namespace

std::shared_ptr<const DeviceModel> LoadDeviceModel(
    const std::filesystem::path& directory, const LoadOptions& options) {
  auto checkpoint = CheckpointWeights::Open(directory);
  auto model = std::make_shared<DeviceModel>();
  model->config = checkpoint->config;
  model->options = options;
  const auto& c = model->config;
  if (!model->options.context)
    model->options.context = c.max_positions;
  Require(model->options.context <= c.max_positions,
          "the context capacity exceeds max_position_embeddings");
  Require(hip::residual::WideReadShape(c.residual.streams, c.hidden) &&
              hip::residual::WideWriteShape(c.residual.streams, c.hidden),
          "the wide residual kernels do not take this stream geometry");
  if (const auto bits = options.kvarn_bits) {
    const auto dim = c.attention.head_dim;
    Require(hip::attention::SupportedKvarnBits(bits) &&
                hip::KvarnSupportsHeadDim(dim),
            "unsupported KVarN precision or head width");
    // The direct writer must retain the incomplete group leading a pass,
    // including after a speculative rewind. Longer prompts take more passes.
    const auto limit = hip::attention::kKvarnDirectRows;
    Require(options.draft_tokens < limit,
            "verification rows exceed the KVarN ring");
    model->options.chunk_rows = std::min(options.chunk_rows, limit);
    model->quantizers = hip::kv::ResolveKvarnQuantizers(bits, dim);
    Check(hip::attention::PrepareInputs(), "KVarN rotations module");
    Check(hip::kv::PrepareQuantizer(), "KVarN quantizer module");
  }
  Encoder enc(c, model->options, model->bytes);
  model->embedding = enc.Wide(checkpoint->embedding);
  std::uint32_t head_rows = 0;
  auto head = enc.Q8Host({&checkpoint->output}, head_rows);
  model->head = enc.UploadQ8(head, head_rows, checkpoint->output.cols);
  // The draft head gathers from the encoded rows after the MTP module.
  if (!options.draft_tokens || !options.draft_vocab ||
      options.draft_vocab >= head_rows)
    std::vector<std::uint8_t>().swap(head);
  model->readout = enc.Reader(checkpoint->readout);
  model->final_norm = enc.Table(checkpoint->final_norm);
  model->blocks.resize(c.blocks.size());
  for (std::size_t b = 0; b < c.blocks.size(); ++b) {
    const auto& kind = c.blocks[b].kind;
    const auto& w = checkpoint->blocks[b];
    auto& r = model->blocks[b];
    r.mixer = enc.Connect(w.mixer);
    if (kind.mixer.recurrent) {
      const auto& g = w.gdp;
      r.qkv = enc.Q8({&g.q, &g.k, &g.v});
      r.gate = enc.Q8(g.gate);
      // Decode packs the mixed rows once for both (quantize).
      Require(r.gate.cols == r.qkv.cols, "GDP gate and qkv input widths");
      r.alpha = enc.Wide({&g.decay, &g.beta});
      r.gdp_out = enc.Q8(g.out);
      r.conv = enc.Table(g.conv);
      std::vector<float> a(g.a_log.size());
      std::transform(g.a_log.begin(), g.a_log.end(), a.begin(),
                     [](float v) { return -std::exp(v); });
      r.a = enc.Table(a);
      r.dt = enc.Table(g.dt_bias);
      r.head_norm = enc.Table(g.norm);
    } else {
      enc.Attention(r, w.attention);
    }
    if (kind.feed == FeedForward::None)
      continue;
    r.ffn = enc.Connect(w.ffn);
    if (kind.feed == FeedForward::Dense) {
      r.dense_up = enc.Q8(w.dense_up);
      r.dense_down = enc.Q8(w.dense_down);
      continue;
    }
    r.shortcut_read = enc.Reader(w.shortcut_read);
    enc.Moe(r, w.moe);
  }
  if (options.draft_tokens) {
    Require(c.mtp && checkpoint->mtp,
            "speculative decoding needs the checkpoint's MTP module");
    Require(c.mtp->layers == 1,
            "the MTP module must be one layer applied at every depth");
    // The module shares indexer scratch and runs a plain cache program.
    Require(c.mtp->indexer.heads == c.attention.indexer.heads &&
                c.mtp->indexer.head_dim == c.attention.indexer.head_dim,
            "the MTP indexer must have the trunk indexer's heads and head "
            "size");
    Require(options.chunk_rows == 0 ||
                std::uint64_t{options.draft_tokens} + 1 <= options.chunk_rows,
            "a verification pass (1 + draft tokens rows) exceeds the chunk "
            "rows");
    const auto& w = *checkpoint->mtp;
    auto& r = model->mtp.emplace();
    // The module's linears follow the trunk's role rules: MXFP8 rows
    // through the qscale E4M3 encode to Q8_0, BF16 rows to Q8_0, the
    // indexer key and head weights and the router as stored.
    r.input = enc.Q8(w.input);
    r.norm_embedding = enc.Table(w.norm_embedding);
    r.norm_hidden = enc.Table(w.norm_hidden);
    r.attention_norm = enc.Table(w.attention_norm);
    r.ffn_norm = enc.Table(w.ffn_norm);
    r.norm = enc.Table(w.norm);
    enc.Attention(r.block, w.attention);
    enc.Moe(r.block, w.moe);
    if (options.draft_vocab && options.draft_vocab < head_rows)
      r.draft_head = enc.DraftHead(head, head_rows, checkpoint->output.cols,
                                   options.draft_vocab, r.draft_ids);
    std::vector<std::uint8_t>().swap(head);
  }
  // A batched pass holds at most the sessions the recurrent batch kernel
  // takes (GdnBatchLanes) and whose rows fit one pass; more sessions than
  // that decode in several passes.
  auto& batch = model->options.batch_sessions;
  batch =
      std::clamp(batch, 1U, hip::recurrent::GdnBatchLanes(c.gdp.conv_kernel));
  if (!model->options.chunk_rows)
    model->options.chunk_rows = PassRows(*model);
  batch = std::min(
      batch, model->options.chunk_rows / (model->options.draft_tokens + 1));
  Check(hip::moe::PrepareRouterModule(), "router module");
  Check(hip::moe::PrepareHalfTiles(), "half-input tile module");
  Check(hip::recurrent::PrepareGdnModule(), "recurrent module");
  Check(hip::attention::PrepareSelected(), "selected attention module");
  Check(hip::attention::PrepareSelection(), "indexer selection module");
  Check(hip::ggml::PrepareProjection(), "packed projection module");
  Check(hip::ggml::PrepareRows(), "row packing module");
  if (c.vision)
    model->vision = std::make_unique<VisionEncoder>(std::move(checkpoint),
                                                    model->options.chunk_rows);
  return model;
}

const Config& ConfigOf(const DeviceModel& model) {
  return model.config;
}
int KvarnBitsOf(const DeviceModel& model) {
  return model.options.kvarn_bits;
}
VisionEncoder* VisionOf(const DeviceModel& model) {
  return model.vision.get();
}
std::size_t ResidentBytes(const DeviceModel& model) {
  return model.bytes + (model.vision ? model.vision->ResidentBytes() : 0);
}
std::uint32_t ContextOf(const DeviceModel& model) {
  return model.options.context;
}
std::uint32_t ChunkRowsOf(const DeviceModel& model) {
  return model.options.chunk_rows;
}
std::uint32_t BatchSessionsOf(const DeviceModel& model) {
  return model.options.batch_sessions;
}
std::uint32_t VerifyRowsOf(const DeviceModel& model) {
  return model.mtp ? model.options.draft_tokens + 1 : 0;
}
quant::Mxfp4Nibbles NibblesOf(const DeviceModel& model) {
  return model.options.nibbles;
}

// ------------------------------------------------------------- session

namespace {

/// Largest input width of a Q8_0 projection: the packed and tiled
/// activation scratch is sized by it.
std::uint32_t MaxQ8Input(const Config& c, bool mtp) {
  return std::max({c.hidden, c.gdp.heads * c.gdp.v_head_dim,
                   c.attention.heads * c.attention.head_dim, c.dense_hidden,
                   c.moe.latent_dim, c.moe.expert_hidden,
                   mtp ? 2 * c.hidden : 0U});
}

std::uint32_t SelectionRows(const LoadOptions& o) {
  if (o.selection_rows)
    return std::min(o.selection_rows, o.chunk_rows);
  constexpr std::size_t kScoreBytes = std::size_t{64} << 20;
  const auto rows = kScoreBytes / (std::size_t{o.context} * sizeof(float));
  return static_cast<std::uint32_t>(
      std::clamp<std::size_t>(rows, 1, o.chunk_rows));
}

std::uint32_t MaskWords(std::uint32_t context) {
  return (context + 31) / 32;
}

/// The bytes of every buffer a session allocates, in allocation order.
struct SessionLayout {
  std::size_t total{};
  std::size_t Add(std::size_t bytes) {
    const auto at = total;
    total += (bytes + 255) / 256 * 256;
    return at;
  }
};

}  // namespace

struct Session::Impl {
  const DeviceModel& m;
  const Config& c;
  hipStream_t stream;
  std::uint32_t rows_cap, sel_rows, mask_words;
  Bytes arena;
  // device control
  std::uint32_t* d_start{};
  std::int32_t* d_tokens{};
  // per-layer state
  struct GdpState {
    float *state{}, *history{};
    /// Verification records (hip::recurrent::GdnRecordLayout rows) and the
    /// convolution history after each proper prefix.
    hip::recurrent::RollbackRows records, conv_records;
  };
  struct AttentionState {
    __half *kv{}, *index{};  ///< kv: K rows then V rows
    std::uint8_t* records{};
  };
  std::vector<GdpState> gdp;
  std::vector<AttentionState> attn;
  // MTP: the module's attention cache and pass scratch
  bool mtp{};
  std::uint32_t verify_cap{};  ///< rows of a verification pass, or zero
  AttentionState mtp_attn;
  std::uint32_t* d_mtp_start{};
  std::int32_t* d_mtp_tokens{};
  float *mtp_embedding{}, *mtp_previous{}, *joined{}, *mtp_x{}, *mtp_res{},
      *mtp_hidden{}, *mtp_logits{};
  /// The commit's restore descriptors (RestoreGdnLayers), filled at
  /// allocation: table t (restore_layers entries) keeps t + 1 rows of a
  /// longer verification and restores the convolution history after them;
  /// the last table keeps a whole verification (history as the pass left
  /// it).
  hip::recurrent::GdnRestoreLayer* restore_table{};
  std::uint32_t restore_layers{};
  hip::HostAllocations host_tables;
  // pass scratch
  float *streams{}, *mixed{}, *shortcut{}, *mix{}, *block_out{}, *ffn_out{},
      *hidden{}, *logits{};
  /// q8_side: the side lane's packed projection rows. staged: a prompt
  /// projection's input in its GEMM's form, tiled Q8 (W8A8) or F16 rows.
  void *q8_rows{}, *staged{}, *q8_side{};
  float *qkv{}, *z{}, *ab{}, *conv_scratch{}, *qn{}, *kn{}, *raw{}, *gdn_out{};
  /// The fused decode recurrence's counters (GdnFusedStateBytes, zero
  /// between launches).
  void* gdn_fused{};
  float *q{}, *k{}, *v{}, *ctx{}, *ik{}, *xn{}, *iq{}, *iw{}, *scores{};
  std::uint32_t* mask{};
  float *router{}, *weights{}, *shared{}, *shared_act{}, *latent{},
      *latent_sum{}, *act{}, *expert_out{}, *dense_act{};
  std::int32_t* ids{};
  hip::moe::RouteTile* tiles{};
  std::uint32_t* tile_count{};
  __half *half_in{}, *act_half{}, *down_half{};
  int *bounds{}, *rows_slot{}, *rows_token{};
  hip::moe::Bucket* buckets{};
  unsigned* bucket_count{};
  unsigned bucket_capacity{};

  // programs
  /// forward[prefill]: decode and verification passes run each expert
  /// block's routed part (moe_split) beside its mixer, prompt chunks do
  /// not; mixer_visit[shortcut], feed_visit[shortcut].
  Program forward[2];
  Program mixer_visit[2], feed_visit[2];
  /// moe_program[prefill]: trunk feed-forward visits, whose write adds the
  /// returned shared rows; mtp_moe[prefill]: the MTP block's, whole.
  Program gdp_program[2][2], attn_program[2][2], moe_program[2], mtp_moe[2],
      dense_ffn[2];
  RoutedMoe moe_split;
  Program mixer_rest, feed_shared, feed_finish;
  /// projection_half: prompt projections where hip::w8a8::Q8HalfTiles holds.
  Program projection[2], projection_half;
  Program mtp_program[2], attn_cache, mtp_attention[2];

  // pass state
  std::uint32_t rows{}, start{};
  PassClass pass{};
  /// The sessions of the pass and their rows (this session alone for its
  /// own pass): rows [offset, offset + rows) are `owner`'s at positions from
  /// `start`; `records` keeps their recurrent updates (Verify).
  struct Lane {
    Impl* owner;
    std::uint32_t offset, rows, start;
    bool sparse, records;
  };
  std::vector<Lane> lanes;
  /// Sessions of a batched pass (LoadOptions::batch_sessions) and, per
  /// recurrent block, its slice of batch_cap recurrent batch items (mapped
  /// host table, device view batch_device).
  std::uint32_t batch_cap{};
  std::vector<std::uint32_t> recurrent_slot;
  hip::recurrent::GdnBatchItem *batch_items{}, *batch_device{};
  /// Recorded on this session's stream before a batched pass on another
  /// session's stream writes its state.
  hipEvent_t batch_ready{};
  /// After the last commit's restore (Commit), for the destructor.
  hipEvent_t commit_done{};

  // MTP bookkeeping (Session's comment): the last target pass's first
  // position, the rows it kept and their tokens; the MTP entries done; the
  // next entry of a draft chain; the rows of an uncommitted verification.
  std::uint32_t last_start{}, last_rows{}, mtp_entry{}, draft_entry{};
  std::uint32_t mtp_start{};
  std::vector<std::int32_t> last_tokens, mtp_tokens;
  std::uint32_t verifying{};

  /// The plan's side lane: forks after the main work so far, joins before
  /// the next main launch that reads its writes.
  hipStream_t side_stream{};
  hipEvent_t side_fork{}, side_done{};
  bool ForkSide() {
    return hipEventRecord(side_fork, stream) == hipSuccess &&
           hipStreamWaitEvent(side_stream, side_fork, 0) == hipSuccess;
  }
  bool JoinSide() {
    return hipEventRecord(side_done, side_stream) == hipSuccess &&
           hipStreamWaitEvent(stream, side_done, 0) == hipSuccess;
  }
  /// Where a launch of a plan lane goes: its stream and its packed
  /// projection rows (the side lane has its own, as it runs beside the
  /// main one).
  struct Queue {
    hipStream_t stream;
    void* q8_rows;
  };
  Queue Main() const { return {stream, q8_rows}; }
  Queue Of(core::plan::Lane lane) const {
    return lane == core::plan::Lane::kSide ? Queue{side_stream, q8_side}
                                           : Main();
  }

  /// `measure` only sizes the arena (DeviceBytes): no programs, no device
  /// memory.
  Impl(const DeviceModel& model, hipStream_t s, bool measure = false);
  ~Impl();
  void Build();
  /// The arena's bytes; allocates and binds it unless only measuring.
  std::size_t Allocate(bool allocate = true);
  void Reset();
  /// A target pass; `verify` records its recurrent updates (Verify).
  void Run(std::span<const std::int32_t> tokens, std::uint32_t position,
           const PassOutput& out, bool verify, ImageRows images);
  // MTP (Session's comment)
  /// The end of the last target pass: the entries its hidden rows owe end
  /// here.
  std::uint32_t TargetEnd() const { return last_start + last_rows; }
  /// The token entry j joins: the last pass's token after it, or `next`
  /// after the last pass.
  std::int32_t EntryToken(std::uint32_t j, std::int32_t next) const {
    return j + 1 < TargetEnd() ? last_tokens[j + 1 - last_start] : next;
  }
  /// Logits one draft writes: the draft head's rows, or the vocabulary.
  std::uint32_t DraftRows() const {
    return m.mtp && m.mtp->draft_head ? m.mtp->draft_head->rows : c.vocab;
  }
  const float* HiddenRow(std::uint32_t j) const {
    return hidden + std::size_t{j - last_start} * c.hidden;
  }
  /// Runs MTP entries [first, first + n) from `previous` rows; `full` runs
  /// one entry to the head and copies its logits to `out`.
  void MtpPass(std::uint32_t first, std::span<const std::int32_t> tokens,
               const float* previous, bool full, std::span<float> out,
               ImageRows images = {});
  /// Stores the cache rows of every entry the last pass's hidden rows owe,
  /// `next` following them.
  void CatchUp(std::int32_t next, ImageRows images = {});
  void Draft(std::int32_t token, std::span<float> logits);
  void Commit(std::uint32_t keep);

  // ------------------------------------------------------ projection
  struct Projection {
    Impl& e;
    const Q8Matrix& w;
    const float* x;
    float* out;
    std::uint32_t rows;
    Queue q;
    bool pack_rows() {
      Check(hip::ggml::PackRows(x, q.q8_rows, rows, w.cols, q.stream),
            "Q8_1 row packing");
      return true;
    }
    bool vec() {
      e.ProjectPacked(w, q.q8_rows, out, rows, q.stream);
      return true;
    }
    bool tile() {
      hip::w8a8::QuantizeQ8Tiled(x, e.staged, rows, w.cols, q.stream);
      return true;
    }
    bool tiled_gemm() {
      Require(hip::w8a8::W8A8Gemm(w.w.data(), e.staged, out, rows, w.rows,
                                  w.cols, q.stream),
              "W8A8 projection");
      return true;
    }
    bool half() {
      hip::w8a8::NarrowHalf(x, static_cast<__half*>(e.staged),
                            std::size_t{rows} * w.cols, q.stream);
      return true;
    }
    bool half_gemm() {
      Require(hip::w8a8::Q8HalfGemm(w.w.data(),
                                    static_cast<const __half*>(e.staged), out,
                                    rows, w.rows, w.cols, w.cols, q.stream),
              "Q8_0 x F16 projection");
      return true;
    }
  };
  /// `w` over rows already packed (hip::ggml::PackRows) at `q8`.
  static void ProjectPacked(const Q8Matrix& w, const void* q8, float* out,
                            std::uint32_t n, hipStream_t on) {
    // Sessions share this launch. A wider peer must not change the
    // reduction tree used by an autoregressive row or a verified draft.
    const auto run = hip::ggml::ResolvePackedProjection(
        hip::ggml::PackedOp::kDecodeOrder, GgmlType::kQ8_0, w.cols);
    Require(run && run(w.w.data(), nullptr, q8, out, w.rows, n, w.cols, on),
            "packed Q8_0 projection");
  }
  void Project(const Q8Matrix& w, const float* x, float* out, std::uint32_t n,
               Queue q) {
    Projection p{*this, w, x, out, n, q};
    const auto& program = pass.prefill && hip::w8a8::Q8HalfTiles(n, w.rows)
                              ? projection_half
                              : projection[pass.prefill];
    Require(core::plan::ExecutePlan(program, &p), "projection program");
  }
  void Project(const Q8Matrix& w, const float* x, float* out, std::uint32_t n) {
    Project(w, x, out, n, Main());
  }
  void ProjectWide(const WideMatrix& w, const float* x, float* out,
                   std::uint32_t n, hipStream_t on) {
    hip::gemm::ProjectFp32(w.type, w.w.data(), x, out, n, w.rows, w.cols, on);
  }

  hip::residual::WideStreams Streams() {
    return hip::residual::WideStreams::Packed(
        streams, hip::residual::StreamType::kF32, c.residual.streams, c.hidden);
  }
  void Read(const Bytes& table, const Bytes& norm, float* out) {
    hip::residual::LaunchWideRead(Streams(), table.As<float>(),
                                  norm.As<float>(), c.norm_eps, rows,
                                  {.f32 = out}, stream);
  }
  void Write(const ResidentConnection& conn, const float* update,
             const float* extra = nullptr) {
    const auto* t = conn.table.As<float>();
    const auto s = c.residual.streams;
    hip::residual::LaunchWideWrite(Streams(), t + s, t + 2 * s, update,
                                   c.hidden, extra, extra ? c.hidden : 0, rows,
                                   stream);
  }
  /// The shared expert's rows added to the feed-forward result.
  void AddShared(hipStream_t on) {
    hip::LaunchBatchedResidualAdd(ffn_out, shared, ffn_out, rows, c.hidden, on);
  }

  // ----------------------------------------------------------- trunk
  struct Trunk {
    Impl& e;
    const PassOutput* out;
    std::span<const std::int32_t> tokens;
    ImageRows images{};
    void insert_images() {
      if (!images.empty())
        InsertImages(images, e.start, e.rows, e.streams, e.c.hidden,
                     e.c.residual.streams, e.stream);
    }
    void embed() {
      const auto lookup = hip::embedding::ResolveEmbeddingBroadcast(
          e.m.embedding.type, e.c.hidden);
      Require(lookup != nullptr, "embedding lookup");
      lookup(e.m.embedding.w.data(), e.d_tokens, e.streams, e.rows, e.c.hidden,
             e.c.residual.streams, e.stream);
    }
    void mixer_read(const BoundLaunch& op) {
      const auto& r = e.m.blocks[op.layer];
      e.Read(r.mixer.table, r.mixer.norm, e.mixed);
    }
    void shortcut(const BoundLaunch& op) {
      const auto& r = e.m.blocks[op.layer];
      e.Read(r.shortcut_read, r.shortcut_norm, e.shortcut);
    }
    bool routed(const BoundLaunch& op) {
      MoeFrame f{e, e.m.blocks[op.layer], e.Of(op.lane)};
      return core::plan::ExecutePlan(e.moe_split.routed, &f);
    }
    bool mixer(const BoundLaunch& op) { return e.Visit(op.layer, true); }
    bool feed(const BoundLaunch& op) { return e.Visit(op.layer, false); }
    bool finish(const BoundLaunch& op) {
      VisitFrame v{e, e.m.blocks[op.layer], op.layer, false};
      return core::plan::ExecutePlan(e.feed_finish, &v);
    }
    void readout() { e.Read(e.m.readout, e.m.final_norm, e.hidden); }
    void head() {
      // Prompt chunks before the last request no logits: no head GEMM.
      if (!out->logits)
        return;
      const auto n = out->all_rows ? e.rows : 1U;
      const float* x = e.hidden + std::size_t{e.rows - n} * e.c.hidden;
      e.Project(e.m.head, x, e.logits, n);
    }
  };

  struct VisitFrame {
    Impl& e;
    const ResidentBlock& r;
    std::uint32_t block;
    bool is_mixer;
    void read() {
      if (is_mixer)
        e.Read(r.mixer.table, r.mixer.norm, e.mixed);
      else
        e.Read(r.ffn.table, r.ffn.norm, e.mix);
    }
    void shortcut() { e.Read(r.shortcut_read, r.shortcut_norm, e.shortcut); }
    bool mixer() {
      return e.c.blocks[block].kind.mixer.recurrent ? e.Gdp(r, block)
                                                    : e.Attend(r, block);
    }
    bool ffn() {
      return e.c.blocks[block].kind.feed == FeedForward::Dense
                 ? e.Dense(r)
                 : e.Moe(r, e.moe_program[e.pass.prefill]);
    }
    bool ffn_shared() { return e.Moe(r, e.moe_split.shared); }
    void add() { e.AddShared(e.stream); }
    void write() {
      if (is_mixer)
        e.Write(r.mixer, e.block_out);
      else
        e.Write(r.ffn, e.ffn_out);
    }
    /// The feed-forward write with the shared rows as its addend.
    void write_sum() { e.Write(r.ffn, e.ffn_out, e.shared); }
  };
  bool Visit(std::uint32_t block, bool is_mixer) {
    const auto& kind = c.blocks[block].kind;
    const bool experts = kind.feed == FeedForward::Experts;
    VisitFrame v{*this, m.blocks[block], block, is_mixer};
    return core::plan::ExecutePlan(
        is_mixer ? experts && !pass.prefill ? mixer_rest : mixer_visit[experts]
        : !experts || pass.prefill ? feed_visit[experts]
                                   : feed_shared,
        &v);
  }

  // ------------------------------------------------------------- GDP
  struct GdpFrame {
    Impl& e;
    const ResidentBlock& r;
    std::uint32_t block;
    void qkv() { e.Project(r.qkv, e.mixed, e.qkv, e.rows); }
    void gate() { e.Project(r.gate, e.mixed, e.z, e.rows); }
    /// Decode: the mixed rows packed once for qkv_q8 and gate_q8.
    void quantize() {
      Check(
          hip::ggml::PackRows(e.mixed, e.q8_rows, e.rows, r.qkv.cols, e.stream),
          "Q8_1 row packing");
    }
    void qkv_q8() { ProjectPacked(r.qkv, e.q8_rows, e.qkv, e.rows, e.stream); }
    void gate_q8() { ProjectPacked(r.gate, e.q8_rows, e.z, e.rows, e.stream); }
    hip::recurrent::GdnAlphaBeta AlphaProjection() const {
      return {r.alpha.w.data(), AlphaType(r.alpha.type), e.mixed, r.alpha.cols,
              e.ab};
    }
    bool alpha() {
      return hip::recurrent::GdnAlphaBetaRows(AlphaProjection(), e.rows,
                                              r.alpha.rows, e.stream);
    }
    static hip::recurrent::GdnHeads Heads(const Config& c) {
      const auto& g = c.gdp;
      return {g.qk_head_dim,
              g.v_head_dim,
              g.householder,
              hip::recurrent::GateActivation::kSilu,
              hip::recurrent::GateOrder::kGateFirst,
              true,
              c.norm_eps};
    }
    /// `fused`: a decode pass's recurrence also projects decay/beta and
    /// writes the output rows packed (recurrence_alpha).
    bool advance(bool fused) {
      const auto& g = e.c.gdp;
      const auto heads = Heads(e.c);
      const auto channels = r.qkv.rows;
      // Several sessions' rows: the plan (PassClass::sessions) never fuses.
      if (e.pass.sessions) {
        if (fused)
          throw std::logic_error("Mistral 5: fused GDP in a batched pass");
        return batch(heads);
      }
      auto& s = e.gdp[block];
      const bool records = e.lanes.front().records;
      return hip::recurrent::GatedDeltaNet(
          e.qkv, channels, e.z, r.gate.rows, e.ab, r.conv.As<float>(),
          r.a.As<float>(), r.dt.As<float>(), r.head_norm.As<float>(), s.history,
          e.conv_scratch, e.qn, e.kn, e.raw, s.state, e.gdn_out, nullptr,
          records ? s.records : hip::recurrent::RollbackRows{},
          records ? s.conv_records : hip::recurrent::RollbackRows{}, e.rows,
          g.heads, g.heads, heads, g.conv_kernel, e.pass.prefill, false, 1e-6F,
          e.stream, nullptr, {}, 0, fused ? e.q8_rows : nullptr, false, nullptr,
          hip::recurrent::GdnStateFormat::kFp32, fused ? e.gdn_fused : nullptr,
          fused ? AlphaProjection() : hip::recurrent::GdnAlphaBeta{});
    }
    bool recurrence() { return advance(false); }
    bool recurrence_alpha() { return advance(true); }
    /// Several sessions' rows: each lane's recurrence on its own state,
    /// convolution history and records (GatedDeltaNetBatch).
    bool batch(const hip::recurrent::GdnHeads& heads) {
      const auto& g = e.c.gdp;
      const std::size_t channels = r.qkv.rows, value = r.gate.rows,
                        gates = std::size_t{g.heads} * (1 + g.householder),
                        keys = std::size_t{g.heads} * g.qk_head_dim;
      const auto slot = std::size_t{e.recurrent_slot[block]} * e.batch_cap;
      auto* items = e.batch_items + slot;
      std::uint32_t most = 0;
      for (std::size_t i = 0; i < e.lanes.size(); ++i) {
        const auto& l = e.lanes[i];
        auto& s = l.owner->gdp[block];
        const std::size_t o = l.offset;
        items[i] = {e.qkv + o * channels,
                    e.z + o * value,
                    e.ab + o * gates,
                    s.history,
                    e.conv_scratch + o * channels,
                    e.qn + o * keys,
                    e.kn + o * keys * g.householder,
                    e.raw + o * value,
                    s.state,
                    e.gdn_out + o * value,
                    l.records ? s.records : hip::recurrent::RollbackRows{},
                    l.records ? s.conv_records : hip::recurrent::RollbackRows{},
                    l.rows};
        most = std::max(most, l.rows);
      }
      const auto n = static_cast<std::uint32_t>(e.lanes.size());
      const std::uint32_t active =
          n == std::numeric_limits<std::uint32_t>::digits ? ~0U : (1U << n) - 1;
      return hip::recurrent::GatedDeltaNetBatch(
          e.batch_device + slot, n, most, active,
          static_cast<std::uint32_t>(channels),
          static_cast<std::uint32_t>(value), r.conv.As<float>(),
          r.a.As<float>(), r.dt.As<float>(), r.head_norm.As<float>(), g.heads,
          g.heads, heads, 1e-6F, e.stream);
    }
    void out() { e.Project(r.gdp_out, e.gdn_out, e.block_out, e.rows); }
    void out_q8() {
      ProjectPacked(r.gdp_out, e.q8_rows, e.block_out, e.rows, e.stream);
    }
  };
  static hip::recurrent::WeightType AlphaType(GgmlType type) {
    switch (type) {
      case GgmlType::kBF16:
        return hip::recurrent::WeightType::kBF16;
      case GgmlType::kF16:
        return hip::recurrent::WeightType::kF16;
      case GgmlType::kF32:
        return hip::recurrent::WeightType::kF32;
      default:
        throw std::runtime_error("Mistral 5: GDP decay/beta weight type");
    }
  }
  bool Gdp(const ResidentBlock& r, std::uint32_t block) {
    GdpFrame f{*this, r, block};
    return core::plan::ExecutePlan(gdp_program[pass.prefill][pass.sessions],
                                   &f);
  }

  // -------------------------------------------------------- attention
  /// One session's rows of an attention pass: its cache rows and first
  /// position (device), rows [offset, offset + rows) of the pass from
  /// `start`, and whether its queries select (SparseSelection).
  struct AttentionLane {
    AttentionState* s;
    const std::uint32_t* d_start;
    std::uint32_t offset, rows, start;
    bool sparse;
  };
  std::vector<AttentionLane> attention_lanes;
  struct AttentionFrame {
    Impl& e;
    const ResidentBlock& r;
    std::span<const AttentionLane> lanes;
    const Indexer& ix;
    int bits{};
    std::uint32_t KvRow() const {
      return e.c.attention.kv_heads * e.c.attention.head_dim;
    }
    std::uint32_t QueryRow() const {
      return e.c.attention.heads * e.c.attention.head_dim;
    }
    __half* K(const AttentionLane& l) const { return l.s->kv; }
    __half* V(const AttentionLane& l) const {
      const std::size_t rows = bits ? e.m.KvPlaneRows() : e.m.options.context;
      return l.s->kv + rows * KvRow();
    }
    const std::uint32_t* StoreRows() const {
      return bits ? hip::attention::KvarnFp16Rows() : nullptr;
    }
    hip::attention::KvarnReadView View(const AttentionLane& l) const {
      // Each query reads exactly the records of groups ending at or
      // before it, even inside a prompt pass or verification.
      return {.k_fp16 = K(l),
              .v_fp16 = V(l),
              .records = l.s->records,
              .kv_heads = e.c.attention.kv_heads,
              .bits = bits};
    }
    void project_q() { e.Project(r.wq, e.mixed, e.q, e.rows); }
    void project_k() { e.Project(r.wk, e.mixed, e.k, e.rows); }
    void project_v() { e.Project(r.wv, e.mixed, e.v, e.rows); }
    /// Row passes: the input packed once for Q, K and V.
    void quantize() {
      Check(
          hip::ggml::PackRows(e.mixed, e.q8_rows, e.rows, r.wq.cols, e.stream),
          "Q8_1 row packing");
    }
    void project_q8_q() {
      ProjectPacked(r.wq, e.q8_rows, e.q, e.rows, e.stream);
    }
    void project_q8_k() {
      ProjectPacked(r.wk, e.q8_rows, e.k, e.rows, e.stream);
    }
    void project_q8_v() {
      ProjectPacked(r.wv, e.q8_rows, e.v, e.rows, e.stream);
    }
    void store_k() {
      for (const auto& l : lanes)
        hip::kv::StoreKv(e.k + std::size_t{l.offset} * KvRow(), K(l), l.rows,
                         KvRow(), l.d_start, e.stream, StoreRows());
    }
    void store_v() {
      for (const auto& l : lanes)
        hip::kv::StoreKv(e.v + std::size_t{l.offset} * KvRow(), V(l), l.rows,
                         KvRow(), l.d_start, e.stream, StoreRows());
    }
    void rotate_kv() {
      const auto& a = e.c.attention;
      for (const auto& l : lanes)
        hip::attention::RotateKvRows(K(l), V(l), l.rows, a.kv_heads, l.d_start,
                                     e.stream, hip::attention::kKvarnRingRows,
                                     a.head_dim);
    }
    void quant_boundary() {
      // A rejected suffix may have completed a group. It becomes readable
      // only when this frontier completes and rewrites that group again.
      const auto heads = e.c.attention.kv_heads;
      for (const auto& l : lanes) {
        const auto before = hip::KvarnReadGroups(l.start);
        const auto after = hip::KvarnReadGroups(l.start + l.rows);
        if (after > before)
          e.m.quantizers.groups(K(l), V(l), 0, l.s->records, 0, nullptr, heads,
                                1, before + 1, after - before, e.stream,
                                hip::attention::kKvarnRingRows);
      }
    }
    void Rotate(float* x) {
      const auto& a = e.c.attention;
      hip::attention::RotateHeadRows(x, e.rows * a.heads, e.stream, a.head_dim);
    }
    void rotate_q() { Rotate(e.q); }
    void rotate_context() { Rotate(e.ctx); }
    void index_key() {
      e.ProjectWide(r.index_k, e.mixed, e.ik, e.rows, e.stream);
    }
    void store_index() {
      for (const auto& l : lanes)
        hip::attention::PoolIndexerBlocks(
            e.ik + std::size_t{l.offset} * ix.head_dim,
            r.index_k_norm.As<float>(), l.s->index, nullptr, l.d_start, l.rows,
            l.rows, 1, ix.head_dim, 0, 0.F, ix.norm_eps, 0, e.stream, nullptr,
            {}, nullptr, r.index_k_bias.As<float>());
    }
    void index_norm() {
      hip::LaunchLayerNormRows(e.mixed, r.index_q_norm.As<float>(),
                               r.index_q_bias.As<float>(), e.xn, e.rows,
                               e.c.hidden, ix.norm_eps, e.stream);
    }
    void index_query() { e.Project(r.index_q, e.xn, e.iq, e.rows); }
    void index_weights() {
      e.ProjectWide(r.index_w, e.mixed, e.iw, e.rows, e.stream);
    }
    void select() {
      // The selection scores rows * context floats: rows go in groups of
      // the load's selection rows.
      const auto launch =
          hip::attention::ResolveSelection(ix.heads, ix.head_dim);
      for (const auto& l : lanes) {
        if (!l.sparse)
          continue;
        for (std::uint32_t first = 0; first < l.rows; first += e.sel_rows) {
          const auto n = std::min(e.sel_rows, l.rows - first);
          const std::size_t row = l.offset + first;
          launch.For(n)(e.iq + row * ix.heads * ix.head_dim, l.s->index,
                        e.mask + row * e.mask_words, e.scores, n, l.d_start,
                        first, ix.heads, ix.head_dim, 1, ix.top_k, e.mask_words,
                        e.m.options.context, e.stream, l.start + first + n,
                        nullptr, e.iw + row * ix.heads);
        }
      }
    }
    // A WMMA query tile shares its first row's KVarN source. Split
    // the leading partial group; the aligned tiles that follow divide
    // the group exactly. Every tile in a pass uses the same mask kind.
    bool wmma(const BoundLaunch& op) {
      const auto& l = lanes.front();
      const auto ranges = decoder::AttentionTileShapes<hip::kKvarnGroupTokens>(
          {l.start, l.rows, l.sparse ? 0U : l.rows, 0, bits != 0, false, true});
      const auto tile = ranges.at(op.shape.range);
      if (!tile.rows)
        return true;
      const auto& a = e.c.attention;
      const std::size_t first = tile.first_row;
      const auto offset = first * QueryRow();
      const auto view = View(l);
      return hip::attention::WmmaCausalAttention(
          e.q + offset, nullptr, K(l), V(l),
          l.sparse ? e.mask + first * e.mask_words : nullptr,
          l.sparse ? e.mask_words : 0, e.ctx + offset, tile.rows,
          l.start + tile.first_row, a.heads, a.kv_heads, a.head_dim,
          hip::attention::kWmmaTokenRatio, e.stream, false, nullptr,
          bits ? &view : nullptr);
    }
    void per_query() {
      const auto& a = e.c.attention;
      for (const auto& l : lanes) {
        const auto view = View(l);
        hip::attention::Attention(
            e.q + std::size_t{l.offset} * QueryRow(), K(l), V(l),
            l.sparse ? e.mask + std::size_t{l.offset} * e.mask_words : nullptr,
            l.sparse ? e.mask_words : 0,
            e.ctx + std::size_t{l.offset} * QueryRow(), nullptr, 1, l.rows,
            l.d_start, a.heads, a.kv_heads, a.head_dim, 1, e.stream, nullptr,
            nullptr, 0, nullptr, bits ? &view : nullptr);
      }
    }
    void output() { e.Project(r.wo, e.ctx, e.block_out, e.rows); }
  };
  bool Attend(const ResidentBlock& r, std::uint32_t block) {
    attention_lanes.clear();
    for (const auto& l : lanes)
      attention_lanes.push_back({&l.owner->attn[block], l.owner->d_start,
                                 l.offset, l.rows, l.start, l.sparse});
    AttentionFrame f{*this, r, attention_lanes, c.attention.indexer,
                     m.options.kvarn_bits};
    return core::plan::ExecutePlan(attn_program[pass.prefill][pass.sparse], &f);
  }

  // ------------------------------------------------------------ dense
  struct DenseFrame {
    Impl& e;
    const ResidentBlock& r;
    void up() {
      e.Project(r.dense_up, e.mix, e.dense_act, e.rows);
      hip::activation::ClampedSquaredReluRows(
          e.dense_act, e.dense_act, nullptr, e.rows, r.dense_up.rows,
          r.dense_up.rows, e.c.activation_clamp, e.stream);
    }
    void down() { e.Project(r.dense_down, e.dense_act, e.ffn_out, e.rows); }
    /// Row passes: the activation writes the down projection's packed rows
    /// in place of its float rows.
    void up_q8() {
      e.Project(r.dense_up, e.mix, e.dense_act, e.rows);
      hip::activation::ClampedSquaredReluRows(
          e.dense_act, nullptr, nullptr, e.rows, r.dense_up.rows,
          r.dense_up.rows, e.c.activation_clamp, e.stream, e.q8_rows);
    }
    void down_q8() {
      ProjectPacked(r.dense_down, e.q8_rows, e.ffn_out, e.rows, e.stream);
    }
  };
  bool Dense(const ResidentBlock& r) {
    DenseFrame f{*this, r};
    return core::plan::ExecutePlan(dense_ffn[pass.prefill], &f);
  }

  // -------------------------------------------------------------- MoE
  struct MoeFrame {
    Impl& e;
    const ResidentBlock& r;
    /// The plan lane's stream and projection rows.
    Queue q;
    std::uint32_t Pairs() const { return e.rows * e.c.moe.experts_per_token; }
    void router() {
      e.ProjectWide(r.router, e.shortcut, e.router, e.rows, q.stream);
    }
    void topk() {
      const auto& mo = e.c.moe;
      hip::moe::RouterTopK(e.router, mo.experts, e.ids, e.weights, e.rows,
                           mo.experts, mo.experts_per_token, q.stream,
                           {hip::moe::RouterScore::kSigmoid,
                            r.router_bias.As<float>(), true, mo.routed_scale});
    }
    void shared_up() {
      e.Project(r.shared_up, e.mix, e.shared_act, e.rows, q);
      hip::activation::ClampedSquaredReluRows(
          e.shared_act, e.shared_act, nullptr, e.rows, r.shared_up.rows,
          r.shared_up.rows, e.c.activation_clamp, q.stream);
    }
    void shared_down() {
      e.Project(r.shared_down, e.shared_act, e.shared, e.rows, q);
    }
    /// Row passes (SharedDown::kPacked): the activation writes the down
    /// projection's packed rows in place of its float rows.
    void shared_up_q8() {
      e.Project(r.shared_up, e.mix, e.shared_act, e.rows, q);
      hip::activation::ClampedSquaredReluRows(
          e.shared_act, nullptr, nullptr, e.rows, r.shared_up.rows,
          r.shared_up.rows, e.c.activation_clamp, q.stream, q.q8_rows);
    }
    void shared_down_q8() {
      ProjectPacked(r.shared_down, q.q8_rows, e.shared, e.rows, q.stream);
    }
    void latent_down() {
      e.Project(r.latent_down, e.shortcut, e.latent, e.rows, q);
    }
    // decode: MXFP4 tile GEMV over route tiles no taller than the pass
    // (one-row decode: 97 -> 77 us up, 85 -> 78 us down, KNOWHOW
    // 2026-12-19).
    unsigned TileRows() const { return hip::moe::RouteTileRows(e.rows); }
    void route_tiles() {
      Check(hip::moe::BuildRouteTiles(e.ids, Pairs(), e.tiles, e.tile_count,
                                      e.c.moe.experts, TileRows(), q.stream),
            "route tiles");
    }
    hip::moe::Mxfp4Tiles Tiles() const {
      return {e.tiles, e.tile_count, Pairs(), TileRows()};
    }
    bool ungated_up() {
      const auto& b = r.experts_up;
      return hip::moe::RoutedMxfp4Tiles(
          b.w.data(), e.latent, b.cols, e.c.moe.experts_per_token, Tiles(),
          e.act, b.rows, b.rows, b.cols, b.experts, e.c.activation_clamp,
          q.stream);
    }
    bool ungated_down() {
      const auto& b = r.experts_down;
      return hip::moe::RoutedMxfp4Tiles(b.w.data(), e.act, b.cols, 1, Tiles(),
                                        e.expert_out, b.rows, b.rows, b.cols,
                                        b.experts, 0.F, q.stream);
    }
    void epilogue_vec() {
      hip::moe::MoeEpilogue(e.expert_out, e.weights, nullptr, nullptr, 0,
                            e.latent_sum, e.rows, e.c.moe.experts_per_token,
                            e.c.moe.latent_dim, q.stream);
    }
    // prompt chunks: F16 WMMA expert tiles over buckets
    unsigned Height() const {
      return hip::moe::HalfTileRows(Pairs(), e.c.moe.experts, false);
    }
    void compact() {
      const auto height = Height();
      const auto capacity = static_cast<unsigned>(
          hip::moe::BucketCapacity(Pairs(), e.c.moe.experts, height));
      Require(capacity <= e.bucket_capacity, "MoE bucket capacity");
      Check(hip::moe::BuildBuckets(e.ids, Pairs(), e.c.moe.experts, height,
                                   reinterpret_cast<unsigned*>(e.bounds),
                                   e.rows_slot,
                                   {.tiles = e.buckets,
                                    .size = e.bucket_count,
                                    .capacity = capacity},
                                   q.stream, nullptr, nullptr, 0, false,
                                   e.c.moe.experts_per_token, e.rows_token),
            "expert buckets");
    }
    void half_input() {
      hip::LaunchFloatToFp16(e.latent, e.half_in,
                             std::size_t{e.rows} * e.c.moe.latent_dim,
                             q.stream);
    }
    hip::moe::HalfTiles Map(const int* gather) const {
      const auto height = Height();
      const auto capacity = static_cast<unsigned>(
          hip::moe::BucketCapacity(Pairs(), e.c.moe.experts, height));
      return {nullptr,  e.bounds, gather,    e.rows_slot,
              capacity, height,   e.buckets, e.bucket_count};
    }
    bool wmma_gate() {
      const auto& b = r.experts_up;
      return hip::moe::ProjectHalfTiles(
          GgmlType::kMXFP4, b.w.data(), nullptr, e.half_in, Map(e.rows_token),
          hip::moe::HalfActivation::SquaredRelu(e.c.activation_clamp), nullptr,
          e.act_half, b.rows, b.cols, q.stream);
    }
    bool wmma_down() {
      const auto& b = r.experts_down;
      return hip::moe::ProjectHalfTiles(
          GgmlType::kMXFP4, b.w.data(), nullptr, e.act_half, Map(e.rows_slot),
          {}, nullptr, e.down_half, b.rows, b.cols, q.stream);
    }
    void epilogue_half() {
      hip::moe::MoeEpilogueVec4F16(
          e.down_half, e.weights, nullptr, nullptr, 0, e.latent_sum, e.rows,
          e.c.moe.experts_per_token, e.c.moe.latent_dim, q.stream);
    }
    void latent_norm() {
      hip::LaunchBatchedRMSNorm(e.latent_sum, r.latent_norm.As<float>(),
                                e.latent_sum, nullptr, e.rows,
                                e.c.moe.latent_dim, e.c.norm_eps, q.stream);
    }
    void latent_up() {
      e.Project(r.latent_up, e.latent_sum, e.ffn_out, e.rows, q);
    }
    void shared_add() { e.AddShared(q.stream); }
  };
  bool Moe(const ResidentBlock& r, const Program& program) {
    MoeFrame f{*this, r, Main()};
    return core::plan::ExecutePlan(program, &f);
  }

  // -------------------------------------------------------------- MTP
  struct MtpFrame {
    Impl& e;
    const ResidentMtp& w;
    const float* previous;
    std::span<float> out;
    ImageRows images;
    void insert_images() {
      // MTP entry j uses the input embedding from position j+1,
      // including the first token after a restored or chunked prefix.
      if (!images.empty())
        InsertImages(images, e.mtp_start + 1, e.rows, e.mtp_embedding,
                     e.c.hidden, 1, e.stream);
    }
    void Norm(const float* x, const Bytes& weight, float* y) {
      hip::LaunchBatchedRMSNorm(x, weight.As<float>(), y, nullptr, e.rows,
                                e.c.hidden, e.c.norm_eps, e.stream);
    }
    void embed() {
      const auto lookup = hip::embedding::ResolveEmbeddingBroadcast(
          e.m.embedding.type, e.c.hidden);
      Require(lookup != nullptr, "embedding lookup");
      lookup(e.m.embedding.w.data(), e.d_mtp_tokens, e.mtp_embedding, e.rows,
             e.c.hidden, 1, e.stream);
    }
    void joined() {
      // [RMSNorm_e(e) ; RMSNorm_h(h_prev)], embedding first.
      const auto h = e.c.hidden;
      Norm(e.mtp_embedding, w.norm_embedding, e.mtp_embedding);
      Norm(previous, w.norm_hidden, e.mtp_previous);
      Check(hip::moe::CopyRows2D(e.mtp_embedding, h, e.joined, 2 * h, e.rows, h,
                                 e.stream),
            "MTP join");
      Check(hip::moe::CopyRows2D(e.mtp_previous, h, e.joined + h, 2 * h, e.rows,
                                 h, e.stream),
            "MTP join");
    }
    void project() { e.Project(w.input, e.joined, e.mtp_x, e.rows); }
    void attention_norm() { Norm(e.mtp_x, w.attention_norm, e.mixed); }
    /// The module's own cache: one lane of the pass's rows.
    AttentionLane lane{};
    AttentionFrame Attention() {
      lane = {&e.mtp_attn, e.d_mtp_start, 0,
              e.rows,      e.mtp_start,   e.pass.sparse};
      return {e, w.block, std::span(&lane, 1), e.c.mtp->indexer};
    }
    bool cache() {
      auto f = Attention();
      return core::plan::ExecutePlan(e.attn_cache, &f);
    }
    bool attention() {
      auto f = Attention();
      return core::plan::ExecutePlan(e.mtp_attention[e.pass.sparse], &f);
    }
    void residual() {
      hip::LaunchBatchedResidualAdd(e.mtp_x, e.block_out, e.mtp_res, e.rows,
                                    e.c.hidden, e.stream);
    }
    void ffn_norm() { Norm(e.mtp_res, w.ffn_norm, e.mix); }
    void shortcut_norm() { Norm(e.mtp_x, w.block.shortcut_norm, e.shortcut); }
    bool ffn() { return e.Moe(w.block, e.mtp_moe[e.pass.prefill]); }
    void combine() {
      hip::LaunchBatchedResidualAdd(e.mtp_res, e.ffn_out, e.mtp_hidden, e.rows,
                                    e.c.hidden, e.stream);
      Norm(e.mtp_hidden, w.norm, e.mtp_hidden);
    }
    void head() {
      e.Project(w.draft_head ? *w.draft_head : e.m.head, e.mtp_hidden,
                e.mtp_logits, 1);
      Check(hipMemcpyAsync(out.data(), e.mtp_logits, out.size_bytes(),
                           hipMemcpyDeviceToHost, e.stream),
            "MTP logits download");
    }
  };
};

void Session::Impl::MtpPass(std::uint32_t first,
                            std::span<const std::int32_t> tokens,
                            const float* previous, bool full,
                            std::span<float> out, ImageRows images) {
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (std::uint64_t{first} + n > m.options.context)
    throw std::length_error("Mistral 5: an MTP pass runs past the context");
  if (full && (n != 1 || out.size() != DraftRows()))
    throw std::logic_error("Mistral 5: a full MTP pass runs one row");
  rows = n;
  mtp_start = first;
  pass = PassClassOf(n, first + n, c.mtp->indexer.top_k, full);
  mtp_tokens.assign(tokens.begin(), tokens.end());
  Check(hipMemcpyAsync(d_mtp_tokens, mtp_tokens.data(), tokens.size_bytes(),
                       hipMemcpyHostToDevice, stream),
        "MTP token upload");
  Check(hipMemcpyAsync(d_mtp_start, &mtp_start, sizeof(mtp_start),
                       hipMemcpyHostToDevice, stream),
        "MTP position upload");
  MtpFrame f{*this, *m.mtp, previous, out, images};
  Require(core::plan::ExecutePlan(mtp_program[full], &f), "MTP pass");
  Check(hipGetLastError(), "MTP launch");
  // The uploads read host members this call may change next.
  Check(hipStreamSynchronize(stream), "MTP pass");
}

void Session::Impl::CatchUp(std::int32_t next, ImageRows images) {
  const auto end = TargetEnd();
  if (!mtp || mtp_entry >= end)
    return;
  std::vector<std::int32_t> tokens;
  for (auto j = mtp_entry; j < end; ++j)
    tokens.push_back(EntryToken(j, next));
  MtpPass(mtp_entry, tokens, HiddenRow(mtp_entry), false, {}, images);
  mtp_entry = end;
  draft_entry = end;
}

void Session::Impl::Draft(std::int32_t token, std::span<float> logits) {
  if (!mtp)
    throw std::logic_error("Mistral 5: the session has no MTP module");
  if (verifying)
    throw std::logic_error("Mistral 5: a verification awaits its commit");
  const auto end = TargetEnd();
  const std::int32_t one[]{token};
  if (mtp_entry < end) {
    // The first draft: the entries before the last owe only their cache
    // rows; the last joins the anchor and runs to the head.
    std::vector<std::int32_t> tokens;
    for (auto j = mtp_entry; j + 1 < end; ++j)
      tokens.push_back(EntryToken(j, token));
    if (!tokens.empty())
      MtpPass(mtp_entry, tokens, HiddenRow(mtp_entry), false, {});
    MtpPass(end - 1, one, HiddenRow(end - 1), true, logits);
    mtp_entry = end;
    draft_entry = end;
    return;
  }
  if (end == 0 || draft_entry < end)
    throw std::logic_error("Mistral 5: no target hidden row to draft from");
  // A later depth: the previous draft's output and token.
  MtpPass(draft_entry, one, mtp_hidden, true, logits);
  ++draft_entry;
}

void Session::Impl::Commit(std::uint32_t keep) {
  const auto n = verifying;
  if (!n)
    throw std::logic_error("Mistral 5: no verification to commit");
  if (keep < 1 || keep > n)
    throw std::invalid_argument("Mistral 5: commit keeps 1..rows tokens");
  const auto& g = c.gdp;
  const auto heads = GdpFrame::Heads(c);
  const auto channels = heads.Channels(g.heads, g.heads);
  // Queued, not awaited: later passes run on this stream or wait for it
  // (ForwardBatch), and a capture of the state waits for it
  // (ContinuationAdapter).
  const auto table = std::size_t{keep < n ? keep - 1 : verify_cap - 1};
  hip::recurrent::RestoreGdnLayers(
      std::span<const hip::recurrent::GdnRestoreLayer>(
          restore_table + table * restore_layers, restore_layers),
      hip::recurrent::GdnStateFormat::kFp32, keep, n, g.heads, g.heads, heads,
      std::size_t{g.conv_kernel - 1} * channels, stream);
  Check(hipGetLastError(), "recurrent commit");
  Check(hipEventRecord(commit_done, stream), "recurrent commit");
  // The kept rows' hidden rows owe their MTP entries; the attention rows
  // past them are overwritten by later passes.
  last_rows = keep;
  last_tokens.resize(keep);
  verifying = 0;
}

Session::Impl::Impl(const DeviceModel& model, hipStream_t s, bool measure)
    : m(model), c(model.config), stream(s) {
  rows_cap = m.options.chunk_rows;
  mtp = m.mtp.has_value();
  verify_cap = mtp ? m.options.draft_tokens + 1 : 0;
  batch_cap = std::max(m.options.batch_sessions, 1U);
  sel_rows = SelectionRows(m.options);
  mask_words = MaskWords(m.options.context);
  if (measure)
    return;
  Check(hipStreamCreateWithFlags(&side_stream, hipStreamNonBlocking),
        "side stream");
  for (auto* event : {&side_fork, &side_done, &batch_ready, &commit_done})
    Check(hipEventCreateWithFlags(event, hipEventDisableTiming), "side event");
  Build();
  Allocate();
  Reset();
}

Session::Impl::~Impl() {
  // A commit's restore may still be queued (Commit does not wait); the
  // stream itself belongs to the session's owner.
  if (commit_done)
    (void)hipEventSynchronize(commit_done);
  for (auto event : {side_fork, side_done, batch_ready, commit_done})
    if (event)
      (void)hipEventDestroy(event);
  if (side_stream)
    (void)hipStreamDestroy(side_stream);
}

void Session::Impl::Build() {
  using I = Impl;
  const core::plan::KernelTable trunk{
      {"embed", FamilyKernel<&Trunk::embed>},
      {"insert images", FamilyKernel<&Trunk::insert_images>},
      {"mixer read", FamilyKernel<&Trunk::mixer_read>},
      {"shortcut", FamilyKernel<&Trunk::shortcut>},
      {"routed", FamilyKernel<&Trunk::routed>},
      {"recurrent", FamilyKernel<&Trunk::mixer>},
      {"attention", FamilyKernel<&Trunk::mixer>},
      {"feed forward", FamilyKernel<&Trunk::feed>},
      {"feed finish", FamilyKernel<&Trunk::finish>},
      {"readout", FamilyKernel<&Trunk::readout>},
      {"head", FamilyKernel<&Trunk::head>}};
  for (bool prefill : {false, true})
    forward[prefill] = core::plan::BuildPlan(ForwardList(c, !prefill), trunk);
  const core::plan::KernelTable visit{
      {"read", FamilyKernel<&I::VisitFrame::read>},
      {"shortcut", FamilyKernel<&I::VisitFrame::shortcut>},
      {"mixer", FamilyKernel<&I::VisitFrame::mixer>},
      {"ffn", FamilyKernel<&I::VisitFrame::ffn>},
      {"ffn_shared", FamilyKernel<&I::VisitFrame::ffn_shared>},
      {"add", FamilyKernel<&I::VisitFrame::add>},
      {"write", FamilyKernel<&I::VisitFrame::write>},
      {"write_sum", FamilyKernel<&I::VisitFrame::write_sum>}};
  const core::plan::KernelTable gdp_kernels{
      {"qkv", FamilyKernel<&GdpFrame::qkv>},
      {"gate", FamilyKernel<&GdpFrame::gate>},
      {"alpha", FamilyKernel<&GdpFrame::alpha>},
      {"recurrence", FamilyKernel<&GdpFrame::recurrence>},
      {"out", FamilyKernel<&GdpFrame::out>},
      {"quantize", FamilyKernel<&GdpFrame::quantize>},
      {"qkv_q8", FamilyKernel<&GdpFrame::qkv_q8>},
      {"gate_q8", FamilyKernel<&GdpFrame::gate_q8>},
      {"recurrence_alpha", FamilyKernel<&GdpFrame::recurrence_alpha>},
      {"out_q8", FamilyKernel<&GdpFrame::out_q8>}};
  using A = AttentionFrame;
  const core::plan::KernelTable attention_kernels{
      {"project_q", FamilyKernel<&A::project_q>},
      {"project_k", FamilyKernel<&A::project_k>},
      {"project_v", FamilyKernel<&A::project_v>},
      {"store_k", FamilyKernel<&A::store_k>},
      {"store_v", FamilyKernel<&A::store_v>},
      {"index_key", FamilyKernel<&A::index_key>},
      {"store_index", FamilyKernel<&A::store_index>},
      {"index_norm", FamilyKernel<&A::index_norm>},
      {"index_query", FamilyKernel<&A::index_query>},
      {"index_weights", FamilyKernel<&A::index_weights>},
      {"select", FamilyKernel<&A::select>},
      {"rotate_kv", FamilyKernel<&A::rotate_kv>},
      {"quant_boundary", FamilyKernel<&A::quant_boundary>},
      {"rotate_q", FamilyKernel<&A::rotate_q>},
      {"rotate_context", FamilyKernel<&A::rotate_context>},
      {"wmma_dense", FamilyKernel<&A::wmma>},
      {"wmma_sparse", FamilyKernel<&A::wmma>},
      {kPerQuery, FamilyKernel<&A::per_query>},
      {"output", FamilyKernel<&A::output>},
      {"quantize", FamilyKernel<&A::quantize>},
      {"project_q8_q", FamilyKernel<&A::project_q8_q>},
      {"project_q8_k", FamilyKernel<&A::project_q8_k>},
      {"project_q8_v", FamilyKernel<&A::project_q8_v>}};
  using M = MoeFrame;
  const core::plan::KernelTable moe_kernels{
      {"router", FamilyKernel<&M::router>},
      {"topk", FamilyKernel<&M::topk>},
      {"shared_up", FamilyKernel<&M::shared_up>},
      {"shared_down", FamilyKernel<&M::shared_down>},
      {"latent_down", FamilyKernel<&M::latent_down>},
      {"route_tiles", FamilyKernel<&M::route_tiles>},
      {"ungated_up", FamilyKernel<&M::ungated_up>},
      {"ungated_down", FamilyKernel<&M::ungated_down>},
      {"epilogue_vec", FamilyKernel<&M::epilogue_vec>},
      {"compact", FamilyKernel<&M::compact>},
      {"half_input", FamilyKernel<&M::half_input>},
      {"wmma_gate", FamilyKernel<&M::wmma_gate>},
      {"wmma_down", FamilyKernel<&M::wmma_down>},
      {"epilogue_half", FamilyKernel<&M::epilogue_half>},
      {"latent_norm", FamilyKernel<&M::latent_norm>},
      {"latent_up", FamilyKernel<&M::latent_up>},
      {"shared_add", FamilyKernel<&M::shared_add>},
      {"shared_up_q8", FamilyKernel<&M::shared_up_q8>},
      {"shared_down_q8", FamilyKernel<&M::shared_down_q8>}};
  const core::plan::KernelTable dense_kernels{
      {"up", FamilyKernel<&DenseFrame::up>},
      {"down", FamilyKernel<&DenseFrame::down>},
      {"up_q8", FamilyKernel<&DenseFrame::up_q8>},
      {"down_q8", FamilyKernel<&DenseFrame::down_q8>}};
  using P = Projection;
  const core::plan::KernelTable projection_kernels{
      {"pack_rows", FamilyKernel<&P::pack_rows>},
      {"vec", FamilyKernel<&P::vec>},
      {"tile", FamilyKernel<&P::tile>},
      {"tiled_gemm", FamilyKernel<&P::tiled_gemm>},
      {"half", FamilyKernel<&P::half>},
      {"half_gemm", FamilyKernel<&P::half_gemm>}};
  for (bool expert : {false, true}) {
    mixer_visit[expert] = core::plan::BuildPlan(MixerVisitList(expert), visit);
    feed_visit[expert] =
        core::plan::BuildPlan(FeedVisitList(expert), visit, VisitRules());
  }
  mixer_rest = core::plan::BuildPlan(MixerRestList(), visit);
  feed_shared = core::plan::BuildPlan(FeedSharedList(), visit);
  for (bool prefill : {false, true}) {
    const PassClass p{prefill, false};
    for (bool sessions : {false, true})
      gdp_program[prefill][sessions] =
          GdpProgram(c, {prefill, false, sessions}, gdp_kernels);
    moe_program[prefill] = MoeProgram(p, moe_kernels, true);
    mtp_moe[prefill] = MoeProgram(p, moe_kernels, false);
    if (!prefill)
      moe_split = SplitRouted(moe_program[prefill]);
    projection[prefill] = decoder::BuildDensePlan(
        decoder::SelectDense(kQ8Projection, DenseKey(p)), projection_kernels);
    for (bool sparse : {false, true})
      attn_program[prefill][sparse] =
          AttentionProgram(c, {prefill, sparse}, m.options.context,
                           attention_kernels, m.options.kvarn_bits != 0);
    dense_ffn[prefill] = DenseFfnProgram(p, dense_kernels);
  }
  // The feed-forward visits add the shared rows: the trunk's MoE programs
  // must return them, and the routed part must end the decode program.
  for (bool prefill : {false, true})
    Require(decoder::SelectMoe(MoeFeaturesOf(), MoeKey({prefill, false}, true))
                .return_shared,
            "the trunk MoE program returns the shared rows");
  Require(moe_split.finish.empty(), "the routed part returns the MoE result");
  feed_finish = core::plan::BuildPlan(FeedFinishList(), visit, VisitRules());
  projection_half = decoder::BuildDensePlan(
      decoder::SelectDense(kQ8HalfProjection, DenseKey({true, false})),
      projection_kernels);
  if (!mtp)
    return;
  attn_cache = AttentionCacheProgram(attention_kernels);
  // A full MTP pass is one row. Its separate history stays FP16.
  for (bool sparse : {false, true})
    mtp_attention[sparse] = AttentionProgram(
        c, {false, sparse}, m.options.context, attention_kernels);
  const core::plan::KernelTable mtp_kernels{
      {"embed", FamilyKernel<&MtpFrame::embed>},
      {"insert images", FamilyKernel<&MtpFrame::insert_images>},
      {"joined", FamilyKernel<&MtpFrame::joined>},
      {"project", FamilyKernel<&MtpFrame::project>},
      {"attention_norm", FamilyKernel<&MtpFrame::attention_norm>},
      {"cache", FamilyKernel<&MtpFrame::cache>},
      {"attention", FamilyKernel<&MtpFrame::attention>},
      {"residual", FamilyKernel<&MtpFrame::residual>},
      {"ffn_norm", FamilyKernel<&MtpFrame::ffn_norm>},
      {"shortcut_norm", FamilyKernel<&MtpFrame::shortcut_norm>},
      {"ffn", FamilyKernel<&MtpFrame::ffn>},
      {"combine", FamilyKernel<&MtpFrame::combine>},
      {"head", FamilyKernel<&MtpFrame::head>}};
  for (bool full : {false, true})
    mtp_program[full] =
        core::plan::BuildPlan(MtpList(full, c.vision.has_value()), mtp_kernels);
}

std::size_t Session::Impl::Allocate(bool allocate) {
  const std::size_t R = rows_cap, H = c.hidden, S = c.residual.streams;
  const std::size_t context = m.options.context;
  const auto& g = c.gdp;
  const auto& a = c.attention;
  const auto& ix = a.indexer;
  const auto& mo = c.moe;
  const std::size_t channels =
      std::size_t{g.heads} * g.qk_head_dim * (1 + g.householder) +
      std::size_t{g.heads} * g.householder * g.v_head_dim;
  const std::size_t value = std::size_t{g.heads} * g.v_head_dim;
  const std::size_t kv = std::size_t{a.kv_heads} * a.head_dim;
  const std::size_t qrow = std::size_t{a.heads} * a.head_dim;
  const std::size_t pairs = R * mo.experts_per_token;
  bucket_capacity = static_cast<unsigned>(
      std::max({hip::moe::BucketCapacity(pairs, mo.experts, 16),
                hip::moe::BucketCapacity(pairs, mo.experts, 48)}));
  const auto max_k = MaxQ8Input(c, mtp);

  SessionLayout L;
  struct Slot {
    std::size_t offset;
    void** out;
  };
  std::vector<Slot> slots;
  auto add = [&](auto*& ptr, std::size_t bytes) {
    slots.push_back({L.Add(bytes), reinterpret_cast<void**>(&ptr)});
  };
  add(d_start, sizeof(std::uint32_t));
  add(d_tokens, R * sizeof(std::int32_t));
  gdp.assign(c.blocks.size(), {});
  attn.assign(c.blocks.size(), {});
  // Verification records: per recurrent block, row r of a pass holds
  // GdnRollbackRowFloats(r) floats and the convolution history after each
  // proper prefix one row of (kernel - 1) * channels.
  const auto heads = GdpFrame::Heads(c);
  const std::size_t history = (g.conv_kernel - 1) * channels;
  struct RecordSlot {
    std::size_t block, row;
    bool conv;
    std::size_t offset;
  };
  std::vector<RecordSlot> record_slots;
  std::size_t recurrent_blocks = 0;
  for (std::size_t b = 0; b < c.blocks.size(); ++b) {
    if (c.blocks[b].kind.mixer.recurrent) {
      ++recurrent_blocks;
      add(gdp[b].state, value * g.qk_head_dim * sizeof(float));
      add(gdp[b].history, history * sizeof(float));
      for (std::uint32_t r = 0; r < verify_cap; ++r)
        record_slots.push_back({b, r, false,
                                L.Add(hip::recurrent::GdnRollbackRowFloats(
                                          r, g.heads, g.heads, heads) *
                                      sizeof(float))});
      for (std::uint32_t r = 0; r + 1 < verify_cap; ++r)
        record_slots.push_back({b, r, true, L.Add(history * sizeof(float))});
    } else {
      add(attn[b].kv, 2 * std::size_t{m.KvPlaneRows()} * kv * sizeof(__half));
      if (const auto bits = m.options.kvarn_bits) {
        const auto plane = hip::KvarnRecordPlane(
            1, a.kv_heads, bits, hip::KvarnValueOrder::kTokenMajor, bits,
            a.head_dim);
        add(attn[b].records,
            (1 + hip::KvarnReadGroups(m.options.context)) * plane.row_bytes);
      }
      add(attn[b].index, context * ix.head_dim * sizeof(__half));
    }
  }
  const auto f = [&](float*& p, std::size_t n) { add(p, n * sizeof(float)); };
  f(streams, R * S * H);
  f(mixed, R * H);
  f(shortcut, R * H);
  f(mix, R * H);
  f(block_out, R * H);
  f(ffn_out, R * H);
  f(hidden, R * H);
  // A batched pass (ForwardBatch) holds batch_cap sessions' rows. Every
  // session sizes them, as any may lead a batch: at 262144 logits, 8
  // verification rows and 4 sessions 32 MiB of logits a session (a shared
  // batch scratch would save 96 MiB of the 4 sessions' several GB).
  const std::size_t batch_rows =
      std::size_t{batch_cap} * std::max(1U, verify_cap);
  f(logits,
    std::max<std::size_t>(m.options.all_row_logits ? R : 1, batch_rows) *
        c.vocab);
  add(q8_rows, hip::ggml::PackedRowsBytes(R, max_k));
  // The side lane runs decode and verification rows only.
  add(q8_side, hip::ggml::PackedRowsBytes(batch_rows, max_k));
  add(staged, std::max(hip::w8a8::Q8TiledBytes(R, max_k),
                       std::size_t{R} * max_k * sizeof(__half)));
  f(qkv, R * channels);
  f(z, R * value);
  f(ab, R * g.heads * (1 + g.householder));
  f(conv_scratch, R * channels);
  f(qn, R * g.heads * g.qk_head_dim);
  f(kn, R * g.heads * g.householder * g.qk_head_dim);
  f(raw, R * value);
  f(gdn_out, R * value);
  add(gdn_fused, hip::recurrent::GdnFusedStateBytes());
  f(q, R * qrow);
  f(k, R * kv);
  f(v, R * kv);
  f(ctx, R * qrow);
  f(ik, R * ix.head_dim);
  f(xn, R * H);
  f(iq, R * ix.heads * ix.head_dim);
  f(iw, R * ix.heads);
  f(scores, std::size_t{sel_rows} * context);
  add(mask, R * mask_words * sizeof(std::uint32_t));
  f(router, R * mo.experts);
  f(weights, pairs);
  add(ids, pairs * sizeof(std::int32_t));
  f(shared, R * H);
  f(shared_act, R * mo.expert_hidden);
  f(latent, R * mo.latent_dim);
  f(latent_sum, R * mo.latent_dim);
  f(act, pairs * mo.expert_hidden);
  f(expert_out, pairs * mo.latent_dim);
  f(dense_act, R * c.dense_hidden);
  add(tiles, pairs * sizeof(hip::moe::RouteTile));
  add(tile_count, sizeof(std::uint32_t));
  add(half_in, R * mo.latent_dim * sizeof(__half));
  add(act_half, pairs * mo.expert_hidden * sizeof(__half));
  add(down_half, pairs * mo.latent_dim * sizeof(__half));
  add(bounds, (mo.experts + 1) * sizeof(int));
  add(rows_slot, hip::moe::RoutedCompactRows(pairs, mo.experts) * sizeof(int));
  add(rows_token, hip::moe::RoutedCompactRows(pairs, mo.experts) * sizeof(int));
  add(buckets, std::size_t{bucket_capacity} * sizeof(hip::moe::Bucket));
  add(bucket_count, sizeof(unsigned));
  if (verify_cap)
    add(restore_table, std::size_t{verify_cap} * recurrent_blocks *
                           sizeof(hip::recurrent::GdnRestoreLayer));
  if (mtp) {
    const auto& mix = c.mtp->indexer;
    add(mtp_attn.kv, 2 * context * kv * sizeof(__half));
    add(mtp_attn.index, context * mix.head_dim * sizeof(__half));
    add(d_mtp_start, sizeof(std::uint32_t));
    add(d_mtp_tokens, R * sizeof(std::int32_t));
    f(mtp_embedding, R * H);
    f(mtp_previous, R * H);
    f(joined, R * 2 * H);
    f(mtp_x, R * H);
    f(mtp_res, R * H);
    f(mtp_hidden, H);
    f(mtp_logits, c.vocab);
  }
  if (!allocate)
    return L.total;
  arena = Device(L.total);
  auto* base = static_cast<std::byte*>(arena.data());
  for (const auto& s : slots)
    *s.out = base + s.offset;
  // The recurrent batch table (GatedDeltaNetBatch reads it on the device):
  // batch_cap items per recurrent block.
  recurrent_slot.assign(c.blocks.size(), 0);
  std::uint32_t slot = 0;
  for (std::size_t b = 0; b < c.blocks.size(); ++b)
    if (c.blocks[b].kind.mixer.recurrent)
      recurrent_slot[b] = slot++;
  if (batch_cap > 1) {
    Check(host_tables.Allocate(&batch_items,
                               std::size_t{slot} * batch_cap *
                                   sizeof(hip::recurrent::GdnBatchItem),
                               hipHostMallocMapped),
          "recurrent batch table");
    Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&batch_device),
                                  batch_items, 0),
          "recurrent batch device table");
  }
  if (!verify_cap)
    return L.total;
  // Mapped pointer tables of the records (RollbackRows): per recurrent
  // block verify_cap state rows, then verify_cap - 1 history rows.
  const std::size_t table_rows = recurrent_blocks * (2 * verify_cap - 1);
  float** host = nullptr;
  Check(host_tables.Allocate(&host, table_rows * sizeof(float*),
                             hipHostMallocMapped),
        "rollback pointer tables");
  float** device = nullptr;
  Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&device), host, 0),
        "rollback device table");
  for (auto& l : gdp) {
    if (!l.state)
      continue;
    l.records = {host, device, verify_cap};
    host += verify_cap;
    device += verify_cap;
    l.conv_records = {host, device, verify_cap - 1};
    host += verify_cap - 1;
    device += verify_cap - 1;
  }
  for (const auto& r : record_slots) {
    auto& rows = r.conv ? gdp[r.block].conv_records : gdp[r.block].records;
    rows.rows[r.row] = reinterpret_cast<float*>(base + r.offset);
  }
  std::vector<hip::recurrent::GdnRestoreLayer> tables;
  for (std::uint32_t t = 0; t < verify_cap; ++t)
    for (const auto& l : gdp)
      if (l.state)
        tables.push_back(
            {l.state, nullptr, l.records, l.history,
             t + 1 < verify_cap ? l.conv_records.rows[t] : nullptr});
  restore_layers = static_cast<std::uint32_t>(recurrent_blocks);
  Check(
      hipMemcpy(restore_table, tables.data(),
                tables.size() * sizeof(tables.front()), hipMemcpyHostToDevice),
      "restore tables");
  return L.total;
}

void Session::Impl::Reset() {
  last_start = last_rows = mtp_entry = draft_entry = verifying = 0;
  last_tokens.clear();
  Check(hipMemsetAsync(gdn_fused, 0, hip::recurrent::GdnFusedStateBytes(),
                       stream),
        "fused recurrence counters");
  for (const auto& s : gdp)
    if (s.state) {
      const auto& g = c.gdp;
      const std::size_t channels =
          std::size_t{g.heads} * g.qk_head_dim * (1 + g.householder) +
          std::size_t{g.heads} * g.householder * g.v_head_dim;
      Check(hipMemsetAsync(s.state, 0,
                           std::size_t{g.heads} * g.v_head_dim * g.qk_head_dim *
                               sizeof(float),
                           stream),
            "recurrent state reset");
      Check(hipMemsetAsync(s.history, 0,
                           (g.conv_kernel - 1) * channels * sizeof(float),
                           stream),
            "convolution history reset");
    }
  Check(hipStreamSynchronize(stream), "session reset");
}

void Session::Impl::Run(std::span<const std::int32_t> tokens,
                        std::uint32_t position, const PassOutput& out,
                        bool verify, ImageRows images) {
  // The entries the last pass's hidden rows owe end with this pass's first
  // token; the pass then overwrites those rows.
  CatchUp(tokens.front(), images);
  rows = static_cast<std::uint32_t>(tokens.size());
  start = position;
  pass = PassClassOf(rows, position + rows, c.attention.indexer.top_k, verify);
  lanes = {{this, 0, rows, start, pass.sparse, verify}};
  Check(hipMemcpyAsync(d_tokens, tokens.data(), tokens.size_bytes(),
                       hipMemcpyHostToDevice, stream),
        "token upload");
  Check(hipMemcpyAsync(d_start, &start, sizeof(start), hipMemcpyHostToDevice,
                       stream),
        "position upload");
  Trunk t{*this, &out, tokens, images};
  Require(core::plan::ExecutePlan(
              forward[pass.prefill], &t, [this] { return ForkSide(); },
              [this] { return JoinSide(); }),
          "forward pass");
  Check(hipGetLastError(), "forward launch");
  const auto n = out.all_rows ? rows : 1U;
  if (out.logits)
    Check(hipMemcpyAsync(out.logits, logits, std::size_t{n} * c.vocab * 4,
                         hipMemcpyDeviceToHost, stream),
          "logits download");
  if (out.hidden)
    Check(hipMemcpyAsync(out.hidden, hidden + std::size_t{rows - n} * c.hidden,
                         std::size_t{n} * c.hidden * 4, hipMemcpyDeviceToHost,
                         stream),
          "hidden download");
  Check(hipStreamSynchronize(stream), "forward pass");
  last_start = position;
  last_rows = rows;
  last_tokens.assign(tokens.begin(), tokens.end());
  verifying = verify ? rows : 0;
  // A prompt pass stores the MTP cache rows of every entry whose next token
  // it holds: the session owes only its last entry (Session's comment).
  if (mtp && !verify && rows > 1) {
    const auto end = TargetEnd();
    MtpPass(mtp_entry,
            std::span<const std::int32_t>(last_tokens)
                .subspan(mtp_entry + 1 - last_start, end - 1 - mtp_entry),
            HiddenRow(mtp_entry), false, {}, images);
    mtp_entry = draft_entry = end - 1;
  }
}

Session::Session(std::shared_ptr<const DeviceModel> model, hipStream_t stream,
                 RowGuard* guard)
    : model_(std::move(model)),
      stream_(stream),
      guard_(guard),
      impl_(std::make_unique<Impl>(*model_, stream)) {}
Session::~Session() = default;

std::size_t Session::DeviceBytes(const DeviceModel& model) {
  return Impl(model, nullptr, true).Allocate(false);
}

std::uint32_t Session::chunk_rows() const noexcept {
  return impl_->rows_cap;
}

void Session::Forward(std::span<const std::int32_t> tokens,
                      const PassOutput& out, ImageRows images) {
  if (tokens.empty() || tokens.size() > impl_->rows_cap)
    throw std::invalid_argument(
        "Mistral 5: a pass takes one to chunk-rows tokens");
  if (out.all_rows && !model_->options.all_row_logits)
    throw std::invalid_argument(
        "Mistral 5: every row's logits need the all_row_logits load option");
  Pass(tokens, out, false, images);
}

void Session::Pass(std::span<const std::int32_t> tokens, const PassOutput& out,
                   bool verify, ImageRows images) {
  if (impl_->verifying)
    throw std::logic_error("Mistral 5: a verification awaits its commit");
  if (std::size_t{position_} + tokens.size() > model_->options.context)
    throw std::length_error("Mistral 5: the pass runs past the context");
  for (const auto t : tokens)
    if (t < 0 || static_cast<std::uint32_t>(t) >= model_->config.vocab)
      throw std::out_of_range("Mistral 5: token id outside the vocabulary");
  std::size_t image_end = 0;
  for (const auto& image : images) {
    const auto& c = model_->config;
    if (!c.vision || !image.cols || !image.rows || image.first < image_end ||
        image.first > model_->options.context ||
        (std::size_t{image.cols} + 1) * image.rows >
            model_->options.context - image.first ||
        image.features.size() !=
            std::size_t{image.cols} * image.rows * c.hidden)
      throw std::invalid_argument("Mistral 5: invalid image embedding layout");
    image_end = image.first + (std::size_t{image.cols} + 1) * image.rows;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const auto at = position_ + i;
      if (at < image.first)
        continue;
      const auto rel = at - image.first;
      const auto row = rel / (image.cols + 1);
      if (row >= image.rows)
        break;
      const auto id = rel % (image.cols + 1) < image.cols
                          ? c.vision->image_token
                      : row + 1 < image.rows ? c.vision->image_break_token
                                             : c.vision->image_end_token;
      if (static_cast<std::uint32_t>(tokens[i]) != id)
        throw std::invalid_argument(
            "Mistral 5: image embedding and prompt disagree");
    }
  }
  try {
    impl_->Run(tokens, position_, out, verify, images);
  } catch (...) {
    Fail();
    throw;
  }
  if (!verify)
    position_ += static_cast<std::uint32_t>(tokens.size());
}

void Session::Fail() noexcept {
  // Earlier layers may have advanced their state: the session restarts
  // empty rather than continue from a torn pass.
  (void)hipStreamSynchronize(stream_);
  try {
    Reset();
  } catch (const std::exception&) {
    // The pass's own error is the one to report; a session that cannot
    // reset fails its next pass at the frontier check.
    position_ = UINT32_MAX;
  }
}

std::uint32_t Session::verify_rows() const noexcept {
  return impl_->verify_cap;
}
std::uint32_t Session::vocab() const noexcept {
  return model_->config.vocab;
}
std::uint32_t Session::draft_rows() const noexcept {
  return impl_->DraftRows();
}
std::span<const std::int32_t> Session::draft_ids() const noexcept {
  return model_->mtp ? std::span<const std::int32_t>(model_->mtp->draft_ids)
                     : std::span<const std::int32_t>();
}
std::uint32_t Session::room() const noexcept {
  return position_ < model_->options.context
             ? model_->options.context - position_
             : 0;
}
std::uint32_t Session::mtp_position() const noexcept {
  return impl_->mtp_entry;
}

void Session::Advance(std::int32_t token, std::span<float> logits) {
  if (logits.size() != vocab())
    throw std::invalid_argument("Mistral 5: one row of logits");
  const std::int32_t one[]{token};
  Pass(one, {.logits = logits.data()}, false);
}

void Session::Draft(std::int32_t token, std::span<float> logits) {
  if (token < 0 || static_cast<std::uint32_t>(token) >= vocab())
    throw std::out_of_range("Mistral 5: token id outside the vocabulary");
  if (logits.size() != draft_rows())
    throw std::invalid_argument("Mistral 5: one row of MTP logits");
  impl_->Draft(token, logits);
}

void Session::Verify(std::span<const std::int32_t> tokens,
                     std::span<float> rows) {
  if (tokens.size() < 2 || tokens.size() > impl_->verify_cap)
    throw std::invalid_argument(
        "Mistral 5: a verification takes an anchor and 1..draft-tokens "
        "drafts");
  if (rows.size() != tokens.size() * std::size_t{vocab()})
    throw std::invalid_argument(
        "Mistral 5: verification logits take one row per token");
  Pass(tokens, {.all_rows = true, .logits = rows.data()}, true);
}

void Session::Commit(std::uint32_t keep) {
  if (!impl_->verifying)
    throw std::logic_error("Mistral 5: no verification to commit");
  try {
    impl_->Commit(keep);
  } catch (const std::invalid_argument&) {
    throw;
  } catch (...) {
    Fail();
    throw;
  }
  position_ += keep;
}

void Session::ForwardBatch(std::span<const BatchRows> lanes) {
  if (lanes.empty())
    throw std::invalid_argument("Mistral 5: an empty batch");
  if (!lanes.front().session)
    throw std::invalid_argument("Mistral 5: a batch needs a session");
  auto& lead = *lanes.front().session;
  const auto& model = *lead.model_;
  auto& e = *lead.impl_;
  const auto vocab = model.config.vocab;
  if (lanes.size() > e.batch_cap)
    throw std::invalid_argument(
        "Mistral 5: a batch holds more sessions than the load's capacity");
  std::uint32_t total = 0;
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    const auto& l = lanes[i];
    auto* s = l.session;
    if (!s || s->model_.get() != &model)
      throw std::invalid_argument(
          "Mistral 5: a batch lane is not a session of this model");
    for (std::size_t j = 0; j < i; ++j)
      if (lanes[j].session == s)
        throw std::invalid_argument("Mistral 5: a session twice in a batch");
    const auto n = l.tokens.size();
    if (l.verify ? n < 2 || n > s->impl_->verify_cap : n != 1)
      throw std::invalid_argument(
          "Mistral 5: a batch lane takes one decode row or a verification");
    if (l.logits.size() != n * vocab)
      throw std::invalid_argument(
          "Mistral 5: a batch lane takes one row of logits per token");
    if (s->impl_->verifying)
      throw std::logic_error("Mistral 5: a verification awaits its commit");
    if (std::size_t{s->position_} + n > model.options.context)
      throw std::length_error("Mistral 5: the pass runs past the context");
    for (const auto t : l.tokens)
      if (t < 0 || static_cast<std::uint32_t>(t) >= vocab)
        throw std::out_of_range("Mistral 5: token id outside the vocabulary");
    total += static_cast<std::uint32_t>(n);
  }
  if (lanes.size() == 1) {
    const auto& l = lanes.front();
    if (l.verify)
      l.session->Verify(l.tokens, l.logits);
    else
      l.session->Advance(l.tokens.front(), l.logits);
    return;
  }
  const auto fail = [&] {
    for (const auto& l : lanes)
      l.session->Fail();
  };
  // Read by the token upload until the stream syncs, also on failure.
  std::vector<std::int32_t> tokens;
  tokens.reserve(total);
  try {
    // Each session's owed MTP entries end with its first token (Run).
    for (const auto& l : lanes)
      l.session->impl_->CatchUp(l.tokens.front());
    e.lanes.clear();
    bool sparse = false;
    for (const auto& l : lanes) {
      auto& o = *l.session->impl_;
      const auto n = static_cast<std::uint32_t>(l.tokens.size());
      o.start = l.session->position_;
      const auto own = PassClassOf(n, o.start + n,
                                   model.config.attention.indexer.top_k, true);
      e.lanes.push_back({&o, static_cast<std::uint32_t>(tokens.size()), n,
                         o.start, own.sparse, l.verify});
      sparse = sparse || own.sparse;
      tokens.insert(tokens.end(), l.tokens.begin(), l.tokens.end());
      // The pass runs on the lead's stream and writes every lane's state:
      // it waits for work still queued on the lane's own stream.
      if (&o != &e) {
        Check(hipEventRecord(o.batch_ready, o.stream), "batch event");
        Check(hipStreamWaitEvent(e.stream, o.batch_ready, 0), "batch wait");
      }
      Check(hipMemcpyAsync(o.d_start, &o.start, sizeof(o.start),
                           hipMemcpyHostToDevice, e.stream),
            "position upload");
    }
    e.rows = total;
    e.pass = {
        .prefill = false, .sparse = sparse, .sessions = e.lanes.size() > 1};
    Check(hipMemcpyAsync(e.d_tokens, tokens.data(),
                         tokens.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, e.stream),
          "token upload");
    const PassOutput out{.all_rows = true,
                         .logits = lanes.front().logits.data()};
    Session::Impl::Trunk t{e, &out, tokens};
    Require(core::plan::ExecutePlan(
                e.forward[0], &t, [&e] { return e.ForkSide(); },
                [&e] { return e.JoinSide(); }),
            "batched forward pass");
    Check(hipGetLastError(), "batched forward launch");
    const std::size_t hidden = model.config.hidden;
    for (const auto& lane : e.lanes) {
      const auto& l = lanes[&lane - e.lanes.data()];
      Check(hipMemcpyAsync(
                l.logits.data(), e.logits + std::size_t{lane.offset} * vocab,
                l.logits.size_bytes(), hipMemcpyDeviceToHost, e.stream),
            "logits download");
      // MTP drafts read each session's hidden rows from its own scratch.
      if (e.mtp && lane.owner != &e)
        Check(hipMemcpyAsync(lane.owner->hidden,
                             e.hidden + std::size_t{lane.offset} * hidden,
                             std::size_t{lane.rows} * hidden * sizeof(float),
                             hipMemcpyDeviceToDevice, e.stream),
              "hidden rows");
    }
    Check(hipStreamSynchronize(e.stream), "batched forward pass");
  } catch (...) {
    e.lanes.clear();
    fail();
    throw;
  }
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    const auto& l = lanes[i];
    auto& o = *l.session->impl_;
    o.last_start = l.session->position_;
    o.last_rows = static_cast<std::uint32_t>(l.tokens.size());
    o.last_tokens.assign(l.tokens.begin(), l.tokens.end());
    o.verifying = l.verify ? o.last_rows : 0;
    if (!l.verify)
      l.session->position_ += o.last_rows;
  }
  e.lanes.clear();
}

void Session::MtpRewind(std::uint32_t position) {
  auto& i = *impl_;
  if (i.verifying || position < i.last_start || position > i.mtp_entry)
    throw std::logic_error(
        "Mistral 5: MTP rewind past the held target hidden rows");
  if (guard_ && position < i.mtp_entry)
    guard_->BeforeRewind(position_, position);
  i.mtp_entry = position;
}

void Session::Reset() {
  if (guard_)
    guard_->ReleaseRows();
  impl_->Reset();
  position_ = 0;
}

Session::StateSpan Session::RecurrentState(std::uint32_t block) const {
  const auto& i = *impl_;
  if (block >= i.gdp.size() || !i.gdp[block].state)
    throw std::invalid_argument("Mistral 5: not a recurrent block");
  const auto& g = i.c.gdp;
  return {reinterpret_cast<std::byte*>(i.gdp[block].state),
          std::size_t{g.heads} * g.v_head_dim * g.qk_head_dim * sizeof(float)};
}

Session::StateSpan Session::ConvolutionHistory(std::uint32_t block) const {
  const auto& i = *impl_;
  if (block >= i.gdp.size() || !i.gdp[block].state)
    throw std::invalid_argument("Mistral 5: not a recurrent block");
  const auto& g = i.c.gdp;
  const std::size_t channels =
      std::size_t{g.heads} * g.qk_head_dim * (1 + g.householder) +
      std::size_t{g.heads} * g.householder * g.v_head_dim;
  return {reinterpret_cast<std::byte*>(i.gdp[block].history),
          std::size_t{g.conv_kernel - 1} * channels * sizeof(float)};
}

namespace {
Session::AttentionRows RowsOf(const __half* kv, const __half* index,
                              std::size_t kv_row, std::size_t index_row,
                              std::size_t context) {
  auto* key = reinterpret_cast<std::byte*>(const_cast<__half*>(kv));
  return {key, key + context * kv_row * sizeof(__half),
          reinterpret_cast<std::byte*>(const_cast<__half*>(index)),
          kv_row * sizeof(__half), index_row * sizeof(__half)};
}
}  // namespace

Session::AttentionRows Session::Cache(std::uint32_t block) const {
  const auto& i = *impl_;
  if (block >= i.attn.size() || !i.attn[block].kv)
    throw std::invalid_argument("Mistral 5: not an attention block");
  const auto& a = i.c.attention;
  auto rows = RowsOf(i.attn[block].kv, i.attn[block].index,
                     std::size_t{a.kv_heads} * a.head_dim, a.indexer.head_dim,
                     model_->KvPlaneRows());
  rows.records = reinterpret_cast<std::byte*>(i.attn[block].records);
  return rows;
}

Session::AttentionRows Session::MtpCache() const {
  const auto& i = *impl_;
  if (!i.mtp)
    throw std::logic_error("Mistral 5: the session has no MTP module");
  const auto& a = i.c.attention;
  return RowsOf(i.mtp_attn.kv, i.mtp_attn.index,
                std::size_t{a.kv_heads} * a.head_dim, i.c.mtp->indexer.head_dim,
                model_->options.context);
}

Session::OwedEntries Session::Owed() const {
  const auto& i = *impl_;
  if (!i.mtp)
    return {};
  if (i.verifying || i.TargetEnd() != position_ || i.mtp_entry > position_ ||
      i.mtp_entry < i.last_start)
    throw std::logic_error("Mistral 5: no coherent MTP frontier");
  const auto rows = position_ - i.mtp_entry;
  if (!rows)
    return {reinterpret_cast<const std::byte*>(i.hidden), 0, {}};
  return {reinterpret_cast<const std::byte*>(i.HiddenRow(i.mtp_entry)), rows,
          std::span<const std::int32_t>(i.last_tokens)
              .subspan(i.mtp_entry + 1 - i.last_start, rows - 1)};
}

std::byte* Session::OwedHiddenRows(std::uint32_t rows) const {
  const auto& i = *impl_;
  if (!i.mtp || rows > i.rows_cap)
    throw std::invalid_argument("Mistral 5: owed hidden rows past a pass");
  return reinterpret_cast<std::byte*>(i.hidden);
}

bool Session::verifying() const noexcept {
  return impl_->verifying != 0;
}

void Session::RestoreFrontier(std::uint32_t position, std::uint32_t mtp_entry,
                              std::span<const std::int32_t> owed_tokens) {
  auto& i = *impl_;
  const auto owed = position - mtp_entry;
  if (position > model_->options.context || mtp_entry > position ||
      (!i.mtp && (mtp_entry || !owed_tokens.empty())) ||
      (i.mtp && ((position && !owed) || owed > i.verify_cap ||
                 owed_tokens.size() != (owed ? owed - 1 : 0))))
    throw std::invalid_argument("Mistral 5: invalid restored frontier");
  for (const auto t : owed_tokens)
    if (t < 0 || static_cast<std::uint32_t>(t) >= model_->config.vocab)
      throw std::out_of_range("Mistral 5: token id outside the vocabulary");
  if (guard_ && (position < position_ || mtp_entry < i.mtp_entry))
    guard_->BeforeRewind(position, mtp_entry);
  i.verifying = 0;
  i.mtp_start = 0;
  if (i.mtp) {
    // The owed hidden rows sit from row zero: entry j's at j - mtp_entry.
    i.last_start = mtp_entry;
    i.last_rows = owed;
    i.last_tokens.assign(owed ? 1 : 0, 0);
    i.last_tokens.insert(i.last_tokens.end(), owed_tokens.begin(),
                         owed_tokens.end());
    i.mtp_entry = i.draft_entry = mtp_entry;
  } else {
    i.last_start = position;
    i.last_rows = 0;
    i.last_tokens.clear();
    i.mtp_entry = i.draft_entry = 0;
  }
  position_ = position;
}

void WarmUp(const std::shared_ptr<const DeviceModel>& model) {
  hipStream_t stream{};
  Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
        "warm-up stream");
  struct Destroy {
    hipStream_t stream;
    ~Destroy() {
      (void)hipStreamSynchronize(stream);
      hip::LogCleanupError(hipStreamDestroy(stream));
    }
  } destroy{stream};
  Session session(model, stream);
  // Positions 0..1 (prompt), 2 (decode), then 3..4 (verification).
  if (session.room() < 3 || session.chunk_rows() < 2)
    return;
  // Any ids in the vocabulary: only the launches matter.
  const std::int32_t tokens[]{1, 2};
  std::vector<float> logits(session.vocab() * std::size_t{2});
  const std::span<float> row(logits.data(), session.vocab());
  session.Forward(tokens, {.logits = logits.data()});
  session.Advance(tokens[0], row);
  if (session.verify_rows() < 2 || session.room() < 2)
    return;
  session.Draft(tokens[1], row.first(session.draft_rows()));
  session.Verify(tokens, logits);
  session.Commit(1);
}

}  // namespace gufo::models::mistral5::runtime
