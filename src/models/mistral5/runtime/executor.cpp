#include "src/models/mistral5/runtime/executor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "src/core/hip/device_buffer.hpp"
#include "src/core/quant/host_convert.hpp"
#include "src/core/weights/reencode.hpp"
#include "src/families/decoder/residual.hpp"
#include "src/kernels/rocm/activation/squared_relu.hpp"
#include "src/kernels/rocm/attention/selected.hpp"
#include "src/kernels/rocm/elementwise/prefetch_ranges.hpp"
#include "src/kernels/rocm/embedding/lookup_ops.hpp"
#include "src/kernels/rocm/gemm/fp32_projection.hpp"
#include "src/kernels/rocm/gemm/prefill_fp16.hpp"
#include "src/kernels/rocm/ggml/rows.hpp"
#include "src/kernels/rocm/kv/store.hpp"
#include "src/kernels/rocm/moe/group.hpp"
#include "src/kernels/rocm/moe/half.hpp"
#include "src/kernels/rocm/moe/mxfp4.hpp"
#include "src/kernels/rocm/moe/route.hpp"
#include "src/kernels/rocm/norm/projection_ops.hpp"
#include "src/kernels/rocm/recurrent/gdn.hpp"
#include "src/kernels/rocm/residual/wide.hpp"
#include "src/kernels/rocm/w8a8/projection_ops.hpp"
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

class DeviceModel {
public:
  Config config;
  LoadOptions options;
  WideMatrix embedding;
  Q8Matrix head;
  Bytes readout, final_norm;
  std::vector<ResidentBlock> blocks;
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
    std::uint32_t rows = 0, cols = (*parts.begin())->cols;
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
    bytes_ += host.size();
    return {Upload(host.data(), host.size()), rows, cols};
  }
  Q8Matrix Q8(const Linear& m) { return Q8({&m}); }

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

private:
  const Config& c_;
  const LoadOptions& o_;
  std::size_t& bytes_;
  unsigned workers_{};
};

}  // namespace

std::shared_ptr<const DeviceModel> LoadDeviceModel(
    const std::filesystem::path& directory, const LoadOptions& options) {
  const auto checkpoint = CheckpointWeights::Open(directory);
  auto model = std::make_shared<DeviceModel>();
  model->config = checkpoint->config;
  model->options = options;
  const auto& c = model->config;
  if (!model->options.context)
    model->options.context = c.max_positions;
  Require(model->options.context <= c.max_positions,
          "the context capacity exceeds max_position_embeddings");
  Require(options.chunk_rows > 0, "prefill chunk rows must be positive");
  Require(hip::residual::WideReadShape(c.residual.streams, c.hidden) &&
              hip::residual::WideWriteShape(c.residual.streams, c.hidden),
          "the wide residual kernels do not take this stream geometry");
  Encoder enc(c, model->options, model->bytes);
  model->embedding = enc.Wide(checkpoint->embedding);
  model->head = enc.Q8(checkpoint->output);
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
      const auto& a = w.attention;
      r.wq = enc.Q8(a.q);
      r.wk = enc.Q8(a.k);
      r.wv = enc.Q8(a.v);
      r.wo = enc.Q8(a.out);
      r.index_q = enc.Q8(a.index_q);
      r.index_k = enc.Wide(a.index_k);
      r.index_w = enc.Wide(a.index_weights);
      r.index_q_norm = enc.Table(a.index_q_norm);
      r.index_q_bias = enc.Table(a.index_q_bias);
      r.index_k_norm = enc.Table(a.index_k_norm);
      r.index_k_bias = enc.Table(a.index_k_bias);
    }
    if (kind.feed == FeedForward::None)
      continue;
    r.ffn = enc.Connect(w.ffn);
    if (kind.feed == FeedForward::Dense) {
      r.dense_up = enc.Q8(w.dense_up);
      r.dense_down = enc.Q8(w.dense_down);
      continue;
    }
    const auto& m = w.moe;
    r.shortcut_read = enc.Reader(w.shortcut_read);
    r.shortcut_norm = enc.Table(m.shortcut_norm);
    r.router = enc.Wide(m.router);
    r.router_bias = enc.Table(m.router_bias);
    r.latent_norm = enc.Table(m.latent_norm);
    r.latent_down = enc.Q8(m.latent_down);
    r.latent_up = enc.Q8(m.latent_up);
    r.shared_up = enc.Q8(m.shared_up);
    r.shared_down = enc.Q8(m.shared_down);
    r.experts_up = enc.Experts(m.expert_up);
    r.experts_down = enc.Experts(m.expert_down);
  }
  Check(hip::moe::PrepareRouterModule(), "router module");
  Check(hip::moe::PrepareHalfTiles(), "half-input tile module");
  Check(hip::recurrent::PrepareGdnModule(), "recurrent module");
  Check(hip::attention::PrepareSelected(), "selected attention module");
  Check(hip::attention::PrepareSelection(), "indexer selection module");
  Check(hip::ggml::PrepareProjection(), "packed projection module");
  Check(hip::ggml::PrepareRows(), "row packing module");
  return model;
}

const Config& ConfigOf(const DeviceModel& model) {
  return model.config;
}
std::size_t ResidentBytes(const DeviceModel& model) {
  return model.bytes;
}
std::uint32_t ContextOf(const DeviceModel& model) {
  return model.options.context;
}
std::uint32_t ChunkRowsOf(const DeviceModel& model) {
  return model.options.chunk_rows;
}

// ------------------------------------------------------------- session

namespace {

/// Largest input width of a Q8_0 projection: the packed and tiled
/// activation scratch is sized by it.
std::uint32_t MaxQ8Input(const Config& c) {
  return std::max({c.hidden, c.gdp.heads * c.gdp.v_head_dim,
                   c.attention.heads * c.attention.head_dim, c.dense_hidden,
                   c.moe.latent_dim, c.moe.expert_hidden});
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
  };
  struct AttentionState {
    __half *kv{}, *index{};  ///< kv: K rows then V rows
  };
  std::vector<GdpState> gdp;
  std::vector<AttentionState> attn;
  // pass scratch
  float *streams{}, *mixed{}, *shortcut{}, *mix{}, *block_out{}, *ffn_out{},
      *hidden{}, *logits{};
  void *q8_rows{}, *q8_tiled{};
  float *qkv{}, *z{}, *ab{}, *conv_scratch{}, *qn{}, *kn{}, *raw{}, *gdn_out{};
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
  Program forward;
  Program mixer_visit[2], feed_visit[2];
  Program gdp_program[2], attn_program[2][2], moe_program[2], dense_ffn;
  Program projection[2];

  // pass state
  std::uint32_t rows{}, start{};
  PassClass pass{};

  hipStream_t prefetch_stream{};
  hipEvent_t prefetch_ready{};

  /// `measure` only sizes the arena (DeviceBytes): no programs, no device
  /// memory.
  Impl(const DeviceModel& model, hipStream_t s, bool measure = false);
  ~Impl();
  void Build();
  /// The arena's bytes; allocates and binds it unless only measuring.
  std::size_t Allocate(bool allocate = true);
  void Reset();
  void Run(std::span<const std::int32_t> tokens, std::uint32_t position,
           const PassOutput& out);

  // ------------------------------------------------------ projection
  struct Projection {
    Impl& e;
    const Q8Matrix& w;
    const float* x;
    float* out;
    std::uint32_t rows;
    bool pack_rows() {
      Check(hip::ggml::PackRows(x, e.q8_rows, rows, w.cols, e.stream),
            "Q8_1 row packing");
      return true;
    }
    bool vec() {
      const auto run = hip::ggml::ResolvePackedProjection(
          hip::ggml::PackedOp::kProjection, GgmlType::kQ8_0, w.cols);
      Require(run && run(w.w.data(), nullptr, e.q8_rows, out, w.rows, rows,
                         w.cols, e.stream),
              "packed Q8_0 projection");
      return true;
    }
    bool tile() {
      hip::w8a8::QuantizeQ8Tiled(x, e.q8_tiled, rows, w.cols, e.stream);
      return true;
    }
    bool tiled_gemm() {
      Require(hip::w8a8::W8A8Gemm(w.w.data(), e.q8_tiled, out, rows, w.rows,
                                  w.cols, e.stream),
              "W8A8 projection");
      return true;
    }
  };
  void Project(const Q8Matrix& w, const float* x, float* out, std::uint32_t n) {
    Projection p{*this, w, x, out, n};
    Require(core::plan::ExecutePlan(projection[pass.prefill], &p),
            "projection program");
  }
  void ProjectWide(const WideMatrix& w, const float* x, float* out,
                   std::uint32_t n) {
    hip::gemm::ProjectFp32(w.type, w.w.data(), x, out, n, w.rows, w.cols,
                           stream);
  }
  /// Warms the last-level cache with the matrix a decode row reads next,
  /// on a side stream that waits for the pass so far and is never joined
  /// (it only reads). Prompt chunks read each weight once per chunk at
  /// matrix rates and take no prefetch.
  void Prefetch(const Q8Matrix& next) {
    if (pass.prefill)
      return;
    hip::elementwise::PrefetchRanges r;
    r.p[0] = next.w.data();
    r.bytes[0] = next.w.bytes() / 16 * 16;
    r.n = r.bytes[0] ? 1 : 0;
    Check(hipEventRecord(prefetch_ready, stream), "prefetch fork");
    Check(hipStreamWaitEvent(prefetch_stream, prefetch_ready, 0),
          "prefetch fork");
    hip::elementwise::LaunchPrefetchRanges(r, 64, prefetch_stream);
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
  void Write(const ResidentConnection& conn, const float* update) {
    const auto* t = conn.table.As<float>();
    const auto s = c.residual.streams;
    hip::residual::LaunchWideWrite(Streams(), t + s, t + 2 * s, update,
                                   c.hidden, nullptr, 0, rows, stream);
  }

  // ----------------------------------------------------------- trunk
  struct Trunk {
    Impl& e;
    const PassOutput* out;
    std::span<const std::int32_t> tokens;
    void embed() {
      const auto lookup = hip::embedding::ResolveEmbeddingBroadcast(
          e.m.embedding.type, e.c.hidden);
      Require(lookup != nullptr, "embedding lookup");
      lookup(e.m.embedding.w.data(), e.d_tokens, e.streams, e.rows, e.c.hidden,
             e.c.residual.streams, e.stream);
    }
    bool mixer(const BoundLaunch& op) { return e.Visit(op.layer, true); }
    bool feed(const BoundLaunch& op) { return e.Visit(op.layer, false); }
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
      return e.c.blocks[block].kind.feed == FeedForward::Dense ? e.Dense(r)
                                                               : e.Moe(r);
    }
    void write() {
      if (is_mixer)
        e.Write(r.mixer, e.block_out);
      else
        e.Write(r.ffn, e.ffn_out);
    }
  };
  bool Visit(std::uint32_t block, bool is_mixer) {
    const auto& kind = c.blocks[block].kind;
    const bool experts = kind.feed == FeedForward::Experts;
    VisitFrame v{*this, m.blocks[block], block, is_mixer};
    return core::plan::ExecutePlan(
        is_mixer ? mixer_visit[experts] : feed_visit[experts], &v);
  }

  // ------------------------------------------------------------- GDP
  struct GdpFrame {
    Impl& e;
    const ResidentBlock& r;
    GdpState& s;
    void qkv() { e.Project(r.qkv, e.mixed, e.qkv, e.rows); }
    void gate() { e.Project(r.gate, e.mixed, e.z, e.rows); }
    void prefetch() { e.Prefetch(r.gdp_out); }
    bool alpha() {
      return hip::recurrent::GdnAlphaBetaRows(
          {r.alpha.w.data(), AlphaType(r.alpha.type), e.mixed, r.alpha.cols,
           e.ab},
          e.rows, r.alpha.rows, e.stream);
    }
    bool recurrence() {
      const auto& g = e.c.gdp;
      const hip::recurrent::GdnHeads heads(
          g.qk_head_dim, g.v_head_dim, g.householder,
          hip::recurrent::GateActivation::kSilu,
          hip::recurrent::GateOrder::kGateFirst, true, e.c.norm_eps);
      const auto channels = r.qkv.rows;
      return hip::recurrent::GatedDeltaNet(
          e.qkv, channels, e.z, r.gate.rows, e.ab, r.conv.As<float>(),
          r.a.As<float>(), r.dt.As<float>(), r.head_norm.As<float>(), s.history,
          e.conv_scratch, e.qn, e.kn, e.raw, s.state, e.gdn_out, nullptr, {},
          {}, e.rows, g.heads, g.heads, heads, g.conv_kernel, e.pass.prefill,
          false, 1e-6F, e.stream);
    }
    void out() { e.Project(r.gdp_out, e.gdn_out, e.block_out, e.rows); }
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
    GdpFrame f{*this, r, gdp[block]};
    return core::plan::ExecutePlan(gdp_program[pass.prefill], &f);
  }

  // -------------------------------------------------------- attention
  struct AttentionFrame {
    Impl& e;
    const ResidentBlock& r;
    AttentionState& s;
    std::uint32_t KvRow() const {
      return e.c.attention.kv_heads * e.c.attention.head_dim;
    }
    __half* K() const { return s.kv; }
    __half* V() const {
      return s.kv + std::size_t{e.m.options.context} * KvRow();
    }
    void project_q() { e.Project(r.wq, e.mixed, e.q, e.rows); }
    void project_k() { e.Project(r.wk, e.mixed, e.k, e.rows); }
    void project_v() { e.Project(r.wv, e.mixed, e.v, e.rows); }
    void prefetch() { e.Prefetch(r.wo); }
    void store_k() {
      hip::kv::StoreKv(e.k, K(), e.rows, KvRow(), e.d_start, e.stream);
    }
    void store_v() {
      hip::kv::StoreKv(e.v, V(), e.rows, KvRow(), e.d_start, e.stream);
    }
    void index_key() { e.ProjectWide(r.index_k, e.mixed, e.ik, e.rows); }
    void store_index() {
      const auto& ix = e.c.attention.indexer;
      hip::attention::PoolIndexerBlocks(
          e.ik, r.index_k_norm.As<float>(), s.index, nullptr, e.d_start, e.rows,
          e.rows, 1, ix.head_dim, 0, 0.F, ix.norm_eps, 0, e.stream, nullptr, {},
          nullptr, r.index_k_bias.As<float>());
    }
    void index_norm() {
      hip::LaunchLayerNormRows(
          e.mixed, r.index_q_norm.As<float>(), r.index_q_bias.As<float>(), e.xn,
          e.rows, e.c.hidden, e.c.attention.indexer.norm_eps, e.stream);
    }
    void index_query() { e.Project(r.index_q, e.xn, e.iq, e.rows); }
    void index_weights() { e.ProjectWide(r.index_w, e.mixed, e.iw, e.rows); }
    void select() {
      // The selection scores rows * context floats: rows go in groups of
      // the load's selection rows.
      const auto& ix = e.c.attention.indexer;
      const auto launch =
          hip::attention::ResolveSelection(ix.heads, ix.head_dim);
      for (std::uint32_t first = 0; first < e.rows; first += e.sel_rows) {
        const auto n = std::min(e.sel_rows, e.rows - first);
        launch.For(n)(e.iq + std::size_t{first} * ix.heads * ix.head_dim,
                      s.index, e.mask + std::size_t{first} * e.mask_words,
                      e.scores, n, e.d_start, first, ix.heads, ix.head_dim, 1,
                      ix.top_k, e.mask_words, e.m.options.context, e.stream, 0,
                      nullptr, e.iw + std::size_t{first} * ix.heads);
      }
    }
    bool wmma_dense(const BoundLaunch&) {
      const auto& a = e.c.attention;
      const auto run = hip::attention::ResolveWmmaAttention(
          hip::attention::WmmaPrefillKernel(a.heads, a.kv_heads, a.head_dim),
          false, 0);
      return run && run(e.q, nullptr, K(), V(), nullptr, 0, e.ctx, e.rows,
                        e.start, a.heads, a.kv_heads, a.head_dim, 1, e.stream,
                        false, nullptr, nullptr, 0);
    }
    void per_query() {
      const auto& a = e.c.attention;
      hip::attention::Attention(e.q, K(), V(), e.pass.sparse ? e.mask : nullptr,
                                e.pass.sparse ? e.mask_words : 0, e.ctx,
                                nullptr, 1, e.rows, e.d_start, a.heads,
                                a.kv_heads, a.head_dim, 1, e.stream);
    }
    void output() { e.Project(r.wo, e.ctx, e.block_out, e.rows); }
  };
  bool Attend(const ResidentBlock& r, std::uint32_t block) {
    AttentionFrame f{*this, r, attn[block]};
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
  };
  bool Dense(const ResidentBlock& r) {
    DenseFrame f{*this, r};
    return core::plan::ExecutePlan(dense_ffn, &f);
  }

  // -------------------------------------------------------------- MoE
  struct MoeFrame {
    Impl& e;
    const ResidentBlock& r;
    std::uint32_t Pairs() const { return e.rows * e.c.moe.experts_per_token; }
    void router() { e.ProjectWide(r.router, e.shortcut, e.router, e.rows); }
    void topk() {
      const auto& mo = e.c.moe;
      hip::moe::RouterTopK(e.router, mo.experts, e.ids, e.weights, e.rows,
                           mo.experts, mo.experts_per_token, e.stream,
                           {hip::moe::RouterScore::kSigmoid,
                            r.router_bias.As<float>(), true, mo.routed_scale});
    }
    void shared_up() {
      e.Project(r.shared_up, e.mix, e.shared_act, e.rows);
      hip::activation::ClampedSquaredReluRows(
          e.shared_act, e.shared_act, nullptr, e.rows, r.shared_up.rows,
          r.shared_up.rows, e.c.activation_clamp, e.stream);
    }
    void shared_down() {
      e.Project(r.shared_down, e.shared_act, e.shared, e.rows);
    }
    void latent_down() {
      e.Project(r.latent_down, e.shortcut, e.latent, e.rows);
    }
    // decode: MXFP4 tile GEMV over route tiles
    void route_tiles() {
      Check(hip::moe::BuildRouteTiles(e.ids, Pairs(), e.tiles, e.tile_count,
                                      e.c.moe.experts, 8, e.stream),
            "route tiles");
    }
    hip::moe::Mxfp4Tiles Tiles() const {
      return {e.tiles, e.tile_count, Pairs(), 8};
    }
    bool ungated_up() {
      const auto& b = r.experts_up;
      return hip::moe::RoutedMxfp4Tiles(
          b.w.data(), e.latent, b.cols, e.c.moe.experts_per_token, Tiles(),
          e.act, b.rows, b.rows, b.cols, b.experts, e.c.activation_clamp,
          e.stream);
    }
    bool ungated_down() {
      const auto& b = r.experts_down;
      return hip::moe::RoutedMxfp4Tiles(b.w.data(), e.act, b.cols, 1, Tiles(),
                                        e.expert_out, b.rows, b.rows, b.cols,
                                        b.experts, 0.F, e.stream);
    }
    void epilogue_vec() {
      hip::moe::MoeEpilogue(e.expert_out, e.weights, nullptr, nullptr, 0,
                            e.latent_sum, e.rows, e.c.moe.experts_per_token,
                            e.c.moe.latent_dim, e.stream);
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
                                   e.stream, nullptr, nullptr, 0, false,
                                   e.c.moe.experts_per_token, e.rows_token),
            "expert buckets");
    }
    void half_input() {
      hip::LaunchFloatToFp16(e.latent, e.half_in,
                             std::size_t{e.rows} * e.c.moe.latent_dim,
                             e.stream);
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
          e.act_half, b.rows, b.cols, e.stream);
    }
    bool wmma_down() {
      const auto& b = r.experts_down;
      return hip::moe::ProjectHalfTiles(
          GgmlType::kMXFP4, b.w.data(), nullptr, e.act_half, Map(e.rows_slot),
          {}, nullptr, e.down_half, b.rows, b.cols, e.stream);
    }
    void epilogue_half() {
      hip::moe::MoeEpilogueVec4F16(
          e.down_half, e.weights, nullptr, nullptr, 0, e.latent_sum, e.rows,
          e.c.moe.experts_per_token, e.c.moe.latent_dim, e.stream);
    }
    void latent_norm() {
      hip::LaunchBatchedRMSNorm(e.latent_sum, r.latent_norm.As<float>(),
                                e.latent_sum, nullptr, e.rows,
                                e.c.moe.latent_dim, e.c.norm_eps, e.stream);
    }
    void latent_up() {
      e.Project(r.latent_up, e.latent_sum, e.ffn_out, e.rows);
      hip::LaunchBatchedResidualAdd(e.ffn_out, e.shared, e.ffn_out, e.rows,
                                    e.c.hidden, e.stream);
    }
  };
  bool Moe(const ResidentBlock& r) {
    MoeFrame f{*this, r};
    return core::plan::ExecutePlan(moe_program[pass.prefill], &f);
  }
};

Session::Impl::Impl(const DeviceModel& model, hipStream_t s, bool measure)
    : m(model), c(model.config), stream(s) {
  rows_cap = m.options.chunk_rows;
  sel_rows = SelectionRows(m.options);
  mask_words = MaskWords(m.options.context);
  if (measure)
    return;
  Check(hipStreamCreateWithFlags(&prefetch_stream, hipStreamNonBlocking),
        "prefetch stream");
  Check(hipEventCreateWithFlags(&prefetch_ready, hipEventDisableTiming),
        "prefetch event");
  Build();
  Allocate();
  Reset();
}

Session::Impl::~Impl() {
  if (prefetch_ready)
    (void)hipEventDestroy(prefetch_ready);
  if (prefetch_stream)
    (void)hipStreamDestroy(prefetch_stream);
}

void Session::Impl::Build() {
  using I = Impl;
  forward = core::plan::BuildPlan(ForwardList(c),
                                  {{"embed", FamilyKernel<&Trunk::embed>},
                                   {"recurrent", FamilyKernel<&Trunk::mixer>},
                                   {"attention", FamilyKernel<&Trunk::mixer>},
                                   {"feed forward", FamilyKernel<&Trunk::feed>},
                                   {"readout", FamilyKernel<&Trunk::readout>},
                                   {"head", FamilyKernel<&Trunk::head>}});
  const core::plan::KernelTable visit{
      {"read", FamilyKernel<&I::VisitFrame::read>},
      {"shortcut", FamilyKernel<&I::VisitFrame::shortcut>},
      {"mixer", FamilyKernel<&I::VisitFrame::mixer>},
      {"ffn", FamilyKernel<&I::VisitFrame::ffn>},
      {"write", FamilyKernel<&I::VisitFrame::write>}};
  const core::plan::KernelTable gdp_kernels{
      {"qkv", FamilyKernel<&GdpFrame::qkv>},
      {"gate", FamilyKernel<&GdpFrame::gate>},
      {"prefetch", FamilyKernel<&GdpFrame::prefetch>},
      {"alpha", FamilyKernel<&GdpFrame::alpha>},
      {"recurrence", FamilyKernel<&GdpFrame::recurrence>},
      {"out", FamilyKernel<&GdpFrame::out>}};
  using A = AttentionFrame;
  const core::plan::KernelTable attention_kernels{
      {"project_q", FamilyKernel<&A::project_q>},
      {"project_k", FamilyKernel<&A::project_k>},
      {"project_v", FamilyKernel<&A::project_v>},
      {"prefetch", FamilyKernel<&A::prefetch>},
      {"store_k", FamilyKernel<&A::store_k>},
      {"store_v", FamilyKernel<&A::store_v>},
      {"index_key", FamilyKernel<&A::index_key>},
      {"store_index", FamilyKernel<&A::store_index>},
      {"index_norm", FamilyKernel<&A::index_norm>},
      {"index_query", FamilyKernel<&A::index_query>},
      {"index_weights", FamilyKernel<&A::index_weights>},
      {"select", FamilyKernel<&A::select>},
      {"wmma_dense", FamilyKernel<&A::wmma_dense>},
      {kPerQuery, FamilyKernel<&A::per_query>},
      {"output", FamilyKernel<&A::output>}};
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
      {"latent_up", FamilyKernel<&M::latent_up>}};
  const core::plan::KernelTable dense_kernels{
      {"up", FamilyKernel<&DenseFrame::up>},
      {"down", FamilyKernel<&DenseFrame::down>}};
  using P = Projection;
  const core::plan::KernelTable projection_kernels{
      {"pack_rows", FamilyKernel<&P::pack_rows>},
      {"vec", FamilyKernel<&P::vec>},
      {"tile", FamilyKernel<&P::tile>},
      {"tiled_gemm", FamilyKernel<&P::tiled_gemm>}};
  for (bool expert : {false, true}) {
    mixer_visit[expert] = core::plan::BuildPlan(MixerVisitList(expert), visit);
    feed_visit[expert] = core::plan::BuildPlan(FeedVisitList(expert), visit);
  }
  for (bool prefill : {false, true}) {
    const PassClass p{prefill, false};
    gdp_program[prefill] = GdpProgram(c, p, gdp_kernels);
    moe_program[prefill] = MoeProgram(p, moe_kernels);
    projection[prefill] = decoder::BuildDensePlan(
        decoder::SelectDense(kQ8Projection, DenseKey(p)), projection_kernels);
    for (bool sparse : {false, true})
      attn_program[prefill][sparse] =
          AttentionProgram(c, {prefill, sparse}, attention_kernels);
  }
  dense_ffn = DenseFfnProgram(dense_kernels);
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
  const auto max_k = MaxQ8Input(c);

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
  for (std::size_t b = 0; b < c.blocks.size(); ++b) {
    if (c.blocks[b].kind.mixer.recurrent) {
      add(gdp[b].state, value * g.qk_head_dim * sizeof(float));
      add(gdp[b].history, (g.conv_kernel - 1) * channels * sizeof(float));
    } else {
      add(attn[b].kv, 2 * context * kv * sizeof(__half));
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
  f(logits, (m.options.all_row_logits ? R : 1) * c.vocab);
  add(q8_rows, hip::ggml::PackedRowsBytes(R, max_k));
  add(q8_tiled, hip::w8a8::Q8TiledBytes(R, max_k));
  f(qkv, R * channels);
  f(z, R * value);
  f(ab, R * g.heads * (1 + g.householder));
  f(conv_scratch, R * channels);
  f(qn, R * g.heads * g.qk_head_dim);
  f(kn, R * g.heads * g.householder * g.qk_head_dim);
  f(raw, R * value);
  f(gdn_out, R * value);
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
  if (!allocate)
    return L.total;
  arena = Device(L.total);
  for (const auto& s : slots)
    *s.out = static_cast<std::byte*>(arena.data()) + s.offset;
  return L.total;
}

void Session::Impl::Reset() {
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
                        std::uint32_t position, const PassOutput& out) {
  rows = static_cast<std::uint32_t>(tokens.size());
  start = position;
  // A query at position p sees p + 1 positions; the pass is sparse when
  // its last query sees more than the indexer keeps.
  const auto end = position + rows;
  pass = {rows > 1,
          hip::attention::SparseSelection(end, c.attention.indexer.top_k)};
  Check(hipMemcpyAsync(d_tokens, tokens.data(), tokens.size_bytes(),
                       hipMemcpyHostToDevice, stream),
        "token upload");
  Check(hipMemcpyAsync(d_start, &start, sizeof(start), hipMemcpyHostToDevice,
                       stream),
        "position upload");
  Trunk t{*this, &out, tokens};
  Require(core::plan::ExecutePlan(forward, &t), "forward pass");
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
}

Session::Session(std::shared_ptr<const DeviceModel> model, hipStream_t stream)
    : model_(std::move(model)),
      stream_(stream),
      impl_(std::make_unique<Impl>(*model_, stream)) {}
Session::~Session() = default;

std::size_t Session::DeviceBytes(const DeviceModel& model) {
  return Impl(model, nullptr, true).Allocate(false);
}

std::uint32_t Session::chunk_rows() const noexcept {
  return impl_->rows_cap;
}

void Session::Forward(std::span<const std::int32_t> tokens,
                      const PassOutput& out) {
  if (tokens.empty() || tokens.size() > impl_->rows_cap)
    throw std::invalid_argument(
        "Mistral 5: a pass takes one to chunk-rows tokens");
  if (out.all_rows && !model_->options.all_row_logits)
    throw std::invalid_argument(
        "Mistral 5: every row's logits need the all_row_logits load option");
  if (std::size_t{position_} + tokens.size() > model_->options.context)
    throw std::length_error("Mistral 5: the pass runs past the context");
  for (const auto t : tokens)
    if (t < 0 || static_cast<std::uint32_t>(t) >= model_->config.vocab)
      throw std::out_of_range("Mistral 5: token id outside the vocabulary");
  try {
    impl_->Run(tokens, position_, out);
  } catch (...) {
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
    throw;
  }
  position_ += static_cast<std::uint32_t>(tokens.size());
}

void Session::Reset() {
  impl_->Reset();
  position_ = 0;
}

}  // namespace gufo::models::mistral5::runtime
