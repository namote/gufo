#include "src/models/mistral5/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <thread>
#include <tuple>

#include "src/core/cpu_ops.hpp"
#include "src/core/quant/host_convert.hpp"
#include "src/models/mistral5/native_checkpoint.hpp"
#include "src/models/mistral5/weight_map.hpp"

namespace gufo::models::mistral5 {
namespace {

using core::cpu::L2Norm;
using core::cpu::LayerNorm;
using core::cpu::RmsNorm;
using core::cpu::Sigmoid;
using core::cpu::Silu;
using core::cpu::Softplus;
using core::weights::DType;

// Decodes row `r` of a BF16 or F32 matrix, or of packed MXFP4.
void DecodeRow(const Linear& m, std::uint64_t r, cpu::NibbleOrder nibbles,
               float* out) {
  const auto cols = static_cast<std::size_t>(m.cols);
  switch (m.dtype) {
    case DType::kBF16:
      for (std::size_t i = 0; i < cols; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, m.data + (r * cols + i) * 2, 2);
        out[i] = quant::Bf16ToFloat(bits);
      }
      return;
    case DType::kF32:
      std::memcpy(out, m.data + r * cols * 4, cols * 4);
      return;
    case DType::kU8:
      cpu::DecodeMxfp4Row(
          reinterpret_cast<const std::uint8_t*>(m.data) + r * (cols / 2),
          reinterpret_cast<const std::uint8_t*>(m.block_scale) +
              r * (cols / kMxfp4Block),
          cols, nibbles, out);
      return;
    default:
      throw std::logic_error("reference: matrix dtype has no decoder");
  }
}

using Key = std::tuple<Scope, std::uint32_t, Tensor, Part, std::uint32_t>;

// Resolves weight-map entries to mapped bytes.
class Binder {
public:
  Binder(const Config& config, const core::weights::IndexedTensors& tensors,
         const std::vector<core::MappedSafetensors>& shards)
      : tensors_(tensors), shards_(shards) {
    for (auto& spec : WeightMap(config))
      specs_.emplace(
          Key{spec.scope, spec.index, spec.field, spec.part, spec.expert},
          std::move(spec.tensor.name));
  }

  bool Has(Scope scope, std::uint32_t index, Tensor field,
           Part part = Part::kWeight, std::uint32_t expert = 0) const {
    return specs_.contains(Key{scope, index, field, part, expert});
  }

  const core::weights::IndexedTensor& Entry(Scope scope, std::uint32_t index,
                                            Tensor field, Part part,
                                            std::uint32_t expert) const {
    const auto it = specs_.find(Key{scope, index, field, part, expert});
    if (it == specs_.end())
      throw std::logic_error("reference: tensor missing from the weight map");
    return tensors_.tensors.at(it->second);
  }

  const std::byte* Data(const core::weights::IndexedTensor& t) const {
    return shards_[t.file].Payload() + t.begin;
  }

  Linear Matrix(Scope scope, std::uint32_t index, Tensor field,
                std::uint32_t expert = 0) const {
    const auto& t = Entry(scope, index, field, Part::kWeight, expert);
    Linear m{t.dtype, t.shape.at(0), t.shape.at(1), Data(t), nullptr, nullptr};
    if (Has(scope, index, field, Part::kQscale, expert))
      m.qscale = Data(Entry(scope, index, field, Part::kQscale, expert));
    if (Has(scope, index, field, Part::kBlockScale, expert)) {
      m.block_scale =
          Data(Entry(scope, index, field, Part::kBlockScale, expert));
      m.cols *= 2;  // two e2m1 values per byte
    }
    return m;
  }

  // A small tensor decoded to floats (any shape, row-major).
  std::vector<float> Floats(Scope scope, std::uint32_t index, Tensor field,
                            Part part = Part::kWeight) const {
    const auto& t = Entry(scope, index, field, part, 0);
    std::uint64_t count = 1;
    for (const auto d : t.shape)
      count *= d;
    Linear m{t.dtype, 1, count, Data(t), nullptr, nullptr};
    std::vector<float> out(count);
    DecodeRow(m, 0, cpu::NibbleOrder::kLowFirst, out.data());
    return out;
  }

  Connection Connect(std::uint32_t b, bool ffn) const {
    return {
        Floats(Scope::kBlock, b, ffn ? Tensor::kFfnNorm : Tensor::kMixerNorm),
        Floats(Scope::kBlock, b, ffn ? Tensor::kFfnRead : Tensor::kMixerRead),
        Floats(Scope::kBlock, b, ffn ? Tensor::kFfnWrite : Tensor::kMixerWrite),
        Floats(Scope::kBlock, b,
               ffn ? Tensor::kFfnRetention : Tensor::kMixerRetention)};
  }

  GdpWeights Gdp(std::uint32_t b) const {
    const auto s = Scope::kBlock;
    GdpWeights g{
        Matrix(s, b, Tensor::kGdpQ),     Matrix(s, b, Tensor::kGdpK),
        Matrix(s, b, Tensor::kGdpV),     Matrix(s, b, Tensor::kGdpGate),
        Matrix(s, b, Tensor::kGdpDecay), Matrix(s, b, Tensor::kGdpBeta),
        Matrix(s, b, Tensor::kGdpOut),   {},
        Floats(s, b, Tensor::kGdpALog),  Floats(s, b, Tensor::kGdpDtBias),
        Floats(s, b, Tensor::kGdpNorm)};
    for (const auto field :
         {Tensor::kGdpQConv, Tensor::kGdpKConv, Tensor::kGdpVConv}) {
      const auto conv = Floats(s, b, field);
      g.conv.insert(g.conv.end(), conv.begin(), conv.end());
    }
    return g;
  }

  AttentionWeights Attention(Scope s, std::uint32_t i) const {
    return {Matrix(s, i, Tensor::kAttentionQ),
            Matrix(s, i, Tensor::kAttentionK),
            Matrix(s, i, Tensor::kAttentionV),
            Matrix(s, i, Tensor::kAttentionOut),
            Matrix(s, i, Tensor::kIndexerQ),
            Matrix(s, i, Tensor::kIndexerK),
            Matrix(s, i, Tensor::kIndexerHeadWeights),
            Floats(s, i, Tensor::kIndexerQNorm),
            Floats(s, i, Tensor::kIndexerQNorm, Part::kBias),
            Floats(s, i, Tensor::kIndexerKNorm),
            Floats(s, i, Tensor::kIndexerKNorm, Part::kBias)};
  }

  MoeWeights Moe(Scope s, std::uint32_t i, std::uint32_t experts) const {
    MoeWeights m{Floats(s, i, Tensor::kShortcutNorm),
                 Floats(s, i, Tensor::kRouterBias),
                 Floats(s, i, Tensor::kLatentNorm),
                 Matrix(s, i, Tensor::kRouter),
                 Matrix(s, i, Tensor::kLatentDown),
                 Matrix(s, i, Tensor::kLatentUp),
                 Matrix(s, i, Tensor::kSharedUp),
                 Matrix(s, i, Tensor::kSharedDown),
                 {},
                 {}};
    for (std::uint32_t e = 0; e < experts; ++e) {
      m.expert_up.push_back(Matrix(s, i, Tensor::kExpertUp, e));
      m.expert_down.push_back(Matrix(s, i, Tensor::kExpertDown, e));
    }
    return m;
  }

private:
  const core::weights::IndexedTensors& tensors_;
  const std::vector<core::MappedSafetensors>& shards_;
  std::map<Key, std::string> specs_;
};

}  // namespace

bool CheckpointComplete(const std::filesystem::path& directory,
                        std::string* why) {
  const auto tensors = core::weights::IndexedTensors::Read(directory / kIndex);
  std::vector<std::uint64_t> need(tensors.files.size());
  for (const auto& [name, t] : tensors.tensors)
    need[t.file] = std::max(need[t.file], t.end);
  for (std::size_t f = 0; f < tensors.files.size(); ++f) {
    const auto header = core::weights::ReadSafetensorsHeader(tensors.files[f]);
    const auto size = std::filesystem::file_size(tensors.files[f]);
    if (size < header.payload_offset + need[f]) {
      if (why)
        *why = tensors.files[f].filename().string() + " holds " +
               std::to_string(size) + " of " +
               std::to_string(header.payload_offset + need[f]) + " bytes";
      return false;
    }
  }
  return true;
}

std::unique_ptr<ReferenceWeights> ReferenceWeights::Open(
    const std::filesystem::path& directory) {
  const auto checkpoint = NativeCheckpoint::Open(directory);
  std::string why;
  if (!CheckpointComplete(directory, &why))
    throw std::runtime_error("Mistral 5 checkpoint is incomplete: " + why);
  auto w = std::make_unique<ReferenceWeights>();
  w->config = Config::Parse(checkpoint.params());
  const auto tensors = checkpoint.Tensors();
  if (const auto problems = CheckWeights(w->config, tensors); !problems.empty())
    throw std::runtime_error("Mistral 5 checkpoint does not match: " +
                             problems.front());
  for (const auto& file : tensors.files) {
    auto shard = core::MappedSafetensors::Open(file);
    for (const auto& [name, t] : tensors.tensors)
      if (tensors.files[t.file] == file && t.end > shard.reader.payload_size)
        throw std::runtime_error(name + " lies past the payload of " +
                                 file.string());
    w->shards_.push_back(std::move(shard));
  }
  const Binder bind(w->config, tensors, w->shards_);
  const auto& c = w->config;
  w->embedding = bind.Matrix(Scope::kModel, 0, Tensor::kTokenEmbedding);
  w->output = bind.Matrix(Scope::kModel, 0, Tensor::kOutput);
  w->final_norm = bind.Floats(Scope::kModel, 0, Tensor::kFinalNorm);
  w->readout = bind.Floats(Scope::kModel, 0, Tensor::kReadout);
  for (std::uint32_t b = 0; b < c.blocks.size(); ++b) {
    const auto& block = c.blocks[b];
    BlockWeights bw;
    bw.mixer = bind.Connect(b, false);
    if (block.kind.mixer.recurrent)
      bw.gdp = bind.Gdp(b);
    else
      bw.attention = bind.Attention(Scope::kBlock, b);
    if (block.kind.feed != FeedForward::None)
      bw.ffn = bind.Connect(b, true);
    if (block.kind.feed == FeedForward::Dense) {
      bw.dense_up = bind.Matrix(Scope::kBlock, b, Tensor::kDenseUp);
      bw.dense_down = bind.Matrix(Scope::kBlock, b, Tensor::kDenseDown);
    } else if (block.kind.feed == FeedForward::Experts) {
      bw.shortcut_read = bind.Floats(Scope::kBlock, b, Tensor::kShortcutRead);
      bw.moe = bind.Moe(Scope::kBlock, b, c.moe.experts);
    }
    w->blocks.push_back(std::move(bw));
  }
  if (c.mtp) {
    auto m = std::make_unique<MtpWeights>();
    m->input = bind.Matrix(Scope::kMtp, 0, Tensor::kMtpInput);
    m->norm = bind.Floats(Scope::kMtp, 0, Tensor::kMtpNorm);
    m->norm_embedding = bind.Floats(Scope::kMtp, 0, Tensor::kMtpNormEmbedding);
    m->norm_hidden = bind.Floats(Scope::kMtp, 0, Tensor::kMtpNormHidden);
    m->attention_norm = bind.Floats(Scope::kMtp, 0, Tensor::kMixerNorm);
    m->ffn_norm = bind.Floats(Scope::kMtp, 0, Tensor::kFfnNorm);
    m->attention = bind.Attention(Scope::kMtp, 0);
    m->moe = bind.Moe(Scope::kMtp, 0, c.moe.experts);
    w->mtp = std::move(m);
  }
  return w;
}

Reference::Reference(const ReferenceWeights& weights, ReferenceOptions options)
    : w_(weights), c_(weights.config), options_(options) {
  if (options_.threads == 0)
    options_.threads = std::max(1U, std::thread::hardware_concurrency());
  Reset();
}

void Reference::Reset() {
  position_ = 0;
  streams_.assign(std::size_t{c_.residual.streams} * c_.hidden, 0.0F);
  hidden_.assign(c_.hidden, 0.0F);
  const auto& g = c_.gdp;
  const std::size_t channels =
      std::size_t{g.heads} * g.qk_head_dim * (1 + g.householder) +
      std::size_t{g.heads} * g.householder * g.v_head_dim;
  gdp_.assign(c_.blocks.size(), {});
  attention_.assign(c_.blocks.size(), {});
  for (std::size_t b = 0; b < c_.blocks.size(); ++b) {
    if (!c_.blocks[b].kind.mixer.recurrent)
      continue;
    gdp_[b].history.assign((g.conv_kernel - 1) * channels, 0.0F);
    gdp_[b].state.assign(std::size_t{g.heads} * g.v_head_dim * g.qk_head_dim,
                         0.0F);
  }
  mtp_cache_ = {};
}

void Reference::TruncateMtp(std::size_t length) {
  if (!c_.mtp || length > mtp_cache_.positions)
    throw std::out_of_range("TruncateMtp past the MTP cache");
  const std::size_t kv =
      std::size_t{c_.attention.kv_heads} * c_.attention.head_dim;
  mtp_cache_.positions = length;
  mtp_cache_.k.resize(length * kv);
  mtp_cache_.v.resize(length * kv);
  mtp_cache_.index_k.resize(length * c_.mtp->indexer.head_dim);
}

void Reference::MatVec(const Linear& m, std::span<const float> x,
                       std::span<float> y) {
  if (x.size() != m.cols || y.size() != m.rows)
    throw std::logic_error("reference: matrix-vector shape mismatch");
  if (m.dtype != DType::kBF16 && m.dtype != DType::kF32 &&
      !(m.dtype == DType::kU8 && m.block_scale != nullptr))
    throw std::logic_error("reference: matrix dtype has no decoder");
  const bool mx = m.qscale != nullptr;
  const std::size_t block = mx ? c_.quantization->block_in : 0;
  std::vector<float> input(x.begin(), x.end());
  if (mx && options_.mxfp8_activations)
    cpu::QuantizeMxfp8Activations(input, block);
  const auto cols = static_cast<std::size_t>(m.cols);
  // A worker per 2^16 weights at least: thread start-up outweighs smaller
  // shares (the 24-row GDP decay projection runs on one thread).
  const auto workers = static_cast<unsigned>(std::min<std::uint64_t>(
      options_.threads, std::max<std::uint64_t>(1, m.rows * m.cols >> 16)));
  cpu::ParallelFor(m.rows, workers, [&](std::size_t r0, std::size_t r1) {
    std::vector<float> row(cols), scale(mx ? cols / block : 0);
    for (std::size_t r = r0; r < r1; ++r) {
      DecodeRow(m, r, options_.nibbles, row.data());
      if (mx && options_.mxfp8_weights) {
        std::memcpy(scale.data(), m.qscale + r * scale.size() * 4,
                    scale.size() * 4);
        cpu::QuantizeMxfp8Weights(row, scale.data(), block);
      }
      double acc = 0.0;
      for (std::size_t i = 0; i < cols; ++i)
        acc += static_cast<double>(row[i]) * input[i];
      y[r] = static_cast<float>(acc);
    }
  });
}

void Reference::Embed(std::int32_t token, std::span<float> out) {
  if (token < 0 || static_cast<std::uint64_t>(token) >= w_.embedding.rows)
    throw std::out_of_range("token id outside the vocabulary");
  DecodeRow(w_.embedding, static_cast<std::uint64_t>(token), options_.nibbles,
            out.data());
}

void Reference::Read(std::span<const float> logits, std::span<const float> norm,
                     std::span<float> out) {
  cpu::WideRead(streams_, logits, out);
  if (options_.bf16_read_mix)
    cpu::RoundBf16(out);
  RmsNorm(out, norm.data(), c_.norm_eps);
}

void Reference::Write(const Connection& c, std::span<const float> u) {
  cpu::WideWrite(streams_, c.write, c.retention, c_.residual.max_forget, u);
  if (options_.bf16_streams)
    cpu::RoundBf16(streams_);
}

void Reference::Gdp(const GdpWeights& w, GdpState& s, std::span<const float> x,
                    std::span<float> out) {
  const auto& g = c_.gdp;
  const std::size_t heads = g.heads, dk = g.qk_head_dim, dv = g.v_head_dim,
                    n = g.householder, kernel = g.conv_kernel;
  const std::size_t qn = heads * dk, kn = qn * n, vn = heads * n * dv;
  const std::size_t channels = qn + kn + vn;
  std::vector<float> pre(channels), gate(heads * dv), decay(heads),
      beta(heads * n);
  MatVec(w.q, x, std::span(pre).first(qn));
  MatVec(w.k, x, std::span(pre).subspan(qn, kn));
  MatVec(w.v, x, std::span(pre).subspan(qn + kn, vn));
  MatVec(w.gate, x, gate);
  MatVec(w.decay, x, decay);
  MatVec(w.beta, x, beta);

  // Causal depthwise conv: w[c][kernel-1] meets the current token, w[c][i]
  // the input kernel-1-i tokens back; then SiLU.
  std::vector<float> y(channels);
  for (std::size_t ch = 0; ch < channels; ++ch) {
    const float* wc = w.conv.data() + ch * kernel;
    float acc = wc[kernel - 1] * pre[ch];
    for (std::size_t i = 0; i + 1 < kernel; ++i)
      acc += wc[i] * s.history[i * channels + ch];
    y[ch] = Silu(acc);
  }
  if (kernel > 1) {
    std::copy(s.history.begin() + static_cast<std::ptrdiff_t>(channels),
              s.history.end(), s.history.begin());
    std::copy(pre.begin(), pre.end(),
              s.history.end() - static_cast<std::ptrdiff_t>(channels));
  }

  std::vector<float> z(heads * dv), b(n);
  for (std::size_t h = 0; h < heads; ++h) {
    const auto q = std::span(y).subspan(h * dk, dk);
    const auto k = std::span(y).subspan(qn + h * n * dk, n * dk);
    const auto v =
        std::span<const float>(y).subspan(qn + kn + h * n * dv, n * dv);
    L2Norm(q, 1e-6F);
    for (std::size_t j = 0; j < n; ++j)
      L2Norm(k.subspan(j * dk, dk), 1e-6F);
    for (std::size_t j = 0; j < n; ++j)
      b[j] = Sigmoid(beta[h * n + j]);
    const float gh = -std::exp(w.a_log[h]) * Softplus(decay[h] + w.dt_bias[h]);
    const auto o = std::span(z).subspan(h * dv, dv);
    cpu::GdpStep(std::span(s.state).subspan(h * dv * dk, dv * dk), q, k, v, b,
                 gh, o);
    for (std::size_t i = 0; i < dv; ++i)
      o[i] *= Silu(gate[h * dv + i]);
    RmsNorm(o, w.norm.data() + h * dv, c_.norm_eps);
  }
  MatVec(w.out, z, out);
}

void Reference::Attention(const AttentionWeights& w, const Indexer& indexer,
                          AttentionCache& cache, std::span<const float> x,
                          std::span<float> out) {
  const auto& a = c_.attention;
  const std::size_t heads = a.heads, dim = a.head_dim,
                    kv = std::size_t{a.kv_heads} * dim;
  const std::size_t ih = indexer.heads, idim = indexer.head_dim;
  std::vector<float> q(heads * dim), k(kv), v(kv);
  MatVec(w.q, x, q);
  MatVec(w.k, x, k);
  MatVec(w.v, x, v);

  std::vector<float> xn(x.begin(), x.end()), iq(ih * idim), ik(idim), iw(ih);
  LayerNorm(xn, w.index_q_norm.data(), w.index_q_bias.data(), indexer.norm_eps);
  MatVec(w.index_q, xn, iq);
  MatVec(w.index_k, x, ik);
  LayerNorm(ik, w.index_k_norm.data(), w.index_k_bias.data(), indexer.norm_eps);
  MatVec(w.index_weights, x, iw);
  const float weight_scale = 1.0F / std::sqrt(static_cast<float>(idim * ih));
  for (float& value : iw)
    value *= weight_scale;

  if (options_.fp8_kv_cache && indexer.fp8_kv_cache) {
    cpu::QuantizeMxfp8Activations(k, 128);
    cpu::QuantizeMxfp8Activations(v, 128);
  }
  cache.k.insert(cache.k.end(), k.begin(), k.end());
  cache.v.insert(cache.v.end(), v.begin(), v.end());
  cache.index_k.insert(cache.index_k.end(), ik.begin(), ik.end());
  const std::size_t positions = ++cache.positions;

  std::vector<float> scores(positions);
  for (std::size_t p = 0; p < positions; ++p)
    scores[p] = cpu::IndexerScore(
        iq, iw, std::span<const float>(cache.index_k).subspan(p * idim, idim));
  const auto selected = cpu::TopK(scores, indexer.top_k);

  const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
  const std::size_t group = heads / a.kv_heads;
  std::vector<float> o(heads * dim);
  std::vector<double> logit(selected.size());
  for (std::size_t h = 0; h < heads; ++h) {
    const std::size_t g = h / group;
    double top = -INFINITY;
    for (std::size_t i = 0; i < selected.size(); ++i) {
      const float* ks = cache.k.data() + selected[i] * kv + g * dim;
      double dot = 0.0;
      for (std::size_t d = 0; d < dim; ++d)
        dot += static_cast<double>(q[h * dim + d]) * ks[d];
      logit[i] = dot * scale;
      top = std::max(top, logit[i]);
    }
    double sum = 0.0;
    for (auto& l : logit)
      sum += (l = std::exp(l - top));
    for (std::size_t d = 0; d < dim; ++d) {
      double acc = 0.0;
      for (std::size_t i = 0; i < selected.size(); ++i)
        acc += logit[i] * cache.v[selected[i] * kv + g * dim + d];
      o[h * dim + d] = static_cast<float>(acc / sum);
    }
  }
  MatVec(w.out, o, out);
}

void Reference::Mlp(const Linear& up, const Linear& down,
                    std::span<const float> x, std::span<float> out) {
  std::vector<float> hidden(up.rows);
  MatVec(up, x, hidden);
  for (float& h : hidden)
    h = cpu::ClampedSquaredRelu(h, c_.activation_clamp);
  MatVec(down, hidden, out);
}

void Reference::Routed(const MoeWeights& w, std::span<const float> x,
                       std::span<float> out) {
  const auto& m = c_.moe;
  std::vector<float> logits(m.experts);
  MatVec(w.router, x, logits);
  const auto route = cpu::SigmoidRoute(logits, w.router_bias,
                                       m.experts_per_token, m.routed_scale);
  std::vector<float> latent(m.latent_dim), r(m.latent_dim, 0.0F),
      e(m.latent_dim);
  MatVec(w.latent_down, x, latent);
  for (std::size_t i = 0; i < route.experts.size(); ++i) {
    const auto id = route.experts[i];
    Mlp(w.expert_up[id], w.expert_down[id], latent, e);
    for (std::size_t j = 0; j < e.size(); ++j)
      r[j] += route.weights[i] * e[j];
  }
  RmsNorm(r, w.latent_norm.data(), c_.norm_eps);
  MatVec(w.latent_up, r, out);
}

void Reference::Step(std::int32_t token, std::span<float> logits) {
  const std::size_t dim = c_.hidden, streams = c_.residual.streams;
  std::vector<float> e(dim), x(dim), xs(dim), xf(dim), u(dim), u2(dim);
  Embed(token, e);
  for (std::size_t s = 0; s < streams; ++s)
    std::copy(e.begin(), e.end(), streams_.begin() + s * dim);

  for (std::size_t b = 0; b < c_.blocks.size(); ++b) {
    const auto& block = c_.blocks[b];
    const auto& bw = w_.blocks[b];
    Read(bw.mixer.read, bw.mixer.norm, x);
    if (block.kind.feed == FeedForward::Experts)
      Read(bw.shortcut_read, bw.moe.shortcut_norm, xs);
    if (block.kind.mixer.recurrent)
      Gdp(bw.gdp, gdp_[b], x, u);
    else
      Attention(bw.attention, c_.attention.indexer, attention_[b], x, u);
    Write(bw.mixer, u);
    if (block.kind.feed == FeedForward::None)
      continue;
    Read(bw.ffn.read, bw.ffn.norm, xf);
    if (block.kind.feed == FeedForward::Dense) {
      Mlp(bw.dense_up, bw.dense_down, xf, u2);
    } else {
      Routed(bw.moe, xs, u2);
      Mlp(bw.moe.shared_up, bw.moe.shared_down, xf, u);
      for (std::size_t i = 0; i < dim; ++i)
        u2[i] += u[i];
    }
    Write(bw.ffn, u2);
  }
  Read(w_.readout, w_.final_norm, hidden_);
  MatVec(w_.output, hidden_, logits);
  ++position_;
}

void Reference::MtpStep(std::int32_t token, std::span<const float> h_prev,
                        std::span<float> logits, std::span<float> h_out) {
  if (!w_.mtp)
    throw std::logic_error("the checkpoint has no MTP module");
  if (h_prev.size() != c_.hidden || h_out.size() != c_.hidden ||
      logits.size() != c_.vocab)
    throw std::invalid_argument("MtpStep: hidden or logits size mismatch");
  const auto& m = *w_.mtp;
  const std::size_t dim = c_.hidden;
  std::vector<float> joined(2 * dim);
  const auto e = std::span(joined).first(dim);
  const auto hh = std::span(joined).subspan(dim, dim);
  Embed(token, e);
  RmsNorm(e, m.norm_embedding.data(), c_.norm_eps);
  std::copy(h_prev.begin(), h_prev.end(), hh.begin());
  RmsNorm(hh, m.norm_hidden.data(), c_.norm_eps);

  std::vector<float> x(dim), res(dim), t(dim), shared(dim), routed(dim);
  MatVec(m.input, joined, x);
  std::copy(x.begin(), x.end(), t.begin());
  RmsNorm(t, m.attention_norm.data(), c_.norm_eps);
  Attention(m.attention, c_.mtp->indexer, mtp_cache_, t, res);
  for (std::size_t i = 0; i < dim; ++i)
    res[i] += x[i];
  std::copy(res.begin(), res.end(), t.begin());
  RmsNorm(t, m.ffn_norm.data(), c_.norm_eps);
  Mlp(m.moe.shared_up, m.moe.shared_down, t, shared);
  std::copy(x.begin(), x.end(), t.begin());
  RmsNorm(t, m.moe.shortcut_norm.data(), c_.norm_eps);
  Routed(m.moe, t, routed);
  for (std::size_t i = 0; i < dim; ++i)
    h_out[i] = res[i] + routed[i] + shared[i];
  RmsNorm(h_out, m.norm.data(), c_.norm_eps);
  MatVec(w_.output, h_out, logits);
}

}  // namespace gufo::models::mistral5
