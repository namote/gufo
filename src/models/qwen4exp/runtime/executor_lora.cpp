// Resident adapter operands and per-session device words for the launch plans.

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

#include "src/core/adapt/output_basis.hpp"
#include "src/core/adapt/projection_terms.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

/// Bytes of each stream's delta scratch: its rows ([stack stride x
/// t_rank] floats each) are the rows of one shrink/expand launch pair, so a
/// whole prompt chunk or its routed assignments usually take one pair.
constexpr std::size_t kLoraScratchBytes = std::size_t{8} << 20;

}  // namespace

struct Executor::LoraDevice {
  LayerPlans plain;
  std::unique_ptr<const adapt::LoraDevice> bank;
  std::vector<void*> allocations;
  float* t{nullptr};
  float* t_side{nullptr};
  adapt::ProjectionTerms head, draft_head;
  std::vector<route::AdaptedRoles> roles;
  adapt::LoraDevice::Workspace workspace[2];
  /// The adapted matrices each device tensor computes: output columns
  /// [offset, offset + cols) of the tensor are the matrix's rows.
  std::unordered_map<const DeviceTensor*, std::vector<TermPart>> hooks;

  LoraDevice() = default;
  LoraDevice(const LoraDevice&) = delete;
  LoraDevice& operator=(const LoraDevice&) = delete;
  ~LoraDevice() {
    for (void* p : allocations)
      if (p != nullptr)
        (void)hipFree(p);
  }
};

std::size_t Executor::LoraWeightBytes() const noexcept {
  return lora_ ? lora_->bank->WeightBytes() : 0;
}

bool Executor::UploadLoras(std::shared_ptr<const adapt::LoraRegistry> registry,
                           std::string* error) {
  if (lora_) {
    AssignError(error, "LoRA adapters are already uploaded");
    return false;
  }
  if (!registry || registry->empty())
    return true;
  auto device = std::make_shared<LoraDevice>();
  using R = adapt::MatrixRole;
  // EXL3 routed experts take their deltas on the raw dots (route
  // kExl3Routed): B folded with each expert's svh and output Hadamard.
  const auto exl3_experts = [&](adapt::MatrixId id) -> const DeviceTensor* {
    if (id.role != R::kExpertGate && id.role != R::kExpertUp &&
        id.role != R::kExpertDown)
      return nullptr;
    const auto& layers = model_->layers();
    const DeviceLayer* l = nullptr;
    if (id.layer < layers.size())
      l = &layers[id.layer];
    else if (id.layer == config().num_layers && model_->has_mtp())
      l = &model_->mtp();
    if (l == nullptr)
      return nullptr;
    const DeviceTensor& w = id.role == R::kExpertGate ? l->ffn_gate_exps
                            : id.role == R::kExpertUp ? l->ffn_up_exps
                                                      : l->ffn_down_exps;
    return w.exl3 != nullptr ? &w : nullptr;
  };
  const auto fold = [&](const adapt::ResolvedTarget& resolved,
                        std::vector<float>&, std::vector<float>& folded,
                        std::string* detail) {
    const auto& t = *resolved.target;
    const auto& what = t.tensor;
    if (const auto* w = exl3_experts(resolved.matrix->id)) {
      const std::uint32_t pairs = std::max<std::uint32_t>(t.experts, 1);
      if (w->experts != pairs) {
        AssignError(detail, what + ": expert count differs from the bank");
        return false;
      }
      std::vector<std::uint16_t> svh(std::size_t{pairs} * t.out);
      for (std::uint32_t e = 0; e < pairs; ++e) {
        if (w->exl3[e].n != t.out || w->exl3[e].svh == nullptr) {
          AssignError(detail, what + ": EXL3 expert output width differs");
          return false;
        }
        if (!Check(
                hipMemcpy(svh.data() + std::size_t{e} * t.out, w->exl3[e].svh,
                          t.out * sizeof(std::uint16_t), hipMemcpyDeviceToHost),
                "EXL3 svh download", detail))
          return false;
      }
      folded = t.b;
      std::string fold_error;
      if (!adapt::FoldExl3OutputBasis(folded, t.rank, t.out, t.experts, svh,
                                      &fold_error)) {
        AssignError(detail, what + ": " + fold_error);
        return false;
      }
    }
    return true;
  };
  device->bank = adapt::LoraDevice::Upload(
      std::move(registry), config().num_layers + 1, kLoraScratchBytes, error,
      fold, R::kMtpProj, hip::AllocateDevice, config().num_experts_used,
      std::max(options_.max_batch, options_.wide_batch));
  if (!device->bank || !BindLoraHooks(*device, error))
    return false;
  device->head.Bind(*device->bank, adapt::kGlobalLayer, {R::kOutputHead});
  device->draft_head.Bind(*device->bank, adapt::kGlobalLayer,
                          {R::kOutputHead, R::kOutputHead});
  device->t =
      Alloc<float>(device->allocations, device->bank->ScratchFloats(), error);
  if (!device->t)
    return false;
  device->t_side =
      Alloc<float>(device->allocations, device->bank->ScratchFloats(), error);
  if (!device->t_side)
    return false;
  for (auto& ws : device->workspace)
    ws = device->bank->MakeWorkspace();
  // The registry changes only at upload. Publish its bindings and every
  // dependent plan together. A failed load restores the preceding plans.
  device->plain = std::move(plans_);
  lora_ = std::move(device);
  try {
    const PrefillPhase decode(false);
    if (!lora_->hooks.empty()) {
      PrepareBatchPlans();
      PrepareAttentionPlans();
      PrepareGdnPlans();
      PrepareMoePlans();
    }
  } catch (const std::exception& ex) {
    plans_ = std::move(lora_->plain);
    lora_.reset();
    AssignError(error, ex.what());
    return false;
  }
  lora_pass_.plans = &lora_->plain;
  return true;
}

bool Executor::BindLoraHooks(LoraDevice& device, std::string* error) const {
  const Config& c = config();
  const auto& schema = *device.bank->registry()->schema();
  const auto count = device.bank->MatrixCount();
  std::vector<bool> hooked(count, false);
  device.roles.resize(c.num_layers + 1);
  using R = adapt::MatrixRole;
  struct Part {
    R role;
    std::uint32_t offset;
    std::uint32_t cols;
    /// The device matrix part (the split input) and call rows per pass row.
    std::uint8_t matrix_part = 0;
    std::uint32_t per_row = 1;
  };
  // Binds the parts of `w` in layer `il`: each adapted part must be the
  // whole of its matrix (schema out rows, input width, experts; an eh_proj
  // half reads half of its input width).
  const auto bind = [&](const DeviceTensor& w, std::uint32_t il,
                        std::initializer_list<Part> parts) {
    for (const Part& part : parts) {
      int m = device.bank->Matrix(part.role, il);
      if (m < 0)
        continue;
      if (part.matrix_part == 2)
        ++m;
      const auto* matrix = schema.Find(device.bank->Id(m));
      const std::uint32_t experts = w.experts > 1 ? w.experts : 0;
      const std::uint32_t in =
          matrix == nullptr
              ? 0
              : (part.matrix_part != 0 ? matrix->in / 2 : matrix->in);
      if (w.empty() || matrix == nullptr || part.cols != matrix->out ||
          part.offset + part.cols > w.rows || w.cols != in ||
          experts != matrix->experts) {
        AssignError(error,
                    "LoRA target " +
                        (matrix ? matrix->tensor
                                : std::string(adapt::RoleName(part.role))) +
                        " has no device tensor of its geometry");
        return false;
      }
      device.hooks[&w].push_back({m, part.offset, part.cols, part.per_row});
      hooked[m] = true;
      device.roles[il] |= route::RoleBit(part.role);
    }
    return true;
  };
  const auto bind_layer = [&](const DeviceLayer& l, std::uint32_t il) {
    const auto whole = [](R role, const DeviceTensor& w) {
      return Part{role, 0, w.rows};
    };
    bool ok = true;
    if (l.linear) {
      const auto channels = c.SsmConvChannels();
      ok =
          (!l.ssm_in.empty()
               ? bind(l.ssm_in, il,
                      {{R::kAttnQkv, 0, channels},
                       {R::kAttnGate, channels, c.SsmValueDim()}})
               : bind(l.ssm_qkv, il, {whole(R::kAttnQkv, l.ssm_qkv)}) &&
                     bind(l.ssm_gate, il, {whole(R::kAttnGate, l.ssm_gate)})) &&
          bind(l.ssm_alpha_beta, il,
               {{R::kSsmAlpha, 0, c.ssm_num_v_heads},
                {R::kSsmBeta, c.ssm_num_v_heads, c.ssm_num_v_heads}}) &&
          bind(l.ssm_out, il, {whole(R::kSsmOut, l.ssm_out)});
    } else {
      const auto q = 2 * c.AttentionQDim();
      const auto kv = c.AttentionKvDim();
      ok = (!l.attn_qkv.empty()
                ? bind(l.attn_qkv, il,
                       {{R::kAttnQ, 0, q},
                        {R::kAttnK, q, kv},
                        {R::kAttnV, q + kv, kv}})
                : bind(l.attn_q, il, {whole(R::kAttnQ, l.attn_q)}) &&
                      bind(l.attn_k, il, {whole(R::kAttnK, l.attn_k)}) &&
                      bind(l.attn_v, il, {whole(R::kAttnV, l.attn_v)})) &&
           bind(l.attn_out, il, {whole(R::kAttnOut, l.attn_out)}) &&
           bind(l.indexer_q, il, {whole(R::kIndexerQ, l.indexer_q)}) &&
           bind(l.indexer_k, il, {whole(R::kIndexerK, l.indexer_k)});
    }
    // The router's last row is the shared expert's gate (not a LoRA target).
    return ok && bind(l.router, il, {{R::kRouter, 0, c.num_experts}}) &&
           bind(l.shexp_gate, il, {whole(R::kSharedGate, l.shexp_gate)}) &&
           bind(l.shexp_up, il, {whole(R::kSharedUp, l.shexp_up)}) &&
           bind(l.shexp_down, il, {whole(R::kSharedDown, l.shexp_down)}) &&
           bind(l.ffn_gate_exps, il,
                {whole(R::kExpertGate, l.ffn_gate_exps)}) &&
           bind(l.ffn_up_exps, il, {whole(R::kExpertUp, l.ffn_up_exps)}) &&
           bind(l.ffn_down_exps, il, {whole(R::kExpertDown, l.ffn_down_exps)});
  };
  const auto& layers = model_->layers();
  for (std::uint32_t il = 0; il < layers.size(); ++il)
    if (!bind_layer(layers[il], il))
      return false;
  if (model_->has_mtp()) {
    const auto& mtp = model_->mtp();
    if (!bind_layer(mtp, c.num_layers))
      return false;
    // eh_proj: the embedding half once per token row, the hidden half once
    // per HC stream row (MtpBody's two DenseBatch calls), B shared.
    const std::uint32_t hidden = c.hidden_size;
    if (!bind(mtp.nextn_fc_embedding, c.num_layers,
              {{R::kMtpProj, 0, hidden, 1, 1}}) ||
        !bind(mtp.nextn_fc_hidden, c.num_layers,
              {{R::kMtpProj, 0, hidden, 2, c.hc_count}}))
      return false;
  }
  // Every adapted matrix runs somewhere: the head through its own hooks,
  // the MTP block's only with an MTP head loaded.
  for (std::size_t m = 0; m < count; ++m) {
    const bool head = device.bank->Id(m).role == R::kOutputHead;
    const bool mtp =
        device.bank->Id(m).layer == c.num_layers && !model_->has_mtp();
    if (!head && !mtp && !hooked[m]) {
      const auto* matrix = schema.Find(device.bank->Id(m));
      AssignError(error, "LoRA target " +
                             (matrix ? matrix->tensor : std::string("?")) +
                             " has no runtime hook");
      return false;
    }
  }
  return true;
}

route::AdaptedRoles Executor::ResidentTerms(
    const DeviceLayer& layer) const noexcept {
  const auto i = LayerIndex(layer);
  return lora_ && i < lora_->roles.size() ? lora_->roles[i] : 0;
}

Executor::TermWeight Executor::BindTermWeight(
    const DeviceTensor& w) const noexcept {
  if (lora_) {
    const auto entry = lora_->hooks.find(&w);
    if (entry != lora_->hooks.end())
      return {entry->second, w.rows, w.cols};
  }
  return {{}, w.rows, w.cols};
}

Executor::LoraPassScope::LoraPassScope(Executor& executor,
                                       std::span<const LoraPassSpan> spans,
                                       bool body)
    : executor_(executor), saved_(executor.lora_pass_) {
  executor.lora_pass_ = {
      spans, 0, body,
      body || !executor.lora_ ? &executor.plans_ : &executor.lora_->plain};
}

Executor::LoraPassScope::LoraPassScope(Executor& executor,
                                       const Session& session)
    : LoraPassScope(executor, {}, session.HasBodyTerms()) {
  single_ = {std::numeric_limits<std::uint32_t>::max(),
             session.lora_words_.get()};
  executor.lora_pass_.spans = std::span(&single_, 1);
}

Executor::LoraPassScope::~LoraPassScope() {
  executor_.lora_pass_ = saved_;
}

bool Executor::PassLora(hipStream_t stream,
                        std::span<const LoraTargetView> targets, LoraInput x,
                        std::uint32_t ldx, std::uint32_t rows,
                        std::uint32_t per_row, LoraRows row_map,
                        std::string* error, std::uint32_t list_rows) const {
  const auto& pass = lora_pass_;
  if (!pass.active || rows == 0)
    return true;
  if (per_row == 0 || rows % per_row != 0) {
    AssignError(error, "LoRA rows do not cover whole pass rows");
    return false;
  }
  const auto first = pass.row_offset;
  if (row_map.list && !list_rows) {
    AssignError(error, "LoRA row list without its length");
    return false;
  }
  const auto lane = stream == side_stream_;
  return lora_->bank->Run(
      lora_->workspace[lane], stream, lane ? lora_->t_side : lora_->t, x, ldx,
      row_map.list ? list_rows : rows, targets, row_map, pass.spans.size(),
      [&](std::size_t i) -> LoraSpan {
        const auto& [absolute, words] = pass.spans[i];
        return {adapt::TermEndRow(absolute, first, rows, per_row), words};
      },
      error);
}

bool Executor::ProjectionTerms(
    hipStream_t stream, std::span<const TermWeight> weights,
    std::initializer_list<float*> outputs, const float* x, std::uint32_t rows,
    std::string* error, LoraRows map, std::uint32_t per_row, std::uint32_t ldy,
    std::uint32_t first_col, std::uint32_t cols) const {
  if (!lora_pass_.active || rows == 0)
    return true;
  auto& targets = lora_->workspace[stream == side_stream_].targets;
  std::size_t n = 0;
  const auto count = std::min(weights.size(), outputs.size());
  std::uint32_t width = 0, repeat = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto& w = weights[i];
    auto* y = outputs.begin()[i];
    if (!y)
      continue;
    for (const auto& part : w.parts) {
      if (part.offset < first_col ||
          part.offset + part.cols > (cols ? first_col + cols : w.rows))
        continue;
      const auto copies = per_row ? per_row : part.per_row;
      if (n && (width != w.cols || repeat != copies)) {
        AssignError(error, "incompatible LoRA projection group");
        return false;
      }
      width = w.cols;
      repeat = copies;
      if (n == targets.size()) {
        AssignError(error, "too many grouped adapter views");
        return false;
      }
      targets[n++] = {part.matrix,
                      {y + (part.offset - first_col), ldy ? ldy : w.rows,
                       part.cols, nullptr, 0}};
    }
  }
  return !n || PassLora(stream, std::span(targets).first(n), {x, nullptr},
                        width, rows, repeat, map, error);
}

bool Executor::ExpertTerms(TermWeight w, const float* x, float* y,
                           std::uint32_t assignments, const std::int32_t* ids,
                           std::uint32_t x_div, std::uint32_t used,
                           std::string* error) const {
  return ExpertTerms(w, LoraInput{x, nullptr},
                     LoraColumns{y, w.rows, w.rows, nullptr, 0}, assignments,
                     LoraRows{ids, x_div, nullptr, nullptr, 0}, used, error);
}

bool Executor::ExpertTerms(TermWeight w, LoraInput x, LoraColumns y,
                           std::uint32_t assignments, LoraRows row_map,
                           std::uint32_t used, std::string* error,
                           std::uint32_t list_rows) const {
  if (!lora_pass_.active || assignments == 0)
    return true;
  for (const auto& part : w.parts) {
    LoraColumns col = y;
    col.ldy = w.rows;
    col.cols = w.rows;
    const LoraTargetView target{part.matrix, col};
    if (!PassLora(stream_, std::span(&target, 1), x, w.cols, assignments, used,
                  row_map, error, list_rows))
      return false;
  }
  return true;
}

const adapt::LoraRegistry* Executor::Loras() const noexcept {
  return lora_ ? lora_->bank->registry().get() : nullptr;
}

bool Executor::HeadLora(const Session& session, const float* x, float* logits,
                        std::uint32_t rows, std::string* error) const {
  const LoraSpan table{rows, session.lora_words_.get()};
  return HeadLoraRows(std::span(&table, 1), 0, x, logits, rows, error);
}
bool Executor::HeadLoraRows(std::span<const LoraSpan> spans,
                            std::uint32_t first, const float* x, float* logits,
                            std::uint32_t rows, std::string* error) const {
  const auto vocab = config().vocab_size;
  const LoraColumns columns{logits, vocab, vocab, nullptr, 0};
  return HeadTerms(spans, first, x, rows, std::span(&columns, 1), error);
}
bool Executor::DraftHeadLora(const Session& session, const float* x,
                             float* logits, std::string* error) const {
  const auto prefix = model_->draft_output().rows,
             width = prefix + kMtpDraftExtraRows;
  const LoraSpan table{1, session.lora_words_.get()};
  const LoraColumns columns[] = {
      {logits, width, prefix, nullptr, 0},
      {logits + prefix, width, kMtpDraftExtraRows, session.mtp_.draft_ids, 0}};
  return HeadTerms(std::span(&table, 1), 0, x, 1,
                   std::span(columns).subspan(!prefix), error);
}
bool Executor::HeadTerms(std::span<const LoraSpan> tables, std::uint32_t first,
                         const float* x, std::uint32_t rows,
                         std::span<const LoraColumns> columns,
                         std::string* error) const {
  if (!lora_)
    return true;
  std::array<adapt::TermOperand, 2> operands{};
  for (std::size_t i = 0; i < columns.size(); ++i)
    operands[i] = {{x, nullptr}, columns[i]};
  const auto& plan = columns.size() == 1 ? lora_->head : lora_->draft_head;
  const bool side = stream_ == side_stream_;
  try {
    plan.Run(lora_->bank.get(), lora_->workspace[side], stream_,
             side ? lora_->t_side : lora_->t, config().hidden_size, rows,
             std::span(operands).first(columns.size()), {}, tables, first);
    return true;
  } catch (const std::exception& ex) {
    AssignError(error, ex.what());
    return false;
  }
}

void Session::ConfigureLora(std::shared_ptr<const adapt::SessionLoras> loras) {
  if (loras && loras->empty())
    loras = nullptr;
  const auto* device = owner_->lora_.get();
  if (loras && !device)
    throw std::invalid_argument("no LoRA adapters are loaded");
  if (!device || (lora_words_ && !loras && !lora_))
    return;
  if (loras && lora_ && loras->identity == lora_->identity)
    return;
  const adapt::SessionLoras none;
  std::vector<bool> mask;
  const auto words = device->bank->Words(loras ? *loras : none, &mask);
  bool body = false, head = false;
  for (std::size_t i = 0; i < mask.size(); ++i) {
    if (mask[i]) {
      const auto id = device->bank->Id(i);
      if (id.role == adapt::MatrixRole::kOutputHead)
        head = true;
      else if (id.layer < owner_->config().num_layers ||
               owner_->model_->has_mtp())
        body = true;
    }
  }
  if (!lora_words_) {
    void* data = nullptr;
    if (hip::AllocateDevice(&data, words.size() * sizeof(LoraWord)) !=
        hipSuccess)
      throw std::runtime_error("LoRA words allocation failed");
    lora_words_.reset(static_cast<LoraWord*>(data),
                      [](LoraWord* p) { (void)hipFree(p); });
  }
  if (hipMemcpyAsync(lora_words_.get(), words.data(),
                     words.size() * sizeof(LoraWord), hipMemcpyHostToDevice,
                     owner_->stream()) != hipSuccess ||
      hipStreamSynchronize(owner_->stream()) != hipSuccess)
    throw std::runtime_error("LoRA words upload failed");
  if (body_terms_ != body) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
  body_terms_ = body;
  head_terms_ = head;
  lora_ = std::move(loras);
}

}  // namespace gufo::models::qwen4exp::rocm
