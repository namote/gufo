// LoRA adapters of the per-session additive layer (plan/shared/survey/host.md
// section 3.2): device residency of every loaded adapter, a session's device
// words, and the after-matrix hooks (adapt::AfterMatrix): the output head
// (AR head, MTP draft head, draft vocabulary prefix and table columns) and
// the layer matrices of the trunk and the MTP block (LoraAfter,
// LoraAfterExperts) over the rows of a LoraPassScope.

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

#include "src/core/adapt/output_basis.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

namespace lora = kernels::rocm::adapt;

/// Bytes of each stream's delta scratch: its rows ([kMaxSessionLoras x
/// t_rank] floats each) are the rows of one shrink/expand launch pair, so a
/// whole prompt chunk or its routed assignments usually take one pair.
constexpr std::size_t kLoraScratchBytes = std::size_t{8} << 20;
/// Rows of the scratch at least (the largest row map's x_div fits).
constexpr std::uint32_t kLoraMinChunkRows = 64;

static_assert(lora::kMaxSessionLoras == adapt::kMaxSessionLoras);
static_assert(lora::kMaxRank == adapt::kMaxLoraRank);
static_assert(lora::kMaxSpans >= kBatchSessions);

/// Whether any span carries words (the launchers' own test, host side).
bool AnyWords(std::span<const LoraSpan> spans) {
  return std::ranges::any_of(spans, [](const LoraSpan& s) { return s.words; });
}

}  // namespace

struct Executor::LoraDevice {
  std::shared_ptr<const adapt::LoraRegistry> registry;
  /// The device matrices: each matrix some adapter adapts, and each
  /// adapter's slot for each. eh_proj is two device matrices over its A's
  /// column halves (part 1: the embedding rows, part 2: the hidden rows;
  /// B shared); every other matrix is one (part 0).
  std::vector<adapt::MatrixId> matrices;
  std::vector<std::uint8_t> part;
  std::vector<std::vector<std::int32_t>> slot;  ///< [adapter][matrix]
  std::vector<void*> allocations;
  LoraSlot* slots{nullptr};
  /// The delta scratch of the main and the side stream (hooks run on both
  /// in overlapped passes), [t_rows][kMaxSessionLoras * t_rank] each;
  /// t_rank covers every uploaded adapter's rank (lora::LoraTRank).
  float* t{nullptr};
  float* t_side{nullptr};
  std::uint32_t t_rank{lora::kMaxRank};
  std::uint32_t t_rows{kLoraMinChunkRows};
  int head{-1};
  /// Each adapted matrix's layer index (num_layers: the MTP block) and
  /// role, and whether it has a layer hook (the head has its own).
  std::vector<std::uint32_t> layer;
  std::vector<adapt::MatrixRole> role;
  std::vector<bool> hooked;
  /// The adapted matrices each device tensor computes: output columns
  /// [offset, offset + cols) of the tensor are the matrix's rows.
  struct HookPart {
    int matrix;
    std::uint32_t offset;
    std::uint32_t cols;
    /// Call rows per pass row (eh_proj's hidden half: one per HC stream).
    std::uint32_t per_row{1};
  };
  std::unordered_map<const DeviceTensor*, std::vector<HookPart>> hooks;

  LoraDevice() = default;
  LoraDevice(const LoraDevice&) = delete;
  LoraDevice& operator=(const LoraDevice&) = delete;
  ~LoraDevice() {
    for (void* p : allocations)
      if (p != nullptr)
        (void)hipFree(p);
  }
};

bool Executor::UploadLoras(std::shared_ptr<const adapt::LoraRegistry> registry,
                           std::string* error) {
  if (lora_) {
    AssignError(error, "LoRA adapters are already uploaded");
    return false;
  }
  if (!registry || registry->empty())
    return true;
  auto device = std::make_shared<LoraDevice>();
  device->registry = registry;
  using R = adapt::MatrixRole;
  for (const auto* m : registry->AdaptedMatrices()) {
    const bool halves = m->id.role == R::kMtpProj;
    for (std::uint8_t part = halves ? 1 : 0; part <= (halves ? 2 : 0); ++part) {
      device->matrices.push_back(m->id);
      device->part.push_back(part);
    }
  }
  for (std::size_t i = 0; i < device->matrices.size(); ++i)
    if (device->matrices[i] ==
        adapt::MatrixId{adapt::MatrixRole::kOutputHead, adapt::kGlobalLayer})
      device->head = static_cast<int>(i);
  std::vector<LoraSlot> slots;
  const auto adapters = registry->adapters();
  device->slot.assign(adapters.size(),
                      std::vector<std::int32_t>(device->matrices.size(), -1));
  // A and B of every target as F16, one allocation per half.
  const auto upload = [&](const std::vector<float>& values,
                          const std::string& what) -> __half* {
    std::vector<__half> halves(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (!(std::fabs(values[i]) <= 65504.0f)) {
        AssignError(error, what + " exceeds the F16 range");
        return nullptr;
      }
      halves[i] = __float2half(values[i]);
    }
    auto* p = Alloc<__half>(device->allocations, halves.size(), error);
    if (p == nullptr ||
        !Check(hipMemcpy(p, halves.data(), halves.size() * sizeof(__half),
                         hipMemcpyHostToDevice),
               "LoRA upload", error))
      return nullptr;
    return p;
  };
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
  for (std::size_t a = 0; a < adapters.size(); ++a) {
    for (const auto& resolved : adapters[a].targets) {
      const auto& t = *resolved.target;
      const std::string what = adapters[a].name + " " + t.tensor;
      const std::vector<float>* b_values = &t.b;
      std::vector<float> folded;
      if (const auto* w = exl3_experts(resolved.matrix->id)) {
        const std::uint32_t pairs = std::max<std::uint32_t>(t.experts, 1);
        if (w->experts != pairs) {
          AssignError(error, what + ": expert count differs from the bank");
          return false;
        }
        std::vector<std::uint16_t> svh(std::size_t{pairs} * t.out);
        for (std::uint32_t e = 0; e < pairs; ++e) {
          if (w->exl3[e].n != t.out || w->exl3[e].svh == nullptr) {
            AssignError(error, what + ": EXL3 expert output width differs");
            return false;
          }
          if (!Check(hipMemcpy(svh.data() + std::size_t{e} * t.out,
                               w->exl3[e].svh, t.out * sizeof(std::uint16_t),
                               hipMemcpyDeviceToHost),
                     "EXL3 svh download", error))
            return false;
        }
        folded = t.b;
        std::string fold_error;
        if (!adapt::FoldExl3OutputBasis(folded, t.rank, t.out, t.experts, svh,
                                        &fold_error)) {
          AssignError(error, what + ": " + fold_error);
          return false;
        }
        b_values = &folded;
      }
      __half* db = nullptr;
      bool any = false;
      for (std::size_t matrix = 0; matrix < device->matrices.size(); ++matrix) {
        if (!(device->matrices[matrix] == resolved.matrix->id))
          continue;
        any = true;
        const auto part = device->part[matrix];
        // eh_proj halves: A's columns [0, in/2) or [in/2, in).
        std::vector<float> a_part;
        std::uint32_t in = t.in;
        if (part != 0) {
          if (t.experts != 0 || t.in % 2 != 0) {
            AssignError(error, what + ": eh_proj does not split in halves");
            return false;
          }
          in = t.in / 2;
          a_part.reserve(std::size_t{t.rank} * in);
          for (std::uint32_t r = 0; r < t.rank; ++r) {
            const auto row =
                t.a.begin() + static_cast<std::ptrdiff_t>(
                                  std::size_t{r} * t.in + (part == 2 ? in : 0));
            a_part.insert(a_part.end(), row, row + in);
          }
        }
        auto* da = upload(part != 0 ? a_part : t.a, what + " A");
        if (da != nullptr && db == nullptr)
          db = upload(*b_values, what + " B");
        if (da == nullptr || db == nullptr)
          return false;
        device->slot[a][matrix] = static_cast<std::int32_t>(slots.size());
        slots.push_back({da, db, t.rank, in, t.out, t.experts, t.scale});
      }
      if (!any) {
        AssignError(error, "LoRA target outside the adapted matrices");
        return false;
      }
    }
  }
  if (!BindLoraHooks(*device, error))
    return false;
  std::uint32_t max_rank = 0;
  for (const auto& slot : slots)
    max_rank = std::max(max_rank, slot.rank);
  device->t_rank = lora::LoraTRank(max_rank);
  const std::size_t t_floats =
      std::size_t{lora::kMaxSessionLoras} * device->t_rank;
  device->t_rows = static_cast<std::uint32_t>(std::max<std::size_t>(
      kLoraMinChunkRows, kLoraScratchBytes / (t_floats * sizeof(float))));
  device->slots = Alloc<LoraSlot>(device->allocations, slots.size(), error);
  device->t = Alloc<float>(device->allocations,
                           std::size_t{device->t_rows} * t_floats, error);
  device->t_side =
      device->t == nullptr
          ? nullptr
          : Alloc<float>(device->allocations,
                         std::size_t{device->t_rows} * t_floats, error);
  if (device->slots == nullptr || device->t_side == nullptr ||
      !Check(hipMemcpy(device->slots, slots.data(),
                       slots.size() * sizeof(LoraSlot), hipMemcpyHostToDevice),
             "LoRA slot table", error) ||
      !Check(LoadLoraCodeObject(), "LoRA code object", error))
    return false;
  lora_ = std::move(device);
  return true;
}

bool Executor::BindLoraHooks(LoraDevice& device, std::string* error) const {
  const Config& c = config();
  const auto& schema = *device.registry->schema();
  const auto count = device.matrices.size();
  device.layer.assign(count, adapt::kGlobalLayer);
  device.role.assign(count, adapt::MatrixRole::kCount);
  device.hooked.assign(count, false);
  for (std::size_t m = 0; m < count; ++m) {
    device.role[m] = device.matrices[m].role;
    device.layer[m] = device.matrices[m].layer;
  }
  using R = adapt::MatrixRole;
  struct Part {
    R role;
    std::uint32_t offset;
    std::uint32_t cols;
    /// The device matrix part (LoraDevice::part) and call rows per pass row.
    std::uint8_t matrix_part = 0;
    std::uint32_t per_row = 1;
  };
  // The device matrix of (role, il, part); `device` is not yet lora_.
  const auto find = [&](R role, std::uint32_t il, std::uint8_t part) {
    const adapt::MatrixId id{role, static_cast<std::uint16_t>(il)};
    for (std::size_t m = 0; m < count; ++m)
      if (device.matrices[m] == id && device.part[m] == part)
        return static_cast<int>(m);
    return -1;
  };
  // Binds the parts of `w` in layer `il`: each adapted part must be the
  // whole of its matrix (schema out rows, input width, experts; an eh_proj
  // half reads half of its input width).
  const auto bind = [&](const DeviceTensor& w, std::uint32_t il,
                        std::initializer_list<Part> parts) {
    for (const Part& part : parts) {
      const int m = find(part.role, il, part.matrix_part);
      if (m < 0)
        continue;
      const auto* matrix = schema.Find(device.matrices[m]);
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
      device.hooked[m] = true;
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
    const bool head = device.role[m] == R::kOutputHead;
    const bool mtp = device.layer[m] == c.num_layers && !model_->has_mtp();
    if (!head && !mtp && !device.hooked[m]) {
      const auto* matrix = schema.Find(device.matrices[m]);
      AssignError(error, "LoRA target " +
                             (matrix ? matrix->tensor : std::string("?")) +
                             " has no runtime hook");
      return false;
    }
  }
  return true;
}

route::AdaptedRoles Executor::LoraRoles(
    const DeviceLayer& layer) const noexcept {
  const auto& layers = model_->layers();
  std::size_t index = layers.size();
  if (&layer != &model_->mtp()) {
    const std::less<const DeviceLayer*> before;
    if (before(&layer, layers.data()) ||
        !before(&layer, layers.data() + layers.size()))
      return 0;
    index = static_cast<std::size_t>(&layer - layers.data());
  }
  return index < lora_pass_roles_.size() ? lora_pass_roles_[index] : 0;
}

bool Executor::LoraAdapts(const DeviceTensor& w) const noexcept {
  if (!lora_pass_.active)
    return false;
  const auto it = lora_->hooks.find(&w);
  if (it == lora_->hooks.end())
    return false;
  return std::ranges::any_of(it->second, [&](const LoraDevice::HookPart& p) {
    return lora_pass_matrices_[p.matrix];
  });
}

Executor::LoraPassScope::LoraPassScope(const Executor& executor,
                                       std::span<const LoraPassSpan> spans)
    : executor_(executor), saved_(executor.lora_pass_) {
  // Checked before any state changes: a throwing constructor runs no
  // destructor.
  if (spans.size() > kMaxLoraPassSpans)
    throw std::logic_error("LoRA pass exceeds its session spans");
  auto& pass = executor.lora_pass_;
  pass = {};
  saved_roles_.swap(executor.lora_pass_roles_);
  saved_matrices_.swap(executor.lora_pass_matrices_);
  const auto* device = executor.lora_.get();
  if (device == nullptr || device->hooks.empty())
    return;
  const auto count = device->matrices.size();
  auto& roles = executor.lora_pass_roles_;
  auto& matrices = executor.lora_pass_matrices_;
  roles.assign(std::size_t{executor.config().num_layers} + 1, 0);
  matrices.assign(count, false);
  for (std::size_t i = 0; i < spans.size(); ++i) {
    pass.spans[i] = spans[i];
    const Session* session = spans[i].second;
    if (session == nullptr || !session->lora_)
      continue;
    for (std::size_t m = 0; m < count; ++m) {
      if (!device->hooked[m] || m >= session->lora_matrices_.size() ||
          !session->lora_matrices_[m])
        continue;
      matrices[m] = true;
      pass.active = true;
      if (device->layer[m] < roles.size())
        roles[device->layer[m]] |= route::RoleBit(device->role[m]);
    }
  }
  pass.count = static_cast<std::uint32_t>(spans.size());
}

Executor::LoraPassScope::LoraPassScope(const Executor& executor,
                                       const Session& session)
    : LoraPassScope(
          executor,
          std::span<const LoraPassSpan>(std::array<LoraPassSpan, 1>{
              {{std::numeric_limits<std::uint32_t>::max(), &session}}})) {}

Executor::LoraPassScope::~LoraPassScope() {
  executor_.lora_pass_ = saved_;
  executor_.lora_pass_roles_.swap(saved_roles_);
  executor_.lora_pass_matrices_.swap(saved_matrices_);
}

bool Executor::PassLora(int matrix, LoraInput x, std::uint32_t ldx,
                        std::uint32_t rows, std::uint32_t per_row,
                        const LoraColumns& columns, LoraRows row_map,
                        std::string* error, std::uint32_t list_rows) const {
  const auto& pass = lora_pass_;
  if (!pass.active || rows == 0)
    return true;
  if (per_row == 0 || rows % per_row != 0) {
    AssignError(error, "LoRA rows do not cover whole pass rows");
    return false;
  }
  const std::uint32_t x_div = row_map.x_div > 1 ? row_map.x_div : 1;
  const std::uint32_t first = pass.row_offset;
  const std::uint32_t tokens = rows / per_row;
  // A row list (LoraRows::list) reaches any source row from any launch row:
  // spans keep source rows counted from the call's row 0, a leading span
  // without words covers the rows before the group, and x, y and the ids
  // stay at the call's row 0.
  const bool listed = row_map.list != nullptr;
  if (listed && list_rows == 0) {
    AssignError(error, "LoRA row list without its length");
    return false;
  }
  const std::size_t group = listed ? lora::kMaxSpans - 1 : lora::kMaxSpans;
  // Groups of sessions, each over its own rows.
  std::uint32_t start = 0;
  for (std::size_t i = 0; i < pass.count && start < tokens;) {
    const auto k = std::min<std::size_t>(group, pass.count - i);
    std::array<LoraSpan, lora::kMaxSpans> local{};
    std::size_t n = 0;
    if (listed)
      local[n++] = {start * per_row, nullptr};
    std::uint32_t end = start;
    bool words = false;
    for (std::size_t j = 0; j < k; ++j) {
      const auto [abs, session] = pass.spans[i + j];
      const auto rel = abs <= first ? 0U : std::min(abs - first, tokens);
      end = std::max(end, rel);
      const auto* w = session ? LoraWords(*session, matrix) : nullptr;
      words = words || (w != nullptr && rel > start);
      if (listed)
        local[n++] = {std::max(rel, start) * per_row, w};
      else
        local[n++] = {(rel <= start ? 0U : rel - start) * per_row, w};
    }
    if (end > start && words) {
      const auto spans = std::span(local.data(), n);
      if (listed) {
        if (!AfterMatrix(matrix, spans, x, ldx, list_rows,
                         std::span(&columns, 1), error, row_map))
          return false;
      } else {
        const std::uint32_t row = start * per_row;
        LoraColumns col = columns;
        if (col.y_half != nullptr)
          col.y_half += std::size_t{row} * col.ldy;
        else
          col.y += std::size_t{row} * col.ldy;
        LoraRows map = row_map;
        if (map.ids != nullptr)
          map.ids += row;
        if (!AfterMatrix(
                matrix, spans, x.Offset(std::size_t{row / x_div} * ldx), ldx,
                (end - start) * per_row, std::span(&col, 1), error, map))
          return false;
      }
    }
    start = end;
    i += k;
  }
  return true;
}

bool Executor::LoraAfter(const LoraNest& nest, const DeviceTensor& w,
                         const float* x, float* y, std::uint32_t rows,
                         std::string* error, std::uint32_t ldy,
                         std::uint32_t first_col, std::uint32_t cols) const {
  if (!nest.outer || !lora_pass_.active || rows == 0)
    return true;
  const auto it = lora_->hooks.find(&w);
  if (it == lora_->hooks.end())
    return true;
  if (ldy == 0)
    ldy = w.rows;
  if (cols == 0)
    cols = w.rows - first_col;
  for (const auto& part : it->second) {
    if (!lora_pass_matrices_[part.matrix] || part.offset < first_col ||
        part.offset + part.cols > first_col + cols)
      continue;
    const LoraColumns col{y + (part.offset - first_col), ldy, part.cols,
                          nullptr, 0};
    if (!PassLora(part.matrix, LoraInput{x, nullptr}, w.cols, rows,
                  part.per_row, col, {}, error))
      return false;
  }
  return true;
}

bool Executor::LoraAfterExperts(const DeviceTensor& w, const float* x, float* y,
                                std::uint32_t assignments,
                                const std::int32_t* ids, std::uint32_t x_div,
                                std::uint32_t used, std::string* error) const {
  return LoraAfterExperts(
      w, LoraInput{x, nullptr}, LoraColumns{y, w.rows, w.rows, nullptr, 0},
      assignments, LoraRows{ids, x_div, nullptr, nullptr, 0}, used, error);
}

bool Executor::LoraAfterExperts(const DeviceTensor& w, LoraInput x,
                                LoraColumns y, std::uint32_t assignments,
                                LoraRows row_map, std::uint32_t used,
                                std::string* error,
                                std::uint32_t list_rows) const {
  if (!lora_pass_.active || assignments == 0)
    return true;
  const auto it = lora_->hooks.find(&w);
  if (it == lora_->hooks.end())
    return true;
  for (const auto& part : it->second) {
    if (!lora_pass_matrices_[part.matrix])
      continue;
    LoraColumns col = y;
    col.ldy = w.rows;
    col.cols = w.rows;
    if (!PassLora(part.matrix, x, w.cols, assignments, used, col, row_map,
                  error, list_rows))
      return false;
  }
  return true;
}

const adapt::LoraRegistry* Executor::Loras() const noexcept {
  return lora_ ? lora_->registry.get() : nullptr;
}

const LoraWord* Executor::LoraWords(const Session& session,
                                    int matrix) const noexcept {
  if (!lora_ || matrix < 0 || !session.lora_ ||
      static_cast<std::size_t>(matrix) >= session.lora_matrices_.size() ||
      !session.lora_matrices_[matrix])
    return nullptr;
  return session.lora_words_.get() +
         static_cast<std::size_t>(matrix) * lora::kMaxSessionLoras;
}

bool Executor::AfterMatrix(int matrix, std::span<const LoraSpan> spans,
                           const float* x, std::uint32_t ldx,
                           std::uint32_t rows,
                           std::span<const LoraColumns> columns,
                           std::string* error, LoraRows row_map) const {
  return AfterMatrix(matrix, spans, LoraInput{x, nullptr}, ldx, rows, columns,
                     error, row_map);
}

bool Executor::AfterMatrix(int matrix, std::span<const LoraSpan> spans,
                           LoraInput x, std::uint32_t ldx, std::uint32_t rows,
                           std::span<const LoraColumns> columns,
                           std::string* error, LoraRows row_map) const {
  if (!lora_ || matrix < 0 || rows == 0)
    return true;
  if (spans.size() > lora::kMaxSpans) {
    AssignError(error, "LoRA pass exceeds eight sessions");
    return false;
  }
  if (!AnyWords(spans))
    return true;
  // Chunks start at whole x rows of the row map. A row list keeps source
  // rows, x, y and the ids where they are and moves through the list.
  const bool listed = row_map.list != nullptr;
  const std::uint32_t x_div =
      listed ? 1 : (row_map.x_div > 1 ? row_map.x_div : 1);
  if (x_div > lora_->t_rows) {
    AssignError(error, "LoRA row map exceeds the delta scratch");
    return false;
  }
  const std::uint32_t chunk = lora_->t_rows / x_div * x_div;
  const std::uint32_t t_rank = lora_->t_rank;
  // Overlapped passes run hooks on the side stream too: each stream has
  // its own delta rows.
  float* const t = stream_ == side_stream_ ? lora_->t_side : lora_->t;
  std::array<LoraSpan, lora::kMaxSpans> local{};
  for (std::uint32_t first = 0; first < rows; first += chunk) {
    const auto n = std::min(chunk, rows - first);
    LoraRows map = row_map;
    LoraInput in = x;
    if (listed) {
      for (std::size_t i = 0; i < spans.size(); ++i)
        local[i] = spans[i];
      map.list_first += first;
    } else {
      for (std::size_t i = 0; i < spans.size(); ++i) {
        const auto end = spans[i].end_row;
        local[i] = {end <= first ? 0U : std::min(end - first, n),
                    spans[i].words};
      }
      if (map.ids != nullptr)
        map.ids += first;
      in = x.Offset(std::size_t{first / x_div} * ldx);
    }
    const auto part = std::span(local.data(), spans.size());
    if (in.f16 != nullptr)
      LoraShrink(in.f16, ldx, lora_->slots, part, t, n, stream_, map, t_rank);
    else
      LoraShrink(in.f32, ldx, lora_->slots, part, t, n, stream_, map, t_rank);
    for (const auto& col : columns) {
      const std::size_t y_offset = listed ? 0 : std::size_t{first} * col.ldy;
      if (col.y_half != nullptr)
        LoraExpand(col.y_half + y_offset, col.ldy, col.cols, col.map,
                   col.col_base, lora_->slots, part, t, n, stream_, map,
                   t_rank);
      else
        LoraExpand(col.y + y_offset, col.ldy, col.cols, col.map, col.col_base,
                   lora_->slots, part, t, n, stream_, map, t_rank);
    }
  }
  return true;
}

bool Executor::AdaptsHead(const Session& session) const noexcept {
  return lora_ && LoraWords(session, lora_->head) != nullptr;
}

bool Executor::HeadLora(const Session& session, const float* x, float* logits,
                        std::uint32_t rows, std::string* error) const {
  const auto* words = lora_ ? LoraWords(session, lora_->head) : nullptr;
  if (words == nullptr)
    return true;
  const auto vocab = config().vocab_size;
  const LoraSpan span{rows, words};
  const LoraColumns columns{logits, vocab, vocab, nullptr, 0};
  return AfterMatrix(lora_->head, std::span(&span, 1), x, config().hidden_size,
                     rows, std::span(&columns, 1), error);
}

bool Executor::HeadLoraRows(
    std::span<const std::pair<std::uint32_t, const Session*>> spans,
    std::uint32_t first_row, const float* x, float* logits, std::uint32_t rows,
    std::string* error) const {
  if (!lora_ || lora_->head < 0)
    return true;
  const auto hidden = config().hidden_size;
  const auto vocab = config().vocab_size;
  // Groups of at most kMaxSpans sessions, each over its own rows.
  std::uint32_t start = 0;
  for (std::size_t i = 0; i < spans.size() && start < rows;) {
    const auto k = std::min<std::size_t>(lora::kMaxSpans, spans.size() - i);
    std::array<LoraSpan, lora::kMaxSpans> local{};
    std::uint32_t end = start;
    for (std::size_t j = 0; j < k; ++j) {
      const auto abs = spans[i + j].first;
      const auto rel = abs <= first_row ? 0U : std::min(abs - first_row, rows);
      end = std::max(end, rel);
      local[j] = {rel <= start ? 0U : rel - start,
                  LoraWords(*spans[i + j].second, lora_->head)};
    }
    if (end > start) {
      const LoraColumns columns{logits + std::size_t{start} * vocab, vocab,
                                vocab, nullptr, 0};
      if (!AfterMatrix(lora_->head, std::span(local.data(), k),
                       x + std::size_t{start} * hidden, hidden, end - start,
                       std::span(&columns, 1), error))
        return false;
    }
    start = end;
    i += k;
  }
  return true;
}

bool Executor::DraftHeadLora(const Session& session, const float* x,
                             float* logits, std::string* error) const {
  const auto* words = lora_ ? LoraWords(session, lora_->head) : nullptr;
  if (words == nullptr)
    return true;
  const auto prefix = model_->draft_output().rows;
  const auto width = prefix + kMtpDraftExtraRows;
  const LoraSpan span{1, words};
  const std::array<LoraColumns, 2> columns = {
      LoraColumns{logits, width, prefix, nullptr, 0},
      LoraColumns{logits + prefix, width, kMtpDraftExtraRows,
                  session.mtp_.draft_ids, 0}};
  return AfterMatrix(lora_->head, std::span(&span, 1), x, config().hidden_size,
                     1, columns, error);
}

void Session::ConfigureLora(std::shared_ptr<const adapt::SessionLoras> loras) {
  if (loras && loras->empty())
    loras = nullptr;
  const auto* device = owner_->lora_.get();
  if (loras && !device)
    throw std::invalid_argument("no LoRA adapters are loaded");
  if (!loras && !lora_)
    return;
  if (loras && lora_ && loras->identity == lora_->identity)
    return;
  const std::size_t matrices = device ? device->matrices.size() : 0;
  std::vector<bool> mask(matrices, false);
  if (loras) {
    if (loras->entries.size() > lora::kMaxSessionLoras)
      throw std::invalid_argument("too many stacked LoRA adapters");
    std::vector<LoraWord> words(matrices * lora::kMaxSessionLoras,
                                LoraWord{-1, 0.0f});
    for (std::size_t j = 0; j < loras->entries.size(); ++j) {
      const auto& entry = loras->entries[j];
      if (entry.adapter >= device->slot.size())
        throw std::invalid_argument("LoRA adapter is not loaded");
      for (std::size_t m = 0; m < matrices; ++m) {
        const auto slot = device->slot[entry.adapter][m];
        if (slot < 0)
          continue;
        words[m * lora::kMaxSessionLoras + j] = {slot, entry.scale};
        mask[m] = true;
      }
    }
    if (!lora_words_) {
      void* data = nullptr;
      if (hip::AllocateDevice(&data, std::max<std::size_t>(1, words.size()) *
                                         sizeof(LoraWord)) != hipSuccess)
        throw std::runtime_error("LoRA words allocation failed");
      lora_words_.reset(static_cast<LoraWord*>(data),
                        [](LoraWord* p) { (void)hipFree(p); });
    }
    // In place, after every queued pass (as ConfigureAbliteration).
    if (hipMemcpyAsync(lora_words_.get(), words.data(),
                       words.size() * sizeof(LoraWord), hipMemcpyHostToDevice,
                       owner_->stream()) != hipSuccess ||
        hipStreamSynchronize(owner_->stream()) != hipSuccess)
      throw std::runtime_error("LoRA words upload failed");
  }
  const std::vector<bool> previous =
      lora_ ? lora_matrices_ : std::vector<bool>(matrices, false);
  if (mask != previous) {
    // The adapted matrices decide which kernels a pass launches.
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
  lora_ = std::move(loras);
  lora_matrices_ = lora_ ? std::move(mask) : std::vector<bool>{};
}

}  // namespace gufo::models::qwen4exp::rocm
