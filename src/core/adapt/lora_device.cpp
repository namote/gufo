#include "src/core/adapt/lora_device.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "src/core/hip/weight_upload.hpp"

namespace gufo::adapt {
namespace {
namespace lora = kernels::rocm::adapt;

std::size_t Index(MatrixRole role, std::uint32_t layer) {
  const std::size_t row = layer == kGlobalLayer ? 0 : std::size_t{layer} + 1;
  return row * static_cast<std::size_t>(MatrixRole::kCount) +
         static_cast<std::size_t>(role);
}
bool Fail(std::string* error, const std::string& message) {
  if (error)
    *error = message;
  return false;
}
}  // namespace

std::unique_ptr<const LoraDevice> LoraDevice::Upload(
    std::shared_ptr<const LoraRegistry> registry, std::uint32_t layers,
    std::size_t scratch_bytes, std::string* error, const Fold& fold,
    MatrixRole split_input, Allocate allocate, std::uint32_t experts_per_token,
    std::size_t pass_spans) {
  if (!registry || registry->empty())
    return nullptr;
  std::unique_ptr<LoraDevice> device(new LoraDevice);
  int ordinal = 0;
  hipDeviceProp_t properties{};
  if (hipGetDevice(&ordinal) != hipSuccess ||
      hipGetDeviceProperties(&properties, ordinal) != hipSuccess ||
      properties.multiProcessorCount <= 0) {
    Fail(error, "LoRA device compute-unit query failed");
    return nullptr;
  }
  device->compute_units_ = properties.multiProcessorCount;
  device->registry_ = registry;
  device->index_.assign(
      (std::size_t{layers} + 1) * static_cast<std::size_t>(MatrixRole::kCount),
      -1);
  for (const auto* m : registry->AdaptedMatrices()) {
    if (!m->adaptable ||
        (m->id.layer != kGlobalLayer && m->id.layer >= layers)) {
      Fail(error, "LoRA target " + m->tensor + " has no runtime hook");
      return nullptr;
    }
    device->index_[Index(m->id.role, m->id.layer)] =
        static_cast<int>(device->MatrixCount());
    device->matrices_.push_back(m);
    if (m->id.role == split_input)
      device->matrices_.push_back(m);
  }
  const auto upload = [&](const void* src, std::size_t bytes,
                          const std::string& what) -> void* {
    void* p = nullptr;
    if (allocate(&p, bytes) != hipSuccess) {
      Fail(error, what + ": LoRA allocation failed");
      return nullptr;
    }
    device->allocations_.push_back(core::hip::DeviceBuffer<>::Adopt(p, bytes));
    device->capacities_.weights.Add(bytes);
    if (hip::WeightUpload::CopyHost(p, src, bytes) != hipSuccess) {
      Fail(error, what + ": LoRA upload failed");
      return nullptr;
    }
    return p;
  };
  const auto upload_half = [&](std::span<const float> src,
                               const std::string& what) {
    std::vector<__half> halves;
    halves.reserve(src.size());
    for (float v : src) {
      if (!(std::fabs(v) <= 65504.0f)) {
        Fail(error, what + " exceeds the F16 range");
        return static_cast<__half*>(nullptr);
      }
      halves.push_back(__float2half(v));
    }
    return static_cast<__half*>(
        upload(halves.data(), halves.size() * sizeof(__half), what));
  };
  const auto adapters = registry->adapters();
  device->slot_.assign(adapters.size(),
                       std::vector<std::int32_t>(device->MatrixCount(), -1));
  std::vector<Slot> slots;
  std::uint32_t rank = 0;
  for (std::size_t a = 0; a < adapters.size(); ++a) {
    for (const auto& resolved : adapters[a].targets) {
      const auto& t = *resolved.target;
      const auto id = resolved.matrix->id;
      const int matrix = device->Matrix(id.role, id.layer);
      const std::string what = adapters[a].name + " " + t.tensor;
      std::vector<float> folded_a, folded_b;
      if (fold && !fold(resolved, folded_a, folded_b, error))
        return nullptr;
      const auto& values = folded_a.empty() ? t.a : folded_a;
      const auto* db =
          upload_half(folded_b.empty() ? t.b : folded_b, what + " B");
      if (!db)
        return nullptr;
      const unsigned parts = id.role == split_input ? 2 : 1;
      if (parts > 1 && (t.in % parts || t.experts)) {
        Fail(error, what + ": cannot split input columns");
        return nullptr;
      }
      const auto in = t.in / parts;
      for (unsigned part = 0; part < parts; ++part) {
        std::span<const float> src = values;
        std::vector<float> sliced;
        if (parts > 1) {
          sliced.reserve(std::size_t{t.rank} * in);
          for (unsigned r = 0; r < t.rank; ++r) {
            auto row = values.data() + std::size_t{r} * t.in + part * in;
            sliced.insert(sliced.end(), row, row + in);
          }
          src = sliced;
        }
        auto* da = upload_half(src, what + " A");
        if (!da)
          return nullptr;
        device->slot_[a][matrix + part] =
            static_cast<std::int32_t>(slots.size());
        slots.push_back({da, db, t.rank, in, t.out, t.experts, t.scale});
      }
      rank = std::max(rank, t.rank);
    }
  }
  device->slots_ = static_cast<const Slot*>(
      upload(slots.data(), slots.size() * sizeof(Slot), "LoRA slots"));
  if (!device->slots_)
    return nullptr;
  if (adapters.size() > static_cast<std::size_t>(properties.maxGridSize[1])) {
    Fail(error, "LoRA stack exceeds shrink-kernel grid width");
    return nullptr;
  }
  device->capacities_.lora_stack = static_cast<std::uint32_t>(adapters.size());
  device->capacities_.lora_rank = lora::LoraTRank(rank);
  const auto row_bytes =
      sizeof(float) * device->StackStride() * device->capacities_.lora_rank;
  const bool routed_input =
      std::ranges::any_of(device->matrices_, [](const auto* m) {
        return m->id.role == MatrixRole::kExpertGate ||
               m->id.role == MatrixRole::kExpertUp ||
               m->id.role == MatrixRole::kExpertGateUp;
      });
  if (!row_bytes ||
      scratch_bytes / row_bytes < (routed_input ? experts_per_token : 1U)) {
    Fail(error, "LoRA rank and stack exceed delta scratch capacity");
    return nullptr;
  }
  device->t_rows_ = static_cast<std::uint32_t>(std::min<std::size_t>(
      scratch_bytes / row_bytes, std::numeric_limits<std::uint32_t>::max()));
  device->capacities_.lora_spans = pass_spans;
  device->delta_floats_ = std::size_t{device->t_rows_} * device->StackStride() *
                          device->capacities_.lora_rank;
  if (lora::LoadLoraCodeObject() != hipSuccess) {
    Fail(error, "LoRA kernels failed to load");
    return nullptr;
  }
  return device;
}

int LoraDevice::Matrix(MatrixRole role, std::uint32_t layer) const noexcept {
  const auto i = Index(role, layer);
  return role < MatrixRole::kCount && i < index_.size() ? index_[i] : -1;
}
std::size_t LoraDevice::ScratchFloats() const noexcept {
  static_assert(sizeof(Span) % sizeof(float) == 0 &&
                sizeof(lora::LoraDecodeProjection) % sizeof(float) == 0);
  return delta_floats_ +
         capacities_.lora_spans * (sizeof(Span) / sizeof(float)) +
         matrices_.size() *
             (sizeof(lora::LoraDecodeProjection) / sizeof(float));
}
std::vector<LoraDevice::Word> LoraDevice::Words(
    const adapt::SessionLoras& loras, std::vector<bool>* mask) const {
  if (loras.entries.size() > capacities_.lora_stack)
    throw std::invalid_argument("too many stacked LoRA adapters");
  const std::size_t count = matrices_.size();
  std::vector<Word> words(count * StackStride(), Word{-1, 0.0f});
  if (mask)
    mask->assign(count, false);
  for (std::size_t j = 0; j < loras.entries.size(); ++j) {
    const auto& entry = loras.entries[j];
    if (entry.adapter >= slot_.size())
      throw std::invalid_argument("LoRA adapter is not loaded");
    for (std::size_t m = 0; m < count; ++m) {
      const auto slot = slot_[entry.adapter][m];
      if (slot < 0)
        continue;
      words[m * StackStride() + j] = {slot, entry.scale};
      if (mask)
        (*mask)[m] = true;
    }
  }
  return words;
}

LoraDevice::Workspace LoraDevice::MakeWorkspace() const {
  Workspace workspace;
  workspace.targets.resize(MatrixCount());
  workspace.views.resize(MatrixCount());
  workspace.spans.resize(capacities_.lora_spans);
  return workspace;
}

lora::LoraSpans LoraDevice::StoreRows(hipStream_t stream, float* t,
                                      std::span<const Span> rows) const {
  if (rows.empty())
    return {};
  if (rows.size() == 1)
    return lora::LoraSpans::Single(rows.front());
  if (rows.size() > capacities_.lora_spans)
    throw std::invalid_argument("LoRA pass exceeds loaded span capacity");
  auto* table = reinterpret_cast<Span*>(t + delta_floats_);
  lora::StoreLoraSpans(table, rows, stream);
  return {table, static_cast<std::uint32_t>(rows.size())};
}

bool LoraDevice::RunTargets(Workspace& ws, hipStream_t stream, float* t,
                            LoraInput x, std::uint32_t ldx, std::uint32_t rows,
                            std::span<const Target> targets, Rows map,
                            std::span<const Span> row_tables,
                            std::string* error) const {
  auto spans = StoreRows(stream, t, row_tables);
  if (targets.size() > ws.views.size()) {
    Fail(error, "too many grouped adapter views");
    return false;
  }
  std::size_t count = 0;
  for (const auto& [matrix, col] : targets) {
    if (matrix < 0)
      continue;
    spans.word_offset = std::size_t(matrix) * StackStride();
    ws.views[count++] = {spans,    col.y,   col.y_half,  col.ldy,
                         col.cols, col.map, col.col_base};
  }
  return ApplyGroup(stream, t, x, ldx, rows, std::span(ws.views).first(count),
                    map, error);
}

bool LoraDevice::ApplyGroup(hipStream_t stream, float* t, LoraInput x,
                            std::uint32_t ldx, std::uint32_t rows,
                            std::span<const ProjectionView> projections,
                            Rows row_map, std::string* error) const {
  row_map.stack = StackStride();
  auto* slots = reinterpret_cast<Span*>(t + delta_floats_);
  auto* table =
      reinterpret_cast<ProjectionView*>(slots + capacities_.lora_spans);
  if (lora::TryLoraDecode(x.f32, x.f16, ldx, slots_, projections,
                          {table, MatrixCount()}, rows, row_map,
                          capacities_.lora_rank, compute_units_,
                          {t, delta_floats_}, stream))
    return true;
  // Chunks start at whole x rows of the row map. A row list keeps source
  // rows, x, y and the ids where they are and moves through the list.
  const bool listed = row_map.list != nullptr;
  const std::uint32_t x_div =
      listed ? 1 : (row_map.x_div > 1 ? row_map.x_div : 1);
  if (x_div > t_rows_) {
    Fail(error, "LoRA row map exceeds the delta scratch");
    return false;
  }
  const std::uint32_t chunk = t_rows_ / x_div * x_div;
  const std::uint32_t t_rank = capacities_.lora_rank;
  for (const auto& col : projections) {
    auto part = col.spans;
    for (std::uint32_t first = 0; first < rows;) {
      const auto n = std::min(chunk, rows - first);
      Rows map = row_map;
      LoraInput in = x;
      if (listed) {
        map.list_first += first;
      } else {
        part.first_row = first;
        if (map.ids != nullptr)
          map.ids += first;
        in = x.Offset(std::size_t{first / x_div} * ldx);
      }
      if (in.f16 != nullptr)
        lora::LoraShrink(in.f16, ldx, slots_, part, t, n, stream, map, t_rank);
      else
        lora::LoraShrink(in.f32, ldx, slots_, part, t, n, stream, map, t_rank);
      const std::size_t y_offset = listed ? 0 : std::size_t{first} * col.ldy;
      if (col.y_half != nullptr)
        lora::LoraExpand(col.y_half + y_offset, col.ldy, col.cols, col.map,
                         col.col_base, slots_, part, t, n, stream, map, t_rank);
      else
        lora::LoraExpand(col.y + y_offset, col.ldy, col.cols, col.map,
                         col.col_base, slots_, part, t, n, stream, map, t_rank);
      first += n;
    }
  }
  return true;
}

}  // namespace gufo::adapt
