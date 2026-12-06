#pragma once

#include "src/core/adapt/add_term_plan.hpp"
#include "src/core/adapt/lora_device.hpp"

namespace gufo::adapt {

struct TermOperand {
  LoraInput input;
  LoraColumns columns;
};

// A group's source and destination ordinals and its resident matrices are
// fixed at upload. A call supplies buffer views and the session word tables.
class ProjectionTerms {
public:
  void Bind(const LoraDevice& bank, std::uint32_t layer,
            std::initializer_list<MatrixRole> roles) {
    using namespace core::plan;
    targets_.clear();
    LaunchList list;
    Launch term{"grouped_lora", Shape::PassRows(), {}, {}};
    unsigned index = 0;
    for (auto role : roles) {
      const int m = bank.Matrix(role, layer);
      if (m >= 0) {
        const Buffer x{"input", index}, y{"output", index};
        targets_.push_back({index, m});
        list.inputs.insert(list.inputs.end(), {x, y});
        list.outputs.push_back(y);
        term.reads.insert(term.reads.end(), {x, y});
        term.writes.push_back(y);
      }
      ++index;
    }
    if (!targets_.empty())
      AppendAddTerm(list, AddTerm::kLora, std::move(term));
    program_ = BuildPlan(std::move(list),
                         {{"grouped_lora", FamilyKernel<Call, &Call::run>}});
  }
  bool empty() const { return targets_.empty(); }
  bool Active(const std::vector<bool>& mask, unsigned first_operand = 0) const {
    return std::ranges::any_of(targets_, [&](const auto& t) {
      return t.operand >= first_operand &&
             static_cast<std::size_t>(t.matrix) < mask.size() && mask[t.matrix];
    });
  }
  void Run(const LoraDevice* bank, LoraDevice::Workspace& ws,
           hipStream_t stream, float* t, unsigned ldx, unsigned rows,
           std::span<const TermOperand> operands, LoraDevice::Rows map,
           std::span<const LoraDevice::Span> tables, unsigned first_row = 0,
           unsigned per_row = 1) const {
    if (program_.empty() || !rows || tables.empty())
      return;
    if (tables.back().end_row <= first_row)
      return;
    Call call{*this, *bank,    ws,  stream, t,         ldx,
              rows,  operands, map, tables, first_row, per_row};
    if (!RunAddTerm(program_, &call))
      throw std::invalid_argument(call.error);
  }

private:
  struct Binding {
    unsigned operand;
    int matrix;
  };
  struct Call {
    const ProjectionTerms& site;
    const LoraDevice& bank;
    LoraDevice::Workspace& ws;
    hipStream_t stream;
    float* t;
    unsigned ldx, rows;
    std::span<const TermOperand> operands;
    LoraDevice::Rows map;
    std::span<const LoraDevice::Span> tables;
    unsigned first, per_row;
    std::string error{};
    bool run() {
      auto bindings = std::span(site.targets_);
      const auto same_input = [&](Binding a, Binding b) {
        const auto& lhs = operands[a.operand].input;
        const auto& rhs = operands[b.operand].input;
        return lhs.f32 == rhs.f32 && lhs.f16 == rhs.f16;
      };
      while (!bindings.empty()) {
        auto group = FirstTermGroup(bindings, ws.targets.size(), same_input);
        auto targets = std::span(ws.targets).first(group.size());
        std::ranges::transform(group, targets.begin(), [&](Binding b) {
          auto col = operands[b.operand].columns;
          if (!col.map)
            col.cols = col.cols ? std::min(col.cols, bank.Out(b.matrix))
                                : bank.Out(b.matrix);
          return LoraDevice::Target{b.matrix, col};
        });
        const auto span_at = [&](std::size_t i) {
          return LoraDevice::Span{
              TermEndRow(tables[i].end_row, first, rows, per_row),
              tables[i].words};
        };
        if (!bank.Run(ws, stream, t, operands[group.front().operand].input, ldx,
                      rows, targets, map, tables.size(), span_at, &error))
          return false;
        bindings = bindings.subspan(group.size());
      }
      return true;
    }
  };
  std::vector<Binding> targets_;
  std::vector<core::plan::BoundLaunch> program_;
};

}  // namespace gufo::adapt
