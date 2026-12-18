#pragma once

#include <exception>
#include <span>
#include <string>
#include <vector>

#include "src/core/text/launch_plan.hpp"
#include "src/models/qwen4exp/mtp_policy.hpp"

namespace gufo::models::qwen4exp {

inline core::plan::LaunchList MtpProposalPlan(unsigned key) {
  using namespace core::plan;
  LaunchList list{{{"history"}}, {}, {}};
  list.Add("upload", {{"history"}}, {{"tokens"}});
  list.Add("embed", {{"tokens"}}, {{"embedding"}});
  list.Add("hidden", {{"history"}}, {{"hidden"}});
  list.Add("project", {{"hidden"}, {"embedding"}}, {{"residual"}});
  list.Add("mix", {{"residual"}}, {{"mix"}, {"inject"}});
  if (key == 0) {
    list.Add("cache", {{"mix"}}, {{"kv"}});
  } else {
    list.Add("attention", {{"mix"}}, {{"kv"}, {"block"}});
    list.Add("tail", {{"block"}, {"inject"}}, {{"block"}, {"inject"}});
    list.Add("combine", {{"residual"}, {"block"}, {"inject"}},
             {{"norm"}, {"residual"}});
    list.Add("ffn_mix", {{"norm"}, {"residual"}}, {{"mixed_ffn"}, {"inject"}});
    list.Add("experts", {{"mixed_ffn"}}, {{"experts"}});
    list.Add("finish", {{"experts"}, {"inject"}, {"residual"}}, {{"carry"}});
    if (key == 2)
      list.Add("head", {{"carry"}}, {{"prediction"}});
  }
  list.outputs = list.launches.back().writes;
  return list;
}
// One shared verification readback for every lane (Executor::ReadBatch),
// with per-lane failure. A failed shared read is retried lane by lane only
// to find the lanes that fail alone, which get their own error; the lanes
// that pass are then read once more together, so their outputs come from
// one call (a lone read places its compact candidates from the first
// shared row, and two retried lanes would overwrite each other's). `read`
// returns false with an error message; a throw counts as a failure.
template<class Item, class Read>
void ReadLanes(std::span<const Item> lanes, Read read,
               std::span<std::string> errors) {
  const auto attempt = [&](std::span<const Item> items, std::string* error) {
    try {
      return read(items, error);
    } catch (const std::exception& exception) {
      *error = exception.what();
      return false;
    }
  };
  const auto fail = [&](std::size_t lane, const std::string& error) {
    errors[lane] = error.empty() ? "verification readback failed" : error;
  };
  std::string error;
  if (lanes.empty() || attempt(lanes, &error))
    return;
  if (lanes.size() == 1)
    return fail(0, error);
  std::vector<Item> passed;
  std::vector<std::size_t> index;
  for (std::size_t j = 0; j < lanes.size(); ++j) {
    std::string lane_error;
    if (attempt(lanes.subspan(j, 1), &lane_error)) {
      passed.push_back(lanes[j]);
      index.push_back(j);
    } else {
      fail(j, lane_error);
    }
  }
  std::string shared;
  if (passed.empty() || attempt(std::span<const Item>(passed), &shared))
    return;
  for (const auto j : index)
    fail(j, shared);
}

}  // namespace gufo::models::qwen4exp
