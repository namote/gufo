#pragma once

#include <array>
#include <utility>

#include "src/core/text/launch_plan.hpp"

namespace gufo::test {

// A test's expected names are also its binding table. Each literal supplies
// a distinct callable, so ExecutePlan records the family it actually invokes.
template<std::size_t N>
struct KernelName {
  char chars[N];
  constexpr KernelName(const char (&s)[N]) { std::copy_n(s, N, chars); }
};
using TestKernel = std::pair<std::string_view, core::plan::Kernel>;
using KernelTrace = std::vector<std::string_view>;
template<KernelName Name>
constexpr TestKernel operator""_op() {
  return {Name.chars, +[](void* context, const core::plan::BoundLaunch&) {
            static_cast<KernelTrace*>(context)->push_back(Name.chars);
            return true;
          }};
}

// A distinct host launcher per family entry makes order observable without
// weights or a GPU. Entries remain callable after the binding table is gone.
template<std::size_t N>
core::plan::KernelTable KernelTableFor(
    const std::array<std::string_view, N>& names) {
  return [&]<std::size_t... I>(std::index_sequence<I...>) {
    return core::plan::KernelTable{
        {names[I], +[](void* trace, const core::plan::BoundLaunch&) {
           static_cast<std::vector<std::size_t>*>(trace)->push_back(I);
           return true;
         }}...};
  }(std::make_index_sequence<N>{});
}

}  // namespace gufo::test
