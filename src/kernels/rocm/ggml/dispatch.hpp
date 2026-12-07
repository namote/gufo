#pragma once

#include "src/core/gguf_reader.hpp"

namespace gufo::hip::ggml {
template<class Function>
__host__ __device__ bool VisitFormat(core::GgmlType type, Function&& run) {
  using Type = core::GgmlType;
  switch (type) {
    case Type::kQ8_0:
      run.template operator()<Type::kQ8_0>();
      return true;
    case Type::kQ4_K:
      run.template operator()<Type::kQ4_K>();
      return true;
    case Type::kQ5_K:
      run.template operator()<Type::kQ5_K>();
      return true;
    case Type::kQ5_1:
      run.template operator()<Type::kQ5_1>();
      return true;
    case Type::kQ6_K:
      run.template operator()<Type::kQ6_K>();
      return true;
    case Type::kIQ4_NL:
      run.template operator()<Type::kIQ4_NL>();
      return true;
    case Type::kQ5_0:
      run.template operator()<Type::kQ5_0>();
      return true;
    case Type::kQ3_K:
      run.template operator()<Type::kQ3_K>();
      return true;
    case Type::kIQ4_XS:
      run.template operator()<Type::kIQ4_XS>();
      return true;
    case Type::kIQ3_S:
      run.template operator()<Type::kIQ3_S>();
      return true;
    case Type::kQ8_K:
      run.template operator()<Type::kQ8_K>();
      return true;
    default:
      return false;
  }
}
}  // namespace gufo::hip::ggml
