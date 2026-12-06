#pragma once

namespace gufo::hip::attention {

enum class KvFormat { kFp16, kQ8, kKvarn };

// Addressing and code extraction depend on the operand tile. These are the
// stored-value definitions after a scalar or vector load has supplied the code.
template<KvFormat Format, class Value>
#if defined(__HIPCC__)
__host__ __device__
#endif
    constexpr float ReadKv(Value value, float scale = 1.F, float zero = 0.F,
                           float column = 1.F) {
  const float code = static_cast<float>(value);
  if constexpr (Format == KvFormat::kKvarn)
    return (code * scale + zero) * column;
  if constexpr (Format == KvFormat::kQ8)
    return code * scale;
  return code;
}

}  // namespace gufo::hip::attention
