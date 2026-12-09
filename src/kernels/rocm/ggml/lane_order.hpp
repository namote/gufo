#pragma once

namespace gufo::hip {

// The K16 sub-block order of a 32-lane GGML row dot. Lane `lane` reads one
// sub-block per 32-sub step and accumulates its steps in ascending order;
// the wave sum then reduces the lanes in the descending butterfly. The
// one-row GEMV (QuantWarpBlockDot) defines the order and every batched
// verification instance reproduces it, so verification row i equals the AR
// row bit for bit.
enum class Sub16Order {
  // Lane L takes sub-blocks L, L + 32, ...
  kLinear,
  // Q4_K/Q5_K strips (ForAffineStrips): a 16-byte strip holds the low and
  // high nibbles of two K16 sub-blocks two apart. Per 64 sub-blocks lane L
  // takes 2L - L % 2, then that plus 2.
  kAffineStrips,
  // Q6_K strips (ForQ6Strips): a strip holds K16 sub-blocks j and j + 4 of
  // its super-block.
  kQ6Strips,
};

constexpr unsigned LaneSub16(Sub16Order order, unsigned step, unsigned lane) {
  const unsigned base = step / 2 * 64, second = step % 2;
  switch (order) {
    case Sub16Order::kAffineStrips:
      return base + 2 * lane - lane % 2 + 2 * second;
    case Sub16Order::kQ6Strips:
      return base + lane / 8 * 16 + lane % 8 / 4 * 8 + lane % 4 + 4 * second;
    case Sub16Order::kLinear:
      break;
  }
  return step * 32 + lane;
}

}  // namespace gufo::hip
