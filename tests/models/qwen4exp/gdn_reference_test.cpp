// A single scalar head makes the recurrent update and its gate analytic.
#include <array>
#include <cmath>
#include <iostream>

#include "src/models/qwen4exp/cpu_ops.hpp"
#include "tests/support/recurrent_reference.hpp"

int main() {
  namespace q = gufo::models::qwen4exp;
  q::Config config;
  config.ssm_conv_kernel = 2;
  config.ssm_head_dim = config.ssm_num_k_heads = config.ssm_num_v_heads = 1;
  config.rms_eps = 0;
  const float weights[] = {1, 1, 1, 1, 1, 1}, zero = 0, one = 1;
  q::LayerWeights layer{};
  layer.ssm_conv1d.data = weights;
  layer.ssm_a.data = layer.ssm_dt.data = &zero;
  layer.ssm_norm.data = &one;
  std::array<float, 3> history{}, input{1, 1, 1};
  std::array<float, 1> state{2}, out{}, gate{};
  double expected_state = 2;
  for (unsigned row = 0; row < 2; ++row) {
    // Positive normalized Q and K equal one. beta=1/2, decay=1.
    const double v = input[2] + history[2];
    expected_state = (expected_state + v / (1 + std::exp(-v))) / 2;
    q::cpu::GatedDeltaNetRow(config, layer, input, gate, gate, gate, history,
                             state, out);
    if (!(std::abs(state[0] - expected_state) <= 4 * std::ldexp(1., -23)) ||
        !(std::abs(out[0] - .5F) <= std::ldexp(1., -23)) || history != input) {
      std::cerr << "scalar recurrence row " << row << " expected "
                << expected_state << " got " << state[0] << '\n';
      return 1;
    }
    input[2] = 2;
  }
  // A signed scalar key and a changing V have an analytic update. Restore a
  // prefix across the old eight-row boundary, then take a different suffix.
  std::array<float, 1> delta{2.F}, y{}, control{}, checkpoint{};
  std::array<float, 3> qkv{-2.F, 3.F, 0.F};
  const double key = 3. / std::sqrt(9. + 1e-6),
               query = -2. / std::sqrt(4. + 1e-6);
  double analytic = 2, saved = 0;
  for (unsigned t = 0; t < 30; ++t) {
    if (t == 17) {
      delta = checkpoint;
      analytic = saved;
    }
    qkv[2] = std::sin(float(t));
    gufo::testing::recurrent::DeltaRow({1, 1, 1, 1}, qkv, control, control,
                                       control, control, delta, y, false);
    analytic += .5 * (qkv[2] - analytic * key) * key;
    if (std::abs(delta[0] - analytic) > 1e-6 ||
        std::abs(y[0] - analytic * query) > 1e-6)
      return 1;
    if (t == 9) {
      checkpoint = delta;
      saved = analytic;
    }
  }
}
