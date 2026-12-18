#ifndef GUFO_MODELS_MISTRAL5_REFERENCE_OPS_HPP_
#define GUFO_MODELS_MISTRAL5_REFERENCE_OPS_HPP_

// Scalar operators of the Mistral 5 F32 reference, each one formula of
// build DEFINITION sections b-i. Correctness oracle only.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace gufo::models::mistral5::cpu {

/// Which nibble of a packed MXFP4 byte holds the even input element.
enum class NibbleOrder : std::uint8_t { kLowFirst, kHighFirst };

/// One row of packed MXFP4: `cols` e2m1 values two per byte along the input,
/// times the E8M0 scale of each 32-input block.
void DecodeMxfp4Row(const std::uint8_t* packed, const std::uint8_t* scales,
                    std::size_t cols, NibbleOrder order, float* out);

/// e4m3(clamp(x, +-448)) as FP32, round to nearest even incl. subnormals.
[[nodiscard]] float RoundE4m3(float x) noexcept;

/// One row of an "MXFP8" linear at load: w_q = e4m3(clamp(w / s, +-448)) * s
/// with s = qscale[i / block] (in place over `row`).
void QuantizeMxfp8Weights(std::span<float> row, const float* qscale,
                          std::size_t block);

/// Dynamic MXFP8 activations in place: per block of `block` values,
/// s = 2^ceil(log2(amax / 448)), x <- e4m3(x / s) * s. A zero block stays.
void QuantizeMxfp8Activations(std::span<float> x, std::size_t block);

/// (max(0, c * tanh(x / c)))^2.
[[nodiscard]] float ClampedSquaredRelu(float x, float clamp) noexcept;

/// Read(S) = sum_s sigmoid(read_logit[s]) * S_s. `streams` is [n][dim].
void WideRead(std::span<const float> streams, std::span<const float> logits,
              std::span<float> out);

/// S_s <- S_s * (1 - max_forget * sigmoid(-retention[s]))
///        + 2 * sigmoid(write[s]) * u.
void WideWrite(std::span<float> streams, std::span<const float> write,
               std::span<const float> retention, float max_forget,
               std::span<const float> u);

/// Rounds every value to BF16 (nearest even) in place.
void RoundBf16(std::span<float> x);

struct Route {
  std::vector<std::uint32_t> experts;
  std::vector<float> weights;
};

/// Sigmoid router: p = sigmoid(logits); the `k` experts with the largest
/// p + bias (the lower index wins a tie); weight_i = p_i / sum p * scale.
[[nodiscard]] Route SigmoidRoute(std::span<const float> logits,
                                 std::span<const float> bias, std::uint32_t k,
                                 float scale);

/// The positions of the `k` largest scores (the lower position wins a tie),
/// ascending; every position when there are at most `k`.
[[nodiscard]] std::vector<std::uint32_t> TopK(std::span<const float> scores,
                                              std::uint32_t k);

/// One GDP token of one head. `state` is [dv][dk]; `q` [dk] and `k` [n][dk]
/// are L2-normalized, `v` is [n][dv], `beta` [n] after the sigmoid. Applies
/// S <- exp(g) S once, then S <- S + beta_j (v_j - S k_j) k_j^T for each j,
/// and writes o = (S q) * dk^-1/2 to `out` [dv].
void GdpStep(std::span<float> state, std::span<const float> q,
             std::span<const float> k, std::span<const float> v,
             std::span<const float> beta, float g, std::span<float> out);

/// Indexer score sum_h w_h * ReLU(q_h . key); `q` is [heads][dim].
[[nodiscard]] float IndexerScore(std::span<const float> q,
                                 std::span<const float> weights,
                                 std::span<const float> key);

/// Runs fn(begin, end) over [0, count) split across `threads` workers.
void ParallelFor(std::size_t count, unsigned threads,
                 const std::function<void(std::size_t, std::size_t)>& fn);

}  // namespace gufo::models::mistral5::cpu

#endif  // GUFO_MODELS_MISTRAL5_REFERENCE_OPS_HPP_
