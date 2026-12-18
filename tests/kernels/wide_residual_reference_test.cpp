// Definition checks of the wide residual oracle (wide_residual_reference.hpp)
// on hand-computed rows, and the load-time coefficient tables
// (families/decoder/residual.hpp) against the definition's formulas.
#include "tests/kernels/wide_residual_reference.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/decoder/residual.hpp"

namespace {
namespace w = gufo::tests::wide;
using gufo::families::decoder::WideCoefficients;

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

bool Near(double a, double b, double tolerance = 1e-12) {
  return std::abs(a - b) <= tolerance * std::max(1.0, std::abs(b));
}

// sigmoid(0) = 1/2, sigmoid(ln 3) = 3/4, sigmoid(-ln 3) = 1/4.
void ReadByHand() {
  const float l3 = static_cast<float>(std::log(3.0));
  const std::vector<float> logits{0.F, l3, -l3};
  const w::Row row{3, 2, {1, 2, 3, 4, 5, 6}};
  const auto y = w::Read(row, logits, std::vector<float>{1.F, 2.F}, 1e-5);
  // mix = {0.5 + 2.25 + 1.25, 1 + 3 + 1.5} = {4, 5.5}, both BF16 exact
  // (up to the float logit of ln 3).
  const double s3 = w::Sigmoid(l3), s1 = w::Sigmoid(-l3);
  const double m0 = 0.5 * 1 + s3 * 3 + s1 * 5, m1 = 0.5 * 2 + s3 * 4 + s1 * 6;
  Require(Near(m0, 4.0, 1e-6) && Near(m1, 5.5, 1e-6), "hand mix");
  const double inv = 1 / std::sqrt((16.0 + 30.25) / 2 + 1e-5);
  Require(Near(y[0], 4 * inv) && Near(y[1], 2 * 5.5 * inv), "hand read");
}

// The mix rounds to BF16 before the norm: 0.5 + 2^-9 is a tie between 0.5
// and 0.5 + 2^-8 and goes to the even 0.5.
void ReadRoundsMix() {
  const w::Row row{2, 2, {1, 1, std::ldexp(1.F, -8), 1}};
  const auto y = w::Read(row, std::vector<float>{0.F, 0.F},
                         std::vector<float>{1.F, 1.F}, 0);
  const double inv = 1 / std::sqrt((0.25 + 1.0) / 2);
  Require(Near(y[0], 0.5 * inv) && Near(y[1], 1.0 * inv), "BF16 mix");
}

// retention 0: keep 1 - 0.1 / 2 = 0.95; write 0: gain 1.
void WriteByHand() {
  const std::vector<float> zero{0.F, 0.F};
  const std::vector<double> u{1, -1};
  for (auto storage : {w::Storage::kF32, w::Storage::kBF16}) {
    w::Row row{2, 2, {1, 2, 0, 4}};
    w::Write(row, zero, zero, 0.1, u, storage);
    const bool bf16 = storage == w::Storage::kBF16;
    // In BF16 1.95 rounds to 250/128, 0.9 to 230/256 and 2.8 to 179/64.
    Require(row.values[0] == (bf16 ? 1.953125F : 1.95F) &&
                row.values[1] == (bf16 ? 0.8984375F : 0.9F) &&
                row.values[2] == 1.F &&
                row.values[3] == (bf16 ? 2.796875F : 2.8F),
            "hand write");
  }
  // Retention logit r: keep 1 - 0.1 sigmoid(-r); write logit l: 2 sigmoid(l).
  w::Row row{1, 1, {2}};
  w::Write(row, std::vector<float>{3.F}, std::vector<float>{-1.F}, 0.1,
           std::vector<double>{0.5}, w::Storage::kF32);
  const double expected =
      2 * (1 - 0.1 * w::Sigmoid(-3)) + 2 * w::Sigmoid(-1) * 0.5;
  Require(Near(row.values[0], expected, 1e-7), "logit write");
}

void Coefficients() {
  const std::vector<float> read{-2.F, 0.F, 1.5F}, write{0.25F, -1.F, 3.F},
      retention{4.F, -0.5F, 0.F};
  const auto c = WideCoefficients::Connection(read, write, retention, 0.1F);
  Require(c.streams == 3 && c.table.size() == 9, "table layout");
  for (std::size_t s = 0; s < 3; ++s)
    Require(Near(c.Read()[s], w::Sigmoid(read[s]), 1e-7) &&
                Near(c.Decay()[s], 1 - 0.1 * w::Sigmoid(-retention[s]), 1e-7) &&
                Near(c.Gain()[s], 2 * w::Sigmoid(write[s]), 1e-7),
            "coefficients");
  const auto reader = WideCoefficients::Reader(read);
  Require(reader.table.size() == 3 && reader.Read()[2] == c.Read()[2],
          "reader table");
  try {
    (void)reader.Decay();
    Require(false, "a reader has no writer");
  } catch (const std::out_of_range&) {
  }
  try {
    (void)WideCoefficients::Connection(read, write, {}, 0.1F);
    Require(false, "mismatched logits");
  } catch (const std::invalid_argument&) {
  }
}

}  // namespace

int main() {
  try {
    ReadByHand();
    ReadRoundsMix();
    WriteByHand();
    Coefficients();
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
  std::cout << "wide residual reference: ok\n";
  return 0;
}
