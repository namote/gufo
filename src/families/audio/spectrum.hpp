#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <numbers>
#include <span>
#include <vector>

namespace gufo::audio {

inline std::vector<float> ReflectPad(std::span<const float> signal,
                                     std::size_t pad) {
  if (signal.empty())
    return {};
  std::vector<float> result(signal.size() + 2 * pad);
  const auto period = static_cast<std::ptrdiff_t>(2 * (signal.size() - 1));
  for (std::size_t i = 0; i < result.size(); ++i) {
    auto j = static_cast<std::ptrdiff_t>(i) - static_cast<std::ptrdiff_t>(pad);
    j = period ? (j % period + period) % period : 0;
    result[i] = signal[std::min(j, period - j)];
  }
  return result;
}

// Periodic Hann analysis window. Frames shorter than the transform are zero
// padded. Radix two handles power-of-two frames. Otherwise cache the real
// half-spectrum basis.
template<class Real>
class WindowedSpectrum {
public:
  WindowedSpectrum(std::size_t frame, std::size_t fft)
      : window_(frame), fft_(fft) {
    for (std::size_t i = 0; i < frame; ++i)
      window_[i] =
          Real(0.5) -
          Real(0.5) * std::cos(2 * std::numbers::pi_v<Real> * i / frame);
    if (std::has_single_bit(fft)) {
      roots_.resize(fft / 2);
      for (std::size_t i = 0; i < roots_.size(); ++i)
        roots_[i] =
            std::polar(Real(1), -2 * std::numbers::pi_v<Real> * i / fft);
    } else {
      basis_.resize((fft / 2 + 1) * frame);
      for (std::size_t bin = 0; bin <= fft / 2; ++bin)
        for (std::size_t i = 0; i < frame; ++i)
          basis_[bin * frame + i] = static_cast<std::complex<float>>(
              std::polar(static_cast<Real>(window_[i]),
                         -2 * std::numbers::pi_v<Real> * (bin * i) / fft));
    }
  }

  template<class Read, class Emit>
  void Analyze(std::span<std::complex<Real>> work, Read read, Emit emit) const {
    const std::size_t frame = window_.size();
    if (!basis_.empty()) {
      for (std::size_t bin = 0; bin <= fft_ / 2; ++bin) {
        std::complex<Real> sum{};
        for (std::size_t i = 0; i < frame; ++i)
          sum += static_cast<Real>(read(i)) *
                 static_cast<std::complex<Real>>(basis_[bin * frame + i]);
        emit(bin, sum);
      }
      return;
    }
    for (std::size_t i = 0; i < frame; ++i)
      work[i] = static_cast<Real>(read(i) * static_cast<float>(window_[i]));
    std::fill(work.begin() + frame, work.end(), std::complex<Real>{});
    for (std::size_t i = 1, j = 0; i < fft_; ++i) {
      std::size_t bit = fft_ >> 1;
      for (; j & bit; bit >>= 1)
        j ^= bit;
      j ^= bit;
      if (i < j)
        std::swap(work[i], work[j]);
    }
    for (std::size_t len = 2; len <= fft_; len *= 2) {
      for (std::size_t b = 0; b < fft_; b += len)
        for (std::size_t j = 0; j < len / 2; ++j) {
          auto even = work[b + j],
               odd = work[b + j + len / 2] * roots_[j * fft_ / len];
          work[b + j] = even + odd;
          work[b + j + len / 2] = even - odd;
        }
    }
    for (std::size_t bin = 0; bin <= fft_ / 2; ++bin)
      emit(bin, work[bin]);
  }

private:
  std::vector<Real> window_;
  std::size_t fft_;
  std::vector<std::complex<Real>> roots_;
  std::vector<std::complex<float>> basis_;
};

enum class MelScale { Slaney, Htk };
// Frequency-major triangular filters. Slaney area-normalizes each band.
template<class Real, class Stored = Real>
std::vector<Stored> MelFilters(std::size_t bins, std::size_t bands,
                               Real nyquist, MelScale scale) {
  const Real step = std::log(Real(6.4)) / 27;
  const auto to_mel = [&](Real hz) {
    if (scale == MelScale::Htk)
      return Real(2595) * std::log10(1 + hz / 700);
    return hz >= 1000 ? 15 + std::log(hz / 1000) / step : 3 * hz / 200;
  };
  const auto to_hz = [&](Real mel) {
    if (scale == MelScale::Htk)
      return Real(700) * (std::pow(Real(10), mel / 2595) - 1);
    return mel >= 15 ? 1000 * std::exp((mel - 15) * step) : 200 * mel / 3;
  };
  std::vector<Real> edges(bands + 2);
  for (std::size_t m = 0; m < edges.size(); ++m)
    edges[m] = to_hz(to_mel(nyquist) * m / (bands + 1));
  std::vector<Stored> result(bins * bands);
  for (std::size_t f = 0; f < bins; ++f) {
    const Real hz = nyquist * f / (bins - 1);
    for (std::size_t m = 0; m < bands; ++m) {
      const Real left = edges[m], center = edges[m + 1], right = edges[m + 2];
      const Real triangle =
          std::max(Real(0), std::min((hz - left) / (center - left),
                                     (right - hz) / (right - center)));
      result[f * bands + m] = static_cast<Stored>(
          triangle * (scale == MelScale::Slaney ? 2 / (right - left) : 1));
    }
  }
  return result;
}

// Add a bin to adjacent bands. A single-band projection uses the same
// update with a fixed extent of one.
template<class Sum, std::size_t bands, class Weight, class Value>
void AccumulateMelBin(std::span<Sum, bands> sums, const Weight* filter,
                      Value value) {
  for (std::size_t band = 0; band < sums.size(); ++band)
    sums[band] += static_cast<Sum>(filter[band]) * value;
}

// Project a single frame into one band in ascending frequency order.
template<class Sum, class Weight, class Value>
Sum ProjectMelBand(const Weight* filter, std::size_t filter_stride,
                   const Value* spectrum, std::size_t spectrum_stride,
                   std::size_t bins) {
  Sum sum{};
  for (std::size_t bin = 0; bin < bins; ++bin)
    AccumulateMelBin(std::span<Sum, 1>(&sum, 1), filter + bin * filter_stride,
                     spectrum[bin * spectrum_stride]);
  return sum;
}
}  // namespace gufo::audio
