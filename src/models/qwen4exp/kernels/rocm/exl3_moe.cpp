#include "src/models/qwen4exp/kernels/rocm/exl3_moe.hpp"

#include <stdexcept>

#include "src/core/quant/exl3/gemv.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace ex = quant::exl3;
namespace {

// Read the projection view at the parent matrix stride.
void CopySlice(const DeviceTensor& w, const float* target, float* out,
               std::uint32_t rows, hipStream_t stream) {
  const size_t width = size_t(w.rows) * sizeof(float);
  if (auto status = hipMemcpy2DAsync(out, width, target + w.output_begin,
                                     size_t(w.exl3->n) * sizeof(float), width,
                                     rows, hipMemcpyDeviceToDevice, stream);
      status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}

float* SliceTarget(const Exl3Scratch& scratch, const ex::DeviceLinear& l,
                   std::uint32_t rows) {
  if (scratch.slice == nullptr ||
      scratch.slice_elements < std::size_t{rows} * l.n)
    throw std::runtime_error("EXL3 output view exceeds slice scratch");
  return scratch.slice;
}

enum class DecodeDot { kReference, kFast, kRotated };

template<bool Slice, DecodeDot Dot>
void DecodeProjection(const DeviceTensor& w, const float* x, float* out,
                      unsigned rows, const Exl3Scratch& scratch,
                      hipStream_t stream, const std::uint16_t* rotated,
                      const DeviceTensor* second, float* second_out) {
  const auto& l = *w.exl3;
  const auto& p = scratch.projection;
  float* target = Slice ? SliceTarget(scratch, l, rows) : out;
  if constexpr (Dot == DecodeDot::kReference) {
    ex::LaunchReferenceProjection(l, x, l.k, rows, target, l.n, p, stream);
  } else {
    constexpr bool pre = Dot == DecodeDot::kRotated;
    auto ws = p.FastWorkspace();
    if constexpr (pre) {
      ws.input = const_cast<std::uint16_t*>(rotated);
      ws.input_elements = scratch.rotated_input_elements;
    }
    const gufo::hip::Exl3FastTarget pass{&l, target, l.n};
    gufo::hip::LaunchExl3FastProjections({&pass, 1}, x, l.k, rows, ws, stream,
                                         pre);
  }
  if constexpr (Slice) {
    CopySlice(w, target, out, rows, stream);
    if (second)
      CopySlice(*second, target, second_out, rows, stream);
  }
  if (auto status = hipGetLastError(); status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}

}  // namespace

Exl3DecodeKernels ResolveExl3Decode(const DeviceTensor& w,
                                    const Exl3Scratch& scratch, bool fast) {
  const auto& l = *w.exl3;
  const auto& p = scratch.projection;
  const bool sliced = w.output_begin != 0 || w.rows != l.n;
  const gufo::hip::Exl3FastTarget target{&l, nullptr, l.n};
  auto ws = p.FastWorkspace();
  const bool supported =
      fast && gufo::hip::Exl3FastGroupSupported({&target, 1}, ws);
  ws.input = scratch.rotated_input;
  ws.input_elements = scratch.rotated_input_elements;
  const auto plain =
      sliced ? (supported ? DecodeProjection<true, DecodeDot::kFast>
                          : DecodeProjection<true, DecodeDot::kReference>)
             : (supported ? DecodeProjection<false, DecodeDot::kFast>
                          : DecodeProjection<false, DecodeDot::kReference>);
  return {plain,
          fast && !sliced && gufo::hip::Exl3FastGroupSupported({&target, 1}, ws)
              ? DecodeProjection<false, DecodeDot::kRotated>
              : plain};
}

void Exl3DraftHead(const DeviceTensor& head, const float* x, float* logits,
                   std::uint32_t prefix, const std::int32_t* ids,
                   std::uint32_t extras, const Exl3Scratch& scratch,
                   hipStream_t stream) {
  if (!head.exl3 || !head.exl3_format)
    throw std::invalid_argument("missing EXL3 head descriptor");
  ex::Exl3DraftHead(*head.exl3_format, *head.exl3, x, logits, prefix, ids,
                    extras, scratch, stream);
}

}  // namespace gufo::models::qwen4exp::rocm
