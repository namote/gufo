#!/usr/bin/env bash
# Compile the standalone gfx1151 microbenchmarks with hipcc.
#
# hipcc invokes the raw HIP clang++, not the Nix cc wrapper, so the include and
# library search paths that `nix develop` exports through NIX_CFLAGS_COMPILE /
# NIX_LDFLAGS have to be forwarded explicitly.
#
#   nix develop -c tools/bench/build.sh [name ...]
#
# With no arguments every *.hip under tools/bench is built into /tmp.
set -euo pipefail

cd "$(dirname "$0")/../.."

# shellcheck disable=SC2206
read -r -a cflags <<<"${NIX_CFLAGS_COMPILE:-}"
read -r -a ldflags <<<"${NIX_LDFLAGS:-}"

inc=()
for f in "${cflags[@]}"; do
  case "$f" in
    -isystem | -I) ;;
    /*) inc+=("-isystem" "$f") ;;
    -I*) inc+=("$f") ;;
  esac
done
lib=()
for f in "${ldflags[@]}"; do
  case "$f" in
    -L | -rpath) ;;
    /*) lib+=("-L$f" "-Wl,-rpath,$f") ;;
    -L*) lib+=("$f") ;;
  esac
done

targets=("$@")
if [ ${#targets[@]} -eq 0 ]; then
  for f in tools/bench/*.hip; do
    targets+=("$(basename "$f" .hip)")
  done
fi

for t in "${targets[@]}"; do
  if [[ "$t" == *.hip ]]; then
    src="$t"
    t="$(basename "$t" .hip)"
  else
    src="tools/bench/${t}.hip"
  fi
  out="/tmp/${t}"
  extra=()
  if grep -q "hipblas" "$src"; then
    extra+=(-lhipblas -lhipblaslt -lrocblas)
  fi
  echo "==> $src -> $out"
  relative_src="$(realpath --relative-to=. "$src")"
  flags="$(cmake "-DGUFO_HIP_SOURCE=$relative_src" -P cmake/Numerics.cmake)"
  read -r -a math_flags <<<"$flags"
  compile=(hipcc --offload-arch=gfx1151 -std=c++20
    -I. "${inc[@]}" -Rpass-analysis=kernel-resource-usage)
  native_sources=()
  wave32_sources=()
  cpu_sources=()
  if [[ "$src" -ef tools/bench/f16_hipblaslt_bench.hip ]]; then
    wave32_sources+=(src/kernels/rocm/gemm/prefill_fp16.hip
      src/kernels/rocm/activation/swiglu.hip)
    cpu_sources+=(src/core/quant/ggml_dequant.cpp src/core/quant/ggml_gemm.cpp)
    revision="$(git rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
    digest="$(sha256sum "$relative_src" "${wave32_sources[@]}" "${cpu_sources[@]}" \
      src/kernels/rocm/gemm/{prefill_fp16,half_wmma}.hpp | sha256sum)"
    compile+=(-DENGINE_ENABLE_HIP=1 "-DGUFO_F16_BENCH_REVISION=\"$revision\""
      "-DGUFO_F16_BENCH_SOURCE_DIGEST=\"${digest%% *}\"")
  fi
  if [[ "$src" -ef tools/qwen27b/dflash_gemm_bench.hip ||
        "$src" -ef tools/qwen27b/prefill_gemm_bench.hip ]]; then
    native_sources+=(src/kernels/rocm/w8a8/direct_wave64.hip)
    native_sources+=(src/kernels/rocm/ggml/grouped_wave64.hip)
    native_sources+=(src/kernels/rocm/ggml/prefill_wave64.hip src/kernels/rocm/w8a8/wave64.hip)
    wave32_sources+=(src/kernels/rocm/w8a8/gemm.hip src/kernels/rocm/w8a8/direct_gemm.hip)
    wave32_sources+=(src/kernels/rocm/ggml/prefill.hip src/kernels/rocm/ggml/projection.hip)
    wave32_sources+=(src/kernels/rocm/gemm/prefill_quant_gemm.hip)
    cpu_sources+=(src/core/quant/ggml_dequant.cpp src/core/quant/ggml_gemm.cpp)
  fi
  if [[ "$src" -ef tools/qwen27b/dflash_gemm_bench.hip ]]; then
    native_sources+=(src/kernels/rocm/gemm/staged_wave64.hip)
    wave32_sources+=(src/kernels/rocm/gemm/fp32_projection.hip)
    wave32_sources+=(src/models/qwen/hip/kernels/swiglu.hip)
    wave32_sources+=(src/models/qwen/hip/kernels/prefill_swiglu.hip src/kernels/rocm/activation/swiglu.hip)
  fi
  if [[ "$src" -ef tools/bench/w8a8_prefill_bench.hip ]]; then
    compile+=(-DENGINE_ENABLE_HIP=1)
    native_sources+=(src/kernels/rocm/w8a8/wave64.hip)
    wave32_sources+=(src/kernels/rocm/w8a8/gemm.hip)
  fi
  if [[ "$src" -ef tools/qwen27b/prefill_deltanet_bench.hip ]]; then
    wave32_sources+=(src/kernels/rocm/recurrent/delta_rows.hip src/kernels/rocm/recurrent/epilogue.hip)
  fi
  if [[ "$src" -ef tools/qwen27b/attention_bench.hip ||
        "$src" -ef tools/bench/kvarn_decode_bench.hip ]]; then
    wave32_sources+=(src/kernels/rocm/kv/store.hip)
    native_sources+=(
      src/kernels/rocm/attention/split_wave64.hip)
  fi
  experiments=tools/qwen4exp/bench/experiments
  case "$relative_src" in
    "$experiments/moe_glue_bench.hip"|"$experiments/moe_combine_bench.hip"|"$experiments/routed_gemv_bench.hip")
      compile+=(-DENGINE_ENABLE_HIP=1)
      wave32_sources+=(src/core/quant/exl3/{prefill,gemv}.hip src/kernels/rocm/moe/group.hip)
      cpu_sources+=(src/core/quant/exl3/format.cpp)
      if [[ "$relative_src" == "$experiments/moe_combine_bench.hip" ]]; then
        wave32_sources+=(src/kernels/rocm/moe/route.hip)
      fi ;;
    "$experiments/hc_combine_bench.hip")
      compile+=(-DENGINE_ENABLE_HIP=1) ;;
    "$experiments/prefill_tile_variants_bench.hip"|"$experiments/dense_decode_verify_bench.hip")
      compile+=(-DENGINE_ENABLE_HIP=1)
      cpu_sources+=(src/core/quant/exl3/format.cpp) ;;
  esac
  if [[ "$relative_src" == "$experiments/dense_decode_verify_bench.hip" ]]; then
    wave32_sources+=(src/core/quant/exl3/prefill.hip)
  fi
  if ((${#native_sources[@]} || ${#wave32_sources[@]} || ${#cpu_sources[@]})); then
    # HIP helpers and their callers must share the native wave size.
    objects="$(mktemp -d "/tmp/${t}.XXXXXX")"
    trap 'rm -rf "$objects"' EXIT
    (
      "${compile[@]}" "${math_flags[@]}" -c "$src" -o "$objects/main.o" || exit 1
      native_objects=()
      for unit in "${native_sources[@]}"; do
        object="$objects/${unit//\//_}.o"
        native_extra=()
        if [[ "$unit" == src/kernels/rocm/ggml/prefill_wave64.hip ]]; then
          native_extra+=(-fno-slp-vectorize)
        fi
        "${compile[@]}" "${math_flags[@]}" -DENGINE_ENABLE_HIP=1 -mwavefrontsize64 \
          "${native_extra[@]}" \
          -c "$unit" -o "$object" || exit 1
        native_objects+=("$object")
      done
      for unit in "${wave32_sources[@]}"; do
        object="$objects/${unit//\//_}.o"
        unit_extra=()
        if [[ "$unit" == src/kernels/rocm/ggml/prefill.hip ]]; then
          unit_extra+=(-fno-slp-vectorize)
        fi
        unit_flags="$(cmake "-DGUFO_HIP_SOURCE=$unit" -P cmake/Numerics.cmake)" || exit 1
        read -r -a unit_math <<<"$unit_flags"
        "${compile[@]}" "${unit_math[@]}" -DENGINE_ENABLE_HIP=1 "${unit_extra[@]}" \
          -c "$unit" -o "$object" || exit 1
        native_objects+=("$object")
      done
      for unit in "${cpu_sources[@]}"; do
        object="$objects/${unit//\//_}.o"
        "${compile[@]}" "${math_flags[@]}" -c "$unit" -o "$object" || exit 1
        native_objects+=("$object")
      done
      hipcc --offload-arch=gfx1151 "${lib[@]}" \
        "$objects/main.o" "${native_objects[@]}" "${extra[@]}" -o "$out"
    ) 2>"/tmp/${t}.build.log" ||
      { tail -40 "/tmp/${t}.build.log"; exit 1; }
    rm -rf "$objects"
    trap - EXIT
  else
    "${compile[@]}" "${math_flags[@]}" "${lib[@]}" \
      "$src" "${extra[@]}" -o "$out" 2>"/tmp/${t}.build.log" ||
      { tail -40 "/tmp/${t}.build.log"; exit 1; }
  fi
  grep -E "Function Name|VGPRs:|Occupancy|VGPRs Spill|LDS Size" \
    "/tmp/${t}.build.log" | sed 's/.*remark: //; s/ \[-Rpass.*//' \
    >"/tmp/${t}.res.txt" || true
done
echo "ok"
