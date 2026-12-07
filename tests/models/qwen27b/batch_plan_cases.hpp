#pragma once

#include "src/models/qwen/batch_plan.hpp"
#include "tests/support/launch_plan.hpp"

inline void CheckQwenBatchPlans() {
  using namespace gufo;
  namespace b = models::qwen::batch;
  using T = core::GgmlType;
  constexpr auto names =
      std::to_array<std::string_view>({"KvarnFlush",
                                       "BatchedEmbeddingLookup",
                                       "VisionInject",
                                       "Positions",
                                       "Layer",
                                       "SaveVerifyHidden",
                                       "HeadNorm",
                                       "BatchedGPUArgmax",
                                       "HeadTerms",
                                       "AttnNorm",
                                       "FfnNorm",
                                       "CaptureVerify",
                                       "CaptureDecode",
                                       "QNorm",
                                       "KNorm",
                                       "RoPE",
                                       "Attention",
                                       "CausalDecodeAttention",
                                       "KvarnDecodeAttention",
                                       "KvarnPassAttention",
                                       "KvarnWriteRows",
                                       "BatchedUnpackQG",
                                       "BatchedFusedQKNormRoPEKvWrite",
                                       "ResidualAdd",
                                       "BatchedSwiGLU",
                                       "GEMV",
                                       "BatchedQuantGEMMFp32",
                                       "ExactBf16GEMMFp32SmallBatch",
                                       "SSMConvRecurrenceBatch",
                                       "SsmTerms",
                                       "WriterTerms",
                                       "GateTerms",
                                       "DownTerms",
                                       "QkvTerms",
                                       "Exl3Projection",
                                       "Exl3SwiGLUMlp",
                                       "Exl3GateUp",
                                       "PackedControls",
                                       "PackedQuantSwiGLU",
                                       "PackedSwiGLU"});
  const auto table = test::KernelTableFor(names);
  auto expect = [&](auto&& bound,
                    std::initializer_list<std::string_view> sequence) {
    std::vector<std::size_t> trace;
    if (!core::plan::ExecutePlan(
            bound, &trace, [] { return true; }, [] { return true; }) ||
        !std::ranges::equal(trace, sequence, {},
                            [&](std::size_t i) { return names[i]; }))
      throw std::runtime_error("incorrect batched 27B launch sequence");
  };
  models::QwenModelWeights w;
  w.config.hidden_size = 512;
  w.config.head_dim = 128;
  w.config.intermediate_size = 1024;
  w.config.num_attention_heads = 4;
  w.config.num_key_value_heads = 2;
  w.config.num_layers = 2;
  w.config.full_attention_interval = 2;
  w.layers.resize(2);
  w.output.type = T::kBF16;
  for (bool verify : {false, true}) {
    auto pass = b::PassPlan(w, verify, verify, true, table);
    if (pass[3 + verify].layer != 0 || pass[4 + verify].layer != 1)
      throw std::runtime_error("wrong batched layer indices");
    if (verify)
      expect(pass,
             {"KvarnFlush", "BatchedEmbeddingLookup", "VisionInject",
              "Positions", "Layer", "Layer", "SaveVerifyHidden", "HeadNorm",
              "ExactBf16GEMMFp32SmallBatch", "HeadTerms", "BatchedGPUArgmax"});
    else
      expect(pass, {"BatchedEmbeddingLookup", "VisionInject", "Positions",
                    "Layer", "Layer", "HeadNorm", "ExactBf16GEMMFp32SmallBatch",
                    "HeadTerms", "BatchedGPUArgmax"});
  }
  auto& layer = w.layers.back();
  layer.is_full_attention = true;
  layer.attn_q.type = T::kQ4_K;
  layer.attn_k.type = T::kBF16;
  layer.attn_v.type = T::kF32;
  layer.attn_q_norm = layer.attn_k_norm = {&w, T::kF32, 1};
  const auto policy = hip::QwenExecutionPolicy::Production();
  const b::LayerShape classify(layer, w.config, policy);
  auto mixed = b::LayerPlan(1, layer, w.config, false, {true, true, true, true},
                            classify(0), table);
  if (mixed[1].reads[1] != core::plan::Buffer{"matrix", b::Wq} ||
      mixed[1].writes[0] != b::RowSlot(b::Qkv) || mixed[1].shape.inner != 512 ||
      mixed[1].shape.cols != 1024)
    throw std::runtime_error("wrong mixed-format Q matrix or row binding");
  expect(mixed, {"AttnNorm",
                 "BatchedQuantGEMMFp32",
                 "ExactBf16GEMMFp32SmallBatch",
                 "GEMV",
                 "QkvTerms",
                 "BatchedUnpackQG",
                 "QNorm",
                 "KNorm",
                 "RoPE",
                 "Attention",
                 "GEMV",
                 "WriterTerms",
                 "ResidualAdd",
                 "FfnNorm",
                 "GEMV",
                 "GEMV",
                 "GateTerms",
                 "BatchedSwiGLU",
                 "GEMV",
                 "DownTerms",
                 "ResidualAdd",
                 "CaptureDecode"});
  auto kv =
      b::LayerPlan(1, layer, w.config, true, {}, classify(b::Verify), table);
  expect(kv, {"AttnNorm", "BatchedQuantGEMMFp32", "ExactBf16GEMMFp32SmallBatch",
              "GEMV", "BatchedUnpackQG", "BatchedFusedQKNormRoPEKvWrite",
              "KvarnPassAttention", "GEMV", "ResidualAdd", "FfnNorm", "GEMV",
              "GEMV", "BatchedSwiGLU", "GEMV", "ResidualAdd", "CaptureVerify"});
  auto& ssm = w.layers.front();
  const quant::exl3::DeviceLinear exl{};
  ssm.ffn_gate.exl3 = ssm.ffn_up.exl3 = ssm.ffn_down.exl3 = &exl;
  const b::LayerShape ssm_shape(ssm, w.config, policy);
  expect(b::LayerPlan(0, ssm, w.config, false, {true, true, true, true},
                      ssm_shape(b::SplitDown), table),
         {"AttnNorm", "GEMV", "GEMV", "GEMV", "GEMV", "SsmTerms",
          "SSMConvRecurrenceBatch", "GEMV", "WriterTerms", "ResidualAdd",
          "FfnNorm", "Exl3GateUp", "GateTerms", "BatchedSwiGLU",
          "Exl3Projection", "DownTerms", "ResidualAdd", "CaptureDecode"});
  expect(b::LayerPlan(0, ssm, w.config, false, {true, true, true, true},
                      ssm_shape(0), table),
         {"AttnNorm", "GEMV", "GEMV", "GEMV", "GEMV", "SsmTerms",
          "SSMConvRecurrenceBatch", "GEMV", "WriterTerms", "ResidualAdd",
          "FfnNorm", "Exl3SwiGLUMlp", "ResidualAdd", "CaptureDecode"});
}
