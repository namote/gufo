#include "src/models/qwen/launch_plan.hpp"

#include <stdexcept>

#include "tests/support/launch_plan.hpp"

namespace {
using namespace gufo;
using core::plan::PassKind;
constexpr std::string_view names[]{"EmbeddingLookup",
                                   "RMSNorm",
                                   "FusedSSMInputProjections",
                                   "SSMConvRecurrence",
                                   "FusedQKVProjections",
                                   "UnpackQG",
                                   "FusedQKNormRoPEKvWrite",
                                   "KvarnWriteRows",
                                   "KvarnDecodeAttention",
                                   "SplitKAttentionPartials",
                                   "SplitKAttentionReduce",
                                   "Attention",
                                   "GEMV",
                                   "ResidualAdd",
                                   "FusedSwiGLUGEMV",
                                   "BatchedGPUArgmax",
                                   "BatchedEmbeddingLookup",
                                   "BatchedRMSNorm",
                                   "ExactBf16GEMMFp32SmallBatch",
                                   "QuantizeActivationQ8_1",
                                   "BatchedSSMConvRecurrenceRowSplit",
                                   "SSMConvRecurrenceBatch",
                                   "BatchedUnpackQG",
                                   "BatchedFusedQKNormRoPEKvWrite",
                                   "QwenWmmaAttention",
                                   "CausalDecodeAttention",
                                   "FloatToBfloat16",
                                   "BatchedResidualAdd",
                                   "BatchedSwiGLUActivation",
                                   "GPUArgmax",
                                   "PerHeadRMSNorm",
                                   "RoPE",
                                   "WriteKVCache",
                                   "KvarnPassAttention",
                                   "KvarnPrefillAttention",
                                   "KvarnFlush"};

void Check(PassKind kind, std::uint32_t context, bool kvarn = false,
           bool fused = true, bool logits = true,
           std::uint32_t prefill_rows = 65, bool already_flushed = false) {
  models::qwen::ModelConfig c;
  c.num_layers = 64;
  c.hidden_size = 5120;
  c.intermediate_size = 17408;
  c.num_attention_heads = 24;
  c.ssm_time_step_rank = 48;
  c.ssm_inner_size = 6144;
  const bool decode = kind == PassKind::kDecode,
             prefill = kind == PassKind::kPrefill;
  const auto rows = decode ? 1u : prefill ? prefill_rows : 3u;
  auto policy = hip::QwenExecutionPolicy::Production();
  if (kvarn)
    policy.kv_cache_storage = hip::QwenKvCacheStorage::kKvarnK4V2;
  policy.fuse_qk_norm_rope_kv = fused;
  auto plan = models::qwen::PlanBf16TextPass(
      c, policy, {2, 4, 8192}, {kind, rows, 1, context},
      test::KernelTableFor(std::to_array(names)), 128,
      {already_flushed ? 256u : 128u, context - rows}, logits);
  // These sequences follow ExecuteDecodeStep, ForwardPromptChunk and
  // ForwardVerificationBatch, respectively, for the BF16 text-weight layout.
  std::size_t cursor = 0;
  unsigned layer = 0;
  std::vector<std::size_t> called;
  auto take = [&](std::string_view expected) {
    auto& launch = plan.at(cursor++);
    launch.kernel(&called, launch);
    if (names[called.back()] != expected || launch.layer != layer ||
        launch.shape.rows != (prefill && layer == 64 ? 1 : rows))
      throw std::runtime_error("wrong launch or shape at " +
                               std::to_string(cursor) + ": " +
                               std::string(expected));
  };
  if (kvarn && context - rows == 256 && !already_flushed) {
    const auto& flush = plan.at(cursor);
    if (flush.shape.first_row != 1 || flush.shape.rows != 1 ||
        flush.reads.size() != 16 || flush.writes.size() != 16)
      throw std::runtime_error("wrong carried KVarN group");
    take("KvarnFlush");
  }
  take(decode ? "EmbeddingLookup" : "BatchedEmbeddingLookup");
  for (; layer < 64; ++layer) {
    take(decode ? "RMSNorm" : "BatchedRMSNorm");
    if (layer % 4 == 3) {
      // Stacked q|gate, k, v in decode; the dense Q projection in a batch.
      const auto& proj = plan.at(cursor);
      if (proj.shape.cols != (decode ? 14336u : 12288u) ||
          proj.shape.inner != 5120 || proj.reads.front().slot != "q_weight" ||
          proj.reads.front().index != layer)
        throw std::runtime_error("incorrect attention projection binding");
      if (decode)
        take("FusedQKVProjections");
      else
        for (int p = 0; p < 3; ++p)
          take("ExactBf16GEMMFp32SmallBatch");
      take(decode ? "UnpackQG" : "BatchedUnpackQG");
      if (fused)
        take(decode ? "FusedQKNormRoPEKvWrite"
                    : "BatchedFusedQKNormRoPEKvWrite");
      else {
        take("PerHeadRMSNorm");
        take("PerHeadRMSNorm");
        take("RoPE");
      }
      if (kvarn) {
        if (decode) {
          take("KvarnWriteRows");
          take("KvarnDecodeAttention");
        } else
          take(prefill && rows > 64 ? "KvarnPrefillAttention"
                                    : "KvarnPassAttention");
      } else if (!decode)
        take(prefill ? "QwenWmmaAttention" : "CausalDecodeAttention");
      else {
        if (!fused)
          take("WriteKVCache");
        if (context >= 128) {
          take("SplitKAttentionPartials");
          take("SplitKAttentionReduce");
        } else
          take("Attention");
      }
    } else {
      if (decode)
        take("FusedSSMInputProjections");
      else {
        if (prefill)
          take("QuantizeActivationQ8_1");
        for (int p = 0; p < 4; ++p)
          take("ExactBf16GEMMFp32SmallBatch");
      }
      const auto state = plan.at(cursor).writes.front();
      if (state.index != layer - layer / 4 || state.slot != "state")
        throw std::runtime_error("wrong recurrent layer");
      take(decode    ? "SSMConvRecurrence"
           : prefill ? "BatchedSSMConvRecurrenceRowSplit"
                     : "SSMConvRecurrenceBatch");
    }
    if (prefill) {
      take("FloatToBfloat16");
      take("QuantizeActivationQ8_1");
    }
    take(decode ? "GEMV" : "ExactBf16GEMMFp32SmallBatch");
    take(decode ? "ResidualAdd" : "BatchedResidualAdd");
    take(decode ? "RMSNorm" : "BatchedRMSNorm");
    if (decode)
      take("FusedSwiGLUGEMV");
    else {
      if (prefill)
        take("QuantizeActivationQ8_1");
      take("ExactBf16GEMMFp32SmallBatch");
      take("ExactBf16GEMMFp32SmallBatch");
      take("BatchedSwiGLUActivation");
      if (prefill)
        take("QuantizeActivationQ8_1");
    }
    take(decode ? "GEMV" : "ExactBf16GEMMFp32SmallBatch");
    take(decode ? "ResidualAdd" : "BatchedResidualAdd");
  }
  if (logits) {
    if (plan.at(cursor).shape.first_row != (prefill ? rows - 1 : 0))
      throw std::runtime_error("wrong head input row");
    take(kind == PassKind::kVerify ? "BatchedRMSNorm" : "RMSNorm");
    take(kind == PassKind::kVerify ? "ExactBf16GEMMFp32SmallBatch" : "GEMV");
    take(prefill ? "GPUArgmax" : "BatchedGPUArgmax");
  }
  if (cursor != plan.size())
    throw std::runtime_error("trailing launch");
}
}  // namespace
int main() {
  Check(PassKind::kDecode, 127, false, false, false);
  Check(PassKind::kDecode, 128);
  Check(PassKind::kDecode, 128, true);
  Check(PassKind::kDecode, 257, true);
  Check(PassKind::kDecode, 257, true, true, true, 65, true);
  Check(PassKind::kPrefill, 129);
  Check(PassKind::kVerify, 131);
  Check(PassKind::kPrefill, 129, true);
  Check(PassKind::kVerify, 131, true);
  Check(PassKind::kPrefill, 265, true, true, true, 57);
}
