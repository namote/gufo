#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>

#include "src/kernels/rocm/attention/row_geometry.hpp"

namespace gufo::models::inkling2 {
inline constexpr int kDraftLayers = 3;
}  // namespace gufo::models::inkling2

namespace gufo::models::inkling2::dsp {

// The non-causal attention kernel evaluates a complete block, including its
// anchor.
inline constexpr int kBlock = 8;
inline constexpr int kEmbd = 2304, kKvHeads = 8, kFf = 9216;

inline constexpr int kRank = 256, kJoint = 2 * (kRank + kEmbd);
inline constexpr int kFeat = 4, kLayers = kDraftLayers;
inline constexpr unsigned kWindow = 1024;

constexpr bool WindowLayer(unsigned layer) {
  return layer == 0 || layer == 2;
}

// The draft artifact's retained vocabulary and appended attention tiling.
inline constexpr int kProposalVocabularyRows = 65536;
inline constexpr unsigned kProposalHeads = 24, kProposalHeadWidth = 128;
inline constexpr int kHead = kProposalHeadWidth, kHeads = kProposalHeads;
inline constexpr int kQ = kHeads * kHead, kKV = kKvHeads * kHead;
inline constexpr ::gufo::hip::attention::AppendedAttentionShape
    kProposalAttention{kBlock, kProposalHeads, kProposalHeadWidth, 128, 2, 32};
// Logical visits in the native draft checkpoint's feature tensor schema.
inline constexpr std::array<unsigned, 4> kTargetFeatureVisits{5, 23, 41, 48};
// Request batch capacity shared with the proposal pass and its scratch.
inline constexpr int kHeadSessions = 8;
constexpr int ProposalCapacity(std::uint32_t requested) {
  if (requested >= kBlock)
    throw std::invalid_argument(
        "DSpark draft count exceeds the proposal block");
  return static_cast<int>(requested);
}

}  // namespace gufo::models::inkling2::dsp
