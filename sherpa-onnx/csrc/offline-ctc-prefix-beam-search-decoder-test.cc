// sherpa-onnx/csrc/offline-ctc-prefix-beam-search-decoder-test.cc
//
// Copyright (c) 2026

#include "sherpa-onnx/csrc/offline-ctc-prefix-beam-search-decoder.h"

#include <array>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {
namespace {

std::vector<OfflineCtcDecoderResult> Decode(
    const std::vector<float> &logits, int32_t num_frames, int32_t vocab_size,
    int32_t beam_size, int32_t top_k,
    ContextGraphPtr context_graph = nullptr) {
  auto memory_info =
      Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  std::array<int64_t, 3> shape = {1, num_frames, vocab_size};
  Ort::Value logits_tensor = Ort::Value::CreateTensor(
      memory_info, const_cast<float *>(logits.data()), logits.size(),
      shape.data(), shape.size());

  int64_t length = num_frames;
  std::array<int64_t, 1> length_shape = {1};
  Ort::Value length_tensor = Ort::Value::CreateTensor(
      memory_info, &length, 1, length_shape.data(), length_shape.size());

  OfflineCtcPrefixBeamSearchDecoder decoder(0, beam_size, top_k,
                                             std::move(context_graph));
  return decoder.Decode(std::move(logits_tensor), std::move(length_tensor));
}

}  // namespace

TEST(OfflineCtcPrefixBeamSearchDecoder, CollapsesRepeatedTokens) {
  std::vector<float> logits = {
      -4, 4, -4,
      -4, 4, -4,
       4, -4, -4,
      -4, 4, -4,
  };
  auto results = Decode(logits, 4, 3, 4, 3);
  EXPECT_EQ(results[0].tokens, (std::vector<int64_t>{1, 1}));
  EXPECT_EQ(results[0].timestamps, (std::vector<int32_t>{0, 3}));
}

TEST(OfflineCtcPrefixBeamSearchDecoder, HotwordChangesWinningPrefix) {
  std::vector<float> logits = {
      -5, 3.0f, -5, 2.8f,
      2.9f, -5, 3.0f, -5,
  };
  auto graph = std::make_shared<ContextGraph>(
      std::vector<std::vector<int32_t>>{{3}}, 1.0f);
  auto baseline = Decode(logits, 2, 4, 4, 4);
  auto results = Decode(logits, 2, 4, 4, 4, graph);
  EXPECT_EQ(baseline[0].tokens, (std::vector<int64_t>{1, 2}));
  EXPECT_EQ(results[0].tokens, (std::vector<int64_t>{3, 2}));
}

TEST(OfflineCtcPrefixBeamSearchDecoder, IncompleteHotwordIsRolledBack) {
  std::vector<float> logits = {
      -5, 3.0f, 2.8f,
  };
  auto graph = std::make_shared<ContextGraph>(
      std::vector<std::vector<int32_t>>{{2, 1}}, 1.0f);
  auto results = Decode(logits, 1, 3, 4, 3, graph);
  EXPECT_EQ(results[0].tokens, (std::vector<int64_t>{1}));
}

}  // namespace sherpa_onnx
