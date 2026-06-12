// sherpa-onnx/csrc/sense-voice-hotwords-test.cc
//
// Copyright (c) 2026

#include "sherpa-onnx/csrc/sense-voice-hotwords.h"

#include <sstream>
#include <vector>

#include "gtest/gtest.h"

namespace sherpa_onnx {

TEST(SenseVoiceHotwords, EncodesRawTextAndWeights) {
  std::string symbols =
      "<unk> 0\n"
      "J 1\n"
      "ar 2\n"
      "vis 3\n"
      "▁J 4\n"
      "j 5\n"
      "▁j 6\n"
      "贾 7\n"
      "维 8\n"
      "斯 9\n";
  SymbolTable symbol_table(symbols, false);
  std::istringstream is("Jarvis 3.0\n贾维斯 :2.0\n");

  std::vector<std::vector<int32_t>> token_ids;
  std::vector<float> scores;
  EXPECT_TRUE(EncodeSenseVoiceHotwords(is, symbol_table, 0, 0.5f,
                                       &token_ids, &scores));
  EXPECT_FALSE(token_ids.empty());
  EXPECT_EQ(token_ids.size(), scores.size());

  bool found_jarvis = false;
  bool found_lowercase_jarvis = false;
  bool found_chinese = false;
  for (size_t i = 0; i != token_ids.size(); ++i) {
    if (token_ids[i] == std::vector<int32_t>({1, 2, 3}) ||
        token_ids[i] == std::vector<int32_t>({4, 2, 3})) {
      found_jarvis = true;
      EXPECT_FLOAT_EQ(scores[i], 1.5f);
    }
    if (token_ids[i] == std::vector<int32_t>({5, 2, 3}) ||
        token_ids[i] == std::vector<int32_t>({6, 2, 3})) {
      found_lowercase_jarvis = true;
      EXPECT_FLOAT_EQ(scores[i], 1.5f);
    }
    if (token_ids[i] == std::vector<int32_t>({7, 8, 9})) {
      found_chinese = true;
      EXPECT_FLOAT_EQ(scores[i], 1.0f);
    }
  }
  EXPECT_TRUE(found_jarvis);
  EXPECT_TRUE(found_lowercase_jarvis);
  EXPECT_TRUE(found_chinese);
}

}  // namespace sherpa_onnx
