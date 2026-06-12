// sherpa-onnx/csrc/sense-voice-hotwords.h
//
// Copyright (c) 2026

#ifndef SHERPA_ONNX_CSRC_SENSE_VOICE_HOTWORDS_H_
#define SHERPA_ONNX_CSRC_SENSE_VOICE_HOTWORDS_H_

#include <cstdint>
#include <istream>
#include <vector>

#include "sherpa-onnx/csrc/symbol-table.h"

namespace sherpa_onnx {

bool EncodeSenseVoiceHotwords(
    std::istream &is, const SymbolTable &symbol_table, int32_t blank_id,
    float base_score, std::vector<std::vector<int32_t>> *token_ids,
    std::vector<float> *scores);

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_SENSE_VOICE_HOTWORDS_H_
