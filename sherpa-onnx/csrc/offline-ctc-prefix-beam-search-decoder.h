// sherpa-onnx/csrc/offline-ctc-prefix-beam-search-decoder.h
//
// Copyright (c) 2026

#ifndef SHERPA_ONNX_CSRC_OFFLINE_CTC_PREFIX_BEAM_SEARCH_DECODER_H_
#define SHERPA_ONNX_CSRC_OFFLINE_CTC_PREFIX_BEAM_SEARCH_DECODER_H_

#include <cstdint>
#include <vector>

#include "sherpa-onnx/csrc/context-graph.h"
#include "sherpa-onnx/csrc/offline-ctc-decoder.h"

namespace sherpa_onnx {

class OfflineCtcPrefixBeamSearchDecoder : public OfflineCtcDecoder {
 public:
  OfflineCtcPrefixBeamSearchDecoder(int32_t blank_id, int32_t beam_size,
                                    int32_t top_k,
                                    ContextGraphPtr context_graph = nullptr);

  std::vector<OfflineCtcDecoderResult> Decode(
      Ort::Value log_probs, Ort::Value log_probs_length) override;

 private:
  int32_t blank_id_;
  int32_t beam_size_;
  int32_t top_k_;
  ContextGraphPtr context_graph_;
};

}  // namespace sherpa_onnx

#endif  // SHERPA_ONNX_CSRC_OFFLINE_CTC_PREFIX_BEAM_SEARCH_DECODER_H_
