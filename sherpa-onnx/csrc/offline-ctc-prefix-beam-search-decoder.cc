// sherpa-onnx/csrc/offline-ctc-prefix-beam-search-decoder.cc
//
// Copyright (c) 2026

#include "sherpa-onnx/csrc/offline-ctc-prefix-beam-search-decoder.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include "sherpa-onnx/csrc/macros.h"

namespace sherpa_onnx {
namespace {

constexpr float kLogZero = -std::numeric_limits<float>::infinity();

float LogAdd(float a, float b) {
  if (a == kLogZero) return b;
  if (b == kLogZero) return a;
  float m = std::max(a, b);
  return m + std::log(std::exp(a - m) + std::exp(b - m));
}

struct PrefixState {
  float p_blank = kLogZero;
  float p_non_blank = kLogZero;
  float context_score = 0;
  const ContextState *context_state = nullptr;
  std::vector<int32_t> timestamps;
  bool metadata_initialized = false;
};

using Prefix = std::vector<int64_t>;
using Beam = std::map<Prefix, PrefixState>;

float AcousticScore(const PrefixState &s) {
  return LogAdd(s.p_blank, s.p_non_blank);
}

float SearchScore(const PrefixState &s) {
  return AcousticScore(s) + s.context_score;
}

void UpdateMetadata(float context_score, const ContextState *context_state,
                    const std::vector<int32_t> &timestamps,
                    PrefixState *dst) {
  if (!dst->metadata_initialized ||
      std::lexicographical_compare(
          timestamps.begin(), timestamps.end(), dst->timestamps.begin(),
          dst->timestamps.end())) {
    dst->context_score = context_score;
    dst->context_state = context_state;
    dst->timestamps = timestamps;
    dst->metadata_initialized = true;
  }
}

std::vector<int32_t> GetTopTokens(const float *logits, int32_t vocab_size,
                                  int32_t top_k, int32_t blank_id) {
  int32_t k = std::min(top_k, vocab_size);
  std::vector<int32_t> ids(vocab_size);
  std::iota(ids.begin(), ids.end(), 0);
  std::partial_sort(ids.begin(), ids.begin() + k, ids.end(),
                    [logits](int32_t a, int32_t b) {
                      return logits[a] > logits[b];
                    });
  ids.resize(k);

  if (std::find(ids.begin(), ids.end(), blank_id) == ids.end()) {
    ids.push_back(blank_id);
  }
  return ids;
}

float LogSoftmaxNormalizer(const float *logits, int32_t vocab_size) {
  float max_logit = *std::max_element(logits, logits + vocab_size);
  float sum = 0;
  for (int32_t i = 0; i != vocab_size; ++i) {
    sum += std::exp(logits[i] - max_logit);
  }
  return max_logit + std::log(sum);
}

}  // namespace

OfflineCtcPrefixBeamSearchDecoder::OfflineCtcPrefixBeamSearchDecoder(
    int32_t blank_id, int32_t beam_size, int32_t top_k,
    ContextGraphPtr context_graph)
    : blank_id_(blank_id),
      beam_size_(beam_size),
      top_k_(top_k),
      context_graph_(std::move(context_graph)) {
  SHERPA_ONNX_CHECK_GT(beam_size_, 0);
  SHERPA_ONNX_CHECK_GT(top_k_, 0);
}

std::vector<OfflineCtcDecoderResult>
OfflineCtcPrefixBeamSearchDecoder::Decode(Ort::Value log_probs,
                                          Ort::Value log_probs_length) {
  std::vector<int64_t> shape = log_probs.GetTensorTypeAndShapeInfo().GetShape();
  SHERPA_ONNX_CHECK_EQ(shape.size(), 3);

  int32_t batch_size = static_cast<int32_t>(shape[0]);
  int32_t num_frames = static_cast<int32_t>(shape[1]);
  int32_t vocab_size = static_cast<int32_t>(shape[2]);
  SHERPA_ONNX_CHECK_GE(blank_id_, 0);
  SHERPA_ONNX_CHECK_LT(blank_id_, vocab_size);

  const float *all_logits = log_probs.GetTensorData<float>();
  const int64_t *lengths = log_probs_length.GetTensorData<int64_t>();

  std::vector<OfflineCtcDecoderResult> results;
  results.reserve(batch_size);

  for (int32_t b = 0; b != batch_size; ++b) {
    Beam beam;
    PrefixState initial;
    initial.p_blank = 0;
    initial.context_state =
        context_graph_ ? context_graph_->Root() : nullptr;
    initial.metadata_initialized = true;
    beam.emplace(Prefix{}, std::move(initial));

    int32_t valid_frames = static_cast<int32_t>(
        std::min<int64_t>(std::max<int64_t>(lengths[b], 0), num_frames));
    const float *batch_logits =
        all_logits + b * num_frames * vocab_size;

    for (int32_t t = 0; t != valid_frames; ++t) {
      const float *frame = batch_logits + t * vocab_size;
      float normalizer = LogSoftmaxNormalizer(frame, vocab_size);
      std::vector<int32_t> top_tokens =
          GetTopTokens(frame, vocab_size, top_k_, blank_id_);
      Beam next;

      for (const auto &item : beam) {
        const Prefix &prefix = item.first;
        const PrefixState &state = item.second;
        float total = AcousticScore(state);

        for (int32_t token : top_tokens) {
          float token_log_prob = frame[token] - normalizer;

          if (token == blank_id_) {
            PrefixState &dst = next[prefix];
            dst.p_blank =
                LogAdd(dst.p_blank, total + token_log_prob);
            UpdateMetadata(state.context_score, state.context_state,
                           state.timestamps, &dst);
            continue;
          }

          bool repeated = !prefix.empty() && prefix.back() == token;
          if (repeated && state.p_non_blank != kLogZero) {
            PrefixState &same = next[prefix];
            same.p_non_blank = LogAdd(
                same.p_non_blank, state.p_non_blank + token_log_prob);
            UpdateMetadata(state.context_score, state.context_state,
                           state.timestamps, &same);
          }

          float source_prob = repeated ? state.p_blank : total;
          if (source_prob == kLogZero) continue;

          Prefix extended = prefix;
          extended.push_back(token);
          PrefixState &dst = next[extended];
          dst.p_non_blank =
              LogAdd(dst.p_non_blank, source_prob + token_log_prob);

          float context_score = state.context_score;
          const ContextState *context_state = state.context_state;
          if (context_graph_) {
            auto context_result =
                context_graph_->ForwardOneStep(context_state, token);
            context_score += std::get<0>(context_result);
            context_state = std::get<1>(context_result);
          }
          std::vector<int32_t> timestamps = state.timestamps;
          timestamps.push_back(t);
          UpdateMetadata(context_score, context_state, timestamps, &dst);
        }
      }

      std::vector<Beam::iterator> ranked;
      ranked.reserve(next.size());
      for (auto it = next.begin(); it != next.end(); ++it) {
        ranked.push_back(it);
      }
      int32_t keep =
          std::min<int32_t>(beam_size_, static_cast<int32_t>(ranked.size()));
      std::partial_sort(
          ranked.begin(), ranked.begin() + keep, ranked.end(),
          [](const Beam::iterator &a, const Beam::iterator &b) {
            return SearchScore(a->second) > SearchScore(b->second);
          });

      Beam pruned;
      for (int32_t i = 0; i != keep; ++i) {
        pruned.emplace(ranked[i]->first, std::move(ranked[i]->second));
      }
      beam = std::move(pruned);
    }

    const Beam::value_type *best = nullptr;
    float best_score = kLogZero;
    for (const auto &item : beam) {
      float score = SearchScore(item.second);
      if (context_graph_) {
        score += context_graph_->Finalize(item.second.context_state).first;
      }
      if (best == nullptr || score > best_score) {
        best = &item;
        best_score = score;
      }
    }

    OfflineCtcDecoderResult result;
    if (best != nullptr) {
      result.tokens.assign(best->first.begin(), best->first.end());
      result.timestamps = best->second.timestamps;
    }
    results.push_back(std::move(result));
  }

  return results;
}

}  // namespace sherpa_onnx
