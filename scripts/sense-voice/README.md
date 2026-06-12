# Introduction

This directory contains models converted from
https://github.com/FunAudioLLM/SenseVoice

The pseudo-streaming and hotword exploration was also informed by
https://github.com/pengzhendong/streaming-sensevoice. This repository does not
copy its Python implementation; the decoder here is implemented in the
sherpa-onnx C++ CTC path and reuses sherpa-onnx's ContextGraph.

## CTC hotword decoding

SenseVoice can use the existing offline recognizer interface with
`modified_beam_search`. The model, tokens, stream input, and recognition result
types are unchanged; only the internal CTC decoder is selected differently.

```bash
./build/bin/sherpa-onnx-offline \
  --sense-voice-model=/path/to/model.int8.onnx \
  --tokens=/path/to/tokens.txt \
  --decoding-method=modified_beam_search \
  --max-active-paths=8 \
  --hotwords-file=./scripts/sense-voice/hotwords.txt \
  --hotwords-score=0.5 \
  /path/to/test.wav
```

Each non-comment line in the hotwords file contains a phrase and an optional
weight:

```text
Jarvis 3.0
React Native 2.0
贾维斯 3.0
```

The existing `phrase :2.0` score syntax is also accepted. SenseVoice hotwords
are converted to token ID sequences from `tokens.txt`, and matching is applied
inside CTC prefix beam search rather than as a final string replacement. ASCII
hotwords are matched case-insensitively; the output casing still comes from the
winning model tokens.

The PC validation for the 2024-07-17 int8 model used ONNX Runtime 1.24.3.
The 1.24.4 static Linux package crashed while loading this model before either
decoder ran, so use a shared 1.24.3 runtime when reproducing the test.

Run the greedy/hotword comparison demo with:

```bash
./scripts/sense-voice/run-ctc-hotword-demo.sh /path/to/model-dir /path/to/test.wav
```
