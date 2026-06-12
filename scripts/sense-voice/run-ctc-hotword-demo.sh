#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  run-ctc-hotword-demo.sh MODEL_DIR WAV_FILE

Environment variables:
  SHERPA_ONNX_OFFLINE  Path to sherpa-onnx-offline
                       Default: <repo>/build/bin/sherpa-onnx-offline
  HOTWORDS_FILE        UTF-8 hotword file
                       Default: <repo>/scripts/sense-voice/hotwords.txt
  MAX_ACTIVE_PATHS     CTC beam size. Default: 8
  HOTWORDS_SCORE       Global hotword score. Default: 0.5

The script first runs greedy CTC decoding, then runs CTC prefix beam search
with hotwords so the two results can be compared directly.
EOF
}

if [[ $# -ne 2 ]]; then
  usage
  exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)

model_dir=$1
wav_file=$2
recognizer=${SHERPA_ONNX_OFFLINE:-"$repo_root/build/bin/sherpa-onnx-offline"}
hotwords_file=${HOTWORDS_FILE:-"$script_dir/hotwords.txt"}
max_active_paths=${MAX_ACTIVE_PATHS:-8}
hotwords_score=${HOTWORDS_SCORE:-0.5}
model="$model_dir/model.int8.onnx"
tokens="$model_dir/tokens.txt"

for required_file in "$recognizer" "$model" "$tokens" "$wav_file" "$hotwords_file"; do
  if [[ ! -f "$required_file" ]]; then
    echo "Missing required file: $required_file" >&2
    exit 1
  fi
done

echo "Model:    $model"
echo "Tokens:   $tokens"
echo "Audio:    $wav_file"
echo "Hotwords: $hotwords_file"
echo

echo "========== greedy_search =========="
"$recognizer" \
  --sense-voice-model="$model" \
  --tokens="$tokens" \
  --decoding-method=greedy_search \
  "$wav_file"

echo
echo "========== modified_beam_search + hotwords =========="
"$recognizer" \
  --sense-voice-model="$model" \
  --tokens="$tokens" \
  --decoding-method=modified_beam_search \
  --max-active-paths="$max_active_paths" \
  --hotwords-file="$hotwords_file" \
  --hotwords-score="$hotwords_score" \
  "$wav_file"
