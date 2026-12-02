#!/bin/sh
# llama-server launcher for Ternary-Bonsai-2.5-27B-GGUF on NVIDIA.
# GPUWorks injects the GPUWORKS_* values through the template's manual_command;
# the defaults below only support a local smoke test.
set -eu

MODEL_PATH="${GPUWORKS_MODEL_PATH:-/model}"
HOST="${GPUWORKS_API_HOST:-0.0.0.0}"
PORT="${GPUWORKS_API_PORT:-8080}"
SERVED_NAME="${GPUWORKS_SERVED_MODEL_NAME:-bonsai}"
CTX="${BONSAI_CTX:-16384}"
NGL="${BONSAI_NGL:-99}"
SPECULATIVE="${BONSAI_SPECULATIVE:-1}"

# Registration locks one GGUF via subfolder; find() tolerates repo-relative paths.
MODEL=$(find "$MODEL_PATH" -maxdepth 2 -type f -name '*PTQ1_0-mtp.gguf' -print -quit 2>/dev/null || true)
if [ -z "$MODEL" ]; then
  MODEL=$(find "$MODEL_PATH" -maxdepth 2 -type f -name '*PTQ1_0.gguf' -print -quit 2>/dev/null || true)
  SPECULATIVE=0
fi
if [ -z "$MODEL" ]; then
  echo "No PTQ1_0 GGUF found under $MODEL_PATH" >&2
  exit 1
fi

# Optional projector; only present if a second weight component was mounted.
MMPROJ=$(find "$MODEL_PATH" -maxdepth 2 -type f -name '*mmproj*.gguf' -print -quit 2>/dev/null || true)

set -- \
  -m "$MODEL" \
  --host "$HOST" --port "$PORT" \
  --alias "$SERVED_NAME" \
  -ngl "$NGL" -fa on -c "$CTX" -np 1 \
  --jinja --metrics \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0

# Built-in MTP draft head: ~1.5-1.8x decode on CUDA, output identical to plain decoding.
if [ "$SPECULATIVE" = "1" ]; then
  set -- \
    --spec-type draft-mtp \
    --spec-draft-n-min 0 \
    --spec-draft-n-max 3 \
    --spec-draft-p-min 0.1 \
    "$@"
fi

if [ -n "$MMPROJ" ]; then
  set -- --mmproj "$MMPROJ" "$@"
fi

exec llama-server "$@"
