#!/bin/bash
# Start a vLLM OpenAI-compatible server on the DGX Spark, in NVIDIA's vLLM container.
#
# On the Spark, vLLM runs ONLY in the docker image below (pip vllm does not work on
# this aarch64 / CUDA 13 / GB10 machine). The image holds vLLM 0.17.1 (NVIDIA build
# 0.17.1+a03ca76a.nv26.03) and transformers 4.57.5.
#
# Usage:
#   scripts/vllm_spark.sh --model Qwen/Qwen3.8-27B --max-model-len 65536 \
#       --reasoning-parser qwen3 --generation-config auto [--port 8000] \
#       [--served-name NAME] [--gpu-memory-utilization 0.85] [--revision SHA] \
#       [--dry-run] [-- EXTRA_VLLM_ARGS...]
#
# Required choices (no defaults on purpose):
#   --max-model-len      context length; also the output limit when a request omits max_tokens
#                        (vLLM allows max_model_len - prompt_length tokens).
#   --reasoning-parser   e.g. qwen3 for Qwen3.8 / Hemmingway-1; "none" for models that do not think.
#   --generation-config  "auto" = use the model's generation_config.json defaults for parameters a
#                        request does not send (Qwen3.8: top_k=20); "vllm" = vLLM's neutral defaults.
#
# The model revision is read from docs/models.lock (written by scripts/download_model.py)
# unless --revision is given; the script refuses to start without one. The weights must
# already be in ~/.cache/huggingface (the container runs with HF_HUB_OFFLINE=1).
#
# Writes logs/vllm_spark_<served-name>_<timestamp>.log (server output) and .args (the
# exact command, image id and revision). Waits until GET /health answers, then prints
# how to stop the server.
set -euo pipefail

IMAGE=nvcr.io/nvidia/vllm:26.03-py3
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOCK_FILE=$REPO/docs/models.lock
LOG_DIR=$REPO/logs
HF_CACHE=$HOME/.cache/huggingface
HEALTH_TIMEOUT_S=${HEALTH_TIMEOUT_S:-2400}  # loading 55 GB of weights can take many minutes
HEALTH_POLL_S=10

MODEL="" SERVED_NAME="" PORT=8000 MAX_MODEL_LEN="" GPU_MEM_UTIL=0.85
REASONING_PARSER="" GENERATION_CONFIG="" REVISION="" DRY_RUN=0
EXTRA_ARGS=()

die() { echo "ERROR: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL=$2; shift 2 ;;
    --served-name) SERVED_NAME=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN=$2; shift 2 ;;
    --gpu-memory-utilization) GPU_MEM_UTIL=$2; shift 2 ;;
    --reasoning-parser) REASONING_PARSER=$2; shift 2 ;;
    --generation-config) GENERATION_CONFIG=$2; shift 2 ;;
    --revision) REVISION=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --) shift; EXTRA_ARGS=("$@"); break ;;
    *) die "unknown argument: $1" ;;
  esac
done

[[ -n $MODEL ]] || die "--model is required"
[[ -n $MAX_MODEL_LEN ]] || die "--max-model-len is required"
[[ -n $REASONING_PARSER ]] || die "--reasoning-parser is required (use 'none' for models that do not think)"
[[ $GENERATION_CONFIG == auto || $GENERATION_CONFIG == vllm ]] || die "--generation-config must be 'auto' or 'vllm'"
SERVED_NAME=${SERVED_NAME:-$MODEL}

if [[ -z $REVISION ]]; then
  [[ -f $LOCK_FILE ]] || die "no --revision and no $LOCK_FILE"
  # Last entry for this model wins (the lock file is append-only).
  REVISION=$(awk -F'\t' -v m="$MODEL" '$1 == m {r = $2} END {print r}' "$LOCK_FILE")
  [[ -n $REVISION ]] || die "$MODEL is not in $LOCK_FILE; download it with scripts/download_model.py or pass --revision"
fi

CONTAINER=swf-vllm-$PORT
STAMP=$(date +%Y%m%dT%H%M%S)
SAFE_NAME=${SERVED_NAME//\//__}
LOG=$LOG_DIR/vllm_spark_${SAFE_NAME}_$STAMP.log
ARGS_FILE=$LOG_DIR/vllm_spark_${SAFE_NAME}_$STAMP.args

VLLM_ARGS=(
  vllm serve "$MODEL"
  --revision "$REVISION"
  --served-model-name "$SERVED_NAME"
  --host 0.0.0.0 --port "$PORT"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --generation-config "$GENERATION_CONFIG"
)
[[ $REASONING_PARSER == none ]] || VLLM_ARGS+=(--reasoning-parser "$REASONING_PARSER")
VLLM_ARGS+=("${EXTRA_ARGS[@]}")

DOCKER_ARGS=(
  docker run -d --rm --name "$CONTAINER"
  --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864
  -p "$PORT:$PORT"
  -v "$HF_CACHE:/root/.cache/huggingface"
  -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1
  "$IMAGE"
  "${VLLM_ARGS[@]}"
)

if [[ $DRY_RUN == 1 ]]; then
  printf '%q ' "${DOCKER_ARGS[@]}"; echo
  exit 0
fi

command -v docker >/dev/null || die "docker not found"
if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  die "container $CONTAINER already exists; stop it first: docker stop $CONTAINER"
fi
if curl -s -o /dev/null "http://localhost:$PORT/health"; then
  die "something already answers on port $PORT"
fi
mkdir -p "$LOG_DIR"

{
  echo "date: $(date -Is)"
  echo "host: $(hostname)"
  echo "image: $IMAGE $(docker image inspect --format '{{.Id}}' "$IMAGE")"
  echo "model: $MODEL"
  echo "revision: $REVISION"
  printf 'command: '; printf '%q ' "${DOCKER_ARGS[@]}"; echo
} > "$ARGS_FILE"

"${DOCKER_ARGS[@]}" >/dev/null
docker logs -f "$CONTAINER" > "$LOG" 2>&1 &

echo "Started $CONTAINER ($MODEL @ $REVISION) on port $PORT; log: $LOG"
deadline=$((SECONDS + HEALTH_TIMEOUT_S))
until curl -sf "http://localhost:$PORT/health" >/dev/null; do
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "ERROR: the container exited before becoming healthy. Last log lines:" >&2
    tail -n 40 "$LOG" >&2
    exit 1
  fi
  if (( SECONDS > deadline )); then
    echo "ERROR: not healthy after ${HEALTH_TIMEOUT_S}s; stopping it. Last log lines:" >&2
    tail -n 40 "$LOG" >&2
    docker stop "$CONTAINER" >/dev/null
    exit 1
  fi
  sleep "$HEALTH_POLL_S"
done

echo "Healthy: http://localhost:$PORT/v1 serves '$SERVED_NAME'"
echo "vLLM version: $(curl -s "http://localhost:$PORT/version")"
echo "To stop it: docker stop $CONTAINER"
