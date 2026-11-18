#!/bin/bash
#SBATCH --job-name=swf-vllm
#SBATCH --partition=allnodes
#SBATCH --gres=gpu:nvidia-A40:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/datastor2/jdr/Projects/story-writing-feedback/logs/vllm_mll_%j.log
#
# One mll job: start a vLLM OpenAI-compatible server on the compute node, wait until it
# is healthy, run one pipeline command against it, then stop the server.
#
# The GPU count in --gres must equal TP (tensor parallel size); the job checks this.
# Choices per model (A40 = 48 GB; 8 per node on allnodes):
#   meta-llama/Llama-3.1-8B-Instruct  TP=1  --gres=gpu:nvidia-A40:1  (16 GB of weights)
#   google/gemma-4-31B-it             TP=4  --gres=gpu:nvidia-A40:4  (62.5 GB; 15.6 GB/GPU,
#                                     ~25 GB/GPU left for the KV cache at 0.90. TP=2 would
#                                     leave ~12 GB/GPU; 32 heads / 16 KV heads divide by 4)
#   Qwen/Qwen3.8-27B, Hemmingway-1    TP=2  --gres=gpu:nvidia-A40:2  (55.6 / 53.8 GB; 24 heads,
#                                     4 KV heads divide by 2), if they are ever run here
#
# Usage (from the repository root on mll, /datastor2/jdr/Projects/story-writing-feedback):
#   MODEL=meta-llama/Llama-3.1-8B-Instruct REVISION=0e9e39f249a16976918f6564b8830bc894c89659 \
#   TP=1 MAX_MODEL_LEN=131072 REASONING_PARSER=none GENERATION_CONFIG=auto \
#   VLLM_ENV=/path/to/env-with-vllm \
#   sbatch --gres=gpu:nvidia-A40:1 scripts/vllm_mll.sbatch <pipeline command...>
#
# The pipeline command finds the server at $SWF_VLLM_BASE_URL (http://127.0.0.1:<port>/v1)
# and the served model name at $SWF_VLLM_MODEL. Its exit code is the job's exit code.
# HF uploads must not happen inside the pipeline command's vLLM process (there is none:
# vLLM runs as a separate server process here).
set -euo pipefail
source /datastor2/jdr/Projects/story-writing-feedback/scripts/mll_env.sh  # nothing in the home directory

REPO=/datastor2/jdr/Projects/story-writing-feedback
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HOME=/datastor2/jdr/.cache/huggingface  # the Gemma-4 and Llama weights are here
export HF_HUB_OFFLINE=1  # weights must already be downloaded; never fetch inside a job
export TMPDIR=/datastor2/jdr/tmp
check_no_home  # from mll_env.sh: stop if any cache/config location points into $HOME

HEALTH_TIMEOUT_S=${HEALTH_TIMEOUT_S:-2400}
HEALTH_POLL_S=10
STOP_GRACE_S=60
PORT_BASE=20000
PORT_SPAN=20000

die() { echo "FATAL: $*" >&2; exit 1; }

# Required settings: no defaults, so that every job states them.
for v in MODEL REVISION TP MAX_MODEL_LEN REASONING_PARSER GENERATION_CONFIG VLLM_ENV; do
  [[ -n ${!v:-} ]] || die "$v is not set"
done
[[ $GENERATION_CONFIG == auto || $GENERATION_CONFIG == vllm ]] || die "GENERATION_CONFIG must be auto or vllm"
[[ $# -gt 0 ]] || die "no pipeline command given"
[[ -x $VLLM_ENV/bin/python ]] || die "$VLLM_ENV/bin/python not found"

SERVED_NAME=${SERVED_NAME:-$MODEL}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
# A port derived from the job id, so two jobs on one node do not collide.
PORT=${PORT:-$((PORT_BASE + SLURM_JOB_ID % PORT_SPAN))}

N_GPUS=$(nvidia-smi -L | wc -l)
[[ $N_GPUS -eq $TP ]] || die "TP=$TP but the job has $N_GPUS GPU(s); submit with --gres=gpu:nvidia-A40:$TP"

# The conda env's own python is called directly (no `conda activate`, which can write
# under ~). Older cluster nodes need a newer libstdc++ for conda's Python (same fix as
# the analytic-combinatorics-llm canary job).
export PATH=$VLLM_ENV/bin:$PATH
export LD_LIBRARY_PATH=/datastor2/jdr/miniforge3/lib:${LD_LIBRARY_PATH:-}

mkdir -p "$REPO/logs" "$TMPDIR"
SERVER_LOG=$REPO/logs/vllm_mll_server_${SLURM_JOB_ID}.log

echo "=== $(date -Is) job $SLURM_JOB_ID on $(hostname)"
nvidia-smi -L
echo "model=$MODEL revision=$REVISION served_name=$SERVED_NAME tp=$TP max_model_len=$MAX_MODEL_LEN"
echo "gpu_mem_util=$GPU_MEM_UTIL reasoning_parser=$REASONING_PARSER generation_config=$GENERATION_CONFIG port=$PORT"
# Read the version from package metadata: importing vllm itself would initialize CUDA here.
echo "vllm_env=$VLLM_ENV vllm=$("$VLLM_ENV/bin/python" -c 'import importlib.metadata as m; print(m.version("vllm"))')"
echo "pipeline command: $*"

SERVER_ARGS=(
  -m vllm.entrypoints.openai.api_server
  --model "$MODEL"
  --revision "$REVISION"
  --served-model-name "$SERVED_NAME"
  --host 127.0.0.1 --port "$PORT"
  --tensor-parallel-size "$TP"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --generation-config "$GENERATION_CONFIG"
)
[[ $REASONING_PARSER == none ]] || SERVER_ARGS+=(--reasoning-parser "$REASONING_PARSER")
# Extra server flags, space-separated, e.g. VLLM_EXTRA_ARGS="--seed 0"
read -r -a EXTRA <<< "${VLLM_EXTRA_ARGS:-}"
SERVER_ARGS+=(${EXTRA[@]+"${EXTRA[@]}"})  # safe for an empty array under set -u on bash < 4.4
printf 'server command:'; printf ' %q' "$VLLM_ENV/bin/python" "${SERVER_ARGS[@]}"; echo

"$VLLM_ENV/bin/python" "${SERVER_ARGS[@]}" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

stop_server() {
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "=== $(date -Is) stopping vLLM server (pid $SERVER_PID)"
    kill -TERM "$SERVER_PID"
    for _ in $(seq "$STOP_GRACE_S"); do
      kill -0 "$SERVER_PID" 2>/dev/null || return 0
      sleep 1
    done
    echo "server did not stop after ${STOP_GRACE_S}s; killing it" >&2
    kill -KILL "$SERVER_PID" 2>/dev/null || true
  fi
}
trap stop_server EXIT

deadline=$((SECONDS + HEALTH_TIMEOUT_S))
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
  kill -0 "$SERVER_PID" 2>/dev/null || { tail -n 60 "$SERVER_LOG" >&2; die "vLLM server exited before becoming healthy"; }
  (( SECONDS < deadline )) || { tail -n 60 "$SERVER_LOG" >&2; die "vLLM server not healthy after ${HEALTH_TIMEOUT_S}s"; }
  sleep "$HEALTH_POLL_S"
done
echo "=== $(date -Is) server healthy; server log: $SERVER_LOG"

export SWF_VLLM_BASE_URL=http://127.0.0.1:$PORT/v1
export SWF_VLLM_MODEL=$SERVED_NAME
export SWF_MODEL_REVISION=$REVISION

cd "$REPO"
set +e
"$@"
STATUS=$?
set -e
echo "=== $(date -Is) pipeline command exited with $STATUS"
exit "$STATUS"
