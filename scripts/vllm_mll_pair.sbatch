#!/bin/bash
#SBATCH --job-name=swf-pair
#SBATCH --partition=allnodes
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --output=/datastor2/jdr/Projects/story-writing-feedback/logs/vllm_mll_pair_%j.log
#
# One mll job with up to two vLLM servers on separate GPUs: the fixed EDITOR model (always) and
# the AUTHOR model (optional: omitted for API authors, or when the author is the editor model).
# Waits until both are healthy, runs one pipeline command, then stops both.
#
# Required (no defaults, so every job states them):
#   EDITOR_MODEL EDITOR_REVISION EDITOR_TP EDITOR_REASONING_PARSER
#   MAX_MODEL_LEN GENERATION_CONFIG VLLM_ENV
# Optional (an open author on its own server):
#   AUTHOR_MODEL AUTHOR_REVISION AUTHOR_TP AUTHOR_REASONING_PARSER
# Optional: EDITOR_EXTRA_ARGS, extra vLLM flags for the editor server only (e.g. --enforce-eager,
#   for diagnosis). Empty by default: experiment runs use none.
# --gres must request exactly AUTHOR_TP + EDITOR_TP GPUs (the job checks). The author gets the
# first AUTHOR_TP GPUs, the editor the next EDITOR_TP.
#
# The pipeline command finds the servers at $SWF_VLLM_BASE_URL (author; empty if no author
# server) and $SWF_EDITOR_BASE_URL (editor). Its exit code is the job's exit code.
set -euo pipefail
source /datastor2/jdr/Projects/story-writing-feedback/scripts/mll_env.sh  # nothing in the home directory

REPO=/datastor2/jdr/Projects/story-writing-feedback
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# Count CUDA-graph memory when sizing the KV cache. Without it, Qwen3.8-27B on 2 A40s ran out of
# memory while capturing CUDA graphs (job 127325: 12.4 GiB KV cache + an estimated 5.8 GiB of graphs).
# Changes only how many requests fit at once, not the outputs.
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1
export HF_HOME=/datastor2/jdr/.cache/huggingface
export HF_HUB_OFFLINE=1  # weights must already be downloaded; never fetch inside a job
export TMPDIR=/datastor2/jdr/tmp
check_no_home

# Loading from /datastor2 is slow (Gemma-4 alone took ~22 min in job 127308), and this job loads two models.
HEALTH_TIMEOUT_S=${HEALTH_TIMEOUT_S:-5400}
HEALTH_POLL_S=10
STOP_GRACE_S=60
PORT_BASE=20000
PORT_SPAN=19000

die() { echo "FATAL: $*" >&2; exit 1; }
for v in EDITOR_MODEL EDITOR_REVISION EDITOR_TP EDITOR_REASONING_PARSER MAX_MODEL_LEN GENERATION_CONFIG VLLM_ENV; do
  [[ -n ${!v:-} ]] || die "$v is not set"
done
[[ $GENERATION_CONFIG == auto || $GENERATION_CONFIG == vllm ]] || die "GENERATION_CONFIG must be auto or vllm"
[[ $# -gt 0 ]] || die "no pipeline command given"
[[ -x $VLLM_ENV/bin/python ]] || die "$VLLM_ENV/bin/python not found"
command -v ss >/dev/null || die "ss (iproute2) not found; the health check needs it"
AUTHOR_MODEL=${AUTHOR_MODEL:-}
AUTHOR_TP=${AUTHOR_TP:-0}
if [[ -n $AUTHOR_MODEL ]]; then
  for v in AUTHOR_REVISION AUTHOR_TP AUTHOR_REASONING_PARSER; do [[ -n ${!v:-} ]] || die "$v is not set"; done
  [[ $AUTHOR_MODEL != "$EDITOR_MODEL" ]] || die "author == editor: omit AUTHOR_MODEL and use the editor server for both"
fi

N_GPUS=$(nvidia-smi -L | wc -l)
(( N_GPUS == AUTHOR_TP + EDITOR_TP )) || die "job has $N_GPUS GPU(s); needs AUTHOR_TP + EDITOR_TP = $((AUTHOR_TP + EDITOR_TP))"
ALL_GPUS=$(seq -s, 0 $((N_GPUS - 1)))
EDITOR_GPUS=$(seq -s, "$AUTHOR_TP" $((N_GPUS - 1)))
AUTHOR_GPUS=""
(( AUTHOR_TP == 0 )) || AUTHOR_GPUS=$(seq -s, 0 $((AUTHOR_TP - 1)))
# Map logical indices onto the GPUs Slurm gave this job.
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
  IFS=, read -r -a SLURM_GPUS <<< "$CUDA_VISIBLE_DEVICES"
  pick() { local out=() i; for i in ${1//,/ }; do out+=("${SLURM_GPUS[$i]}"); done; (IFS=,; echo "${out[*]}"); }
  EDITOR_GPUS=$(pick "$EDITOR_GPUS")
  [[ -z $AUTHOR_GPUS ]] || AUTHOR_GPUS=$(pick "$AUTHOR_GPUS")
fi

export PATH=$VLLM_ENV/bin:$PATH
export LD_LIBRARY_PATH=/datastor2/jdr/miniforge3/lib:${LD_LIBRARY_PATH:-}
mkdir -p "$REPO/logs" "$TMPDIR"
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
# Two ports per job, never shared with the job before or after it (consecutive ids can share a node).
EDITOR_PORT=$((PORT_BASE + 2 * (SLURM_JOB_ID % (PORT_SPAN / 2))))
AUTHOR_PORT=$((EDITOR_PORT + 1))

echo "=== $(date -Is) job $SLURM_JOB_ID on $(hostname)"
nvidia-smi -L
echo "vllm_env=$VLLM_ENV vllm=$("$VLLM_ENV/bin/python" -c 'import importlib.metadata as m; print(m.version("vllm"))')"
echo "editor model=$EDITOR_MODEL revision=$EDITOR_REVISION tp=$EDITOR_TP gpus=$EDITOR_GPUS port=$EDITOR_PORT parser=$EDITOR_REASONING_PARSER"
echo "author model=${AUTHOR_MODEL:-(none: API author, or same as editor)} revision=${AUTHOR_REVISION:-} tp=$AUTHOR_TP gpus=$AUTHOR_GPUS port=$AUTHOR_PORT"
echo "max_model_len=$MAX_MODEL_LEN generation_config=$GENERATION_CONFIG gpu_mem_util=$GPU_MEM_UTIL (all GPUs: $ALL_GPUS)"
EDITOR_EXTRA_ARGS=${EDITOR_EXTRA_ARGS:-}
echo "editor extra args: ${EDITOR_EXTRA_ARGS:-(none)}"
echo "pipeline command: $*"

PIDS=()
start_server() {  # name model revision tp parser gpus port [extra vLLM args...]
  local name=$1 model=$2 revision=$3 tp=$4 parser=$5 gpus=$6 port=$7
  shift 7
  local args=(-m vllm.entrypoints.openai.api_server --model "$model" --revision "$revision"
    --served-model-name "$model" --host 127.0.0.1 --port "$port" --tensor-parallel-size "$tp"
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL"
    --generation-config "$GENERATION_CONFIG")
  [[ $parser == none ]] || args+=(--reasoning-parser "$parser")
  args+=("$@")
  printf '%s server command: CUDA_VISIBLE_DEVICES=%s' "$name" "$gpus"; printf ' %q' "$VLLM_ENV/bin/python" "${args[@]}"; echo
  CUDA_VISIBLE_DEVICES=$gpus "$VLLM_ENV/bin/python" "${args[@]}" > "$REPO/logs/vllm_mll_pair_${SLURM_JOB_ID}_$name.log" 2>&1 &
  PIDS+=($!)
}
stop_servers() {
  local pid
  for pid in "${PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for _ in $(seq "$STOP_GRACE_S"); do
    local alive=0; for pid in "${PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
    (( alive )) || return 0; sleep 1
  done
  for pid in "${PIDS[@]}"; do kill -KILL "$pid" 2>/dev/null || true; done
}
trap stop_servers EXIT

# shellcheck disable=SC2086  # EDITOR_EXTRA_ARGS is a list of flags, split on spaces on purpose
start_server editor "$EDITOR_MODEL" "$EDITOR_REVISION" "$EDITOR_TP" "$EDITOR_REASONING_PARSER" "$EDITOR_GPUS" "$EDITOR_PORT" $EDITOR_EXTRA_ARGS
[[ -z $AUTHOR_MODEL ]] || start_server author "$AUTHOR_MODEL" "$AUTHOR_REVISION" "$AUTHOR_TP" "$AUTHOR_REASONING_PARSER" "$AUTHOR_GPUS" "$AUTHOR_PORT"

wait_healthy() {  # name port pid model
  local deadline=$((SECONDS + HEALTH_TIMEOUT_S))
  # Healthy = our process is alive, owns the listening socket on the port, and the port serves
  # our model (so another job's server on a clashing port is never mistaken for ours).
  until kill -0 "$3" 2>/dev/null && ss -ltnp "sport = :$2" 2>/dev/null | grep -q "pid=$3," \
      && curl -sf "http://127.0.0.1:$2/health" >/dev/null \
      && curl -sf "http://127.0.0.1:$2/v1/models" | grep -qF "\"$4\""; do
    kill -0 "$3" 2>/dev/null || { tail -n 60 "$REPO/logs/vllm_mll_pair_${SLURM_JOB_ID}_$1.log" >&2; die "$1 server exited before becoming healthy"; }
    (( SECONDS < deadline )) || { tail -n 60 "$REPO/logs/vllm_mll_pair_${SLURM_JOB_ID}_$1.log" >&2; die "$1 server not healthy after ${HEALTH_TIMEOUT_S}s"; }
    sleep "$HEALTH_POLL_S"
  done
  echo "=== $(date -Is) $1 server healthy on port $2"
}
wait_healthy editor "$EDITOR_PORT" "${PIDS[0]}" "$EDITOR_MODEL"
[[ -z $AUTHOR_MODEL ]] || wait_healthy author "$AUTHOR_PORT" "${PIDS[1]}" "$AUTHOR_MODEL"

export SWF_EDITOR_BASE_URL=http://127.0.0.1:$EDITOR_PORT/v1
if [[ -n $AUTHOR_MODEL ]]; then export SWF_VLLM_BASE_URL=http://127.0.0.1:$AUTHOR_PORT/v1
else export SWF_VLLM_BASE_URL=""; fi

cd "$REPO"
set +e
"$@"
STATUS=$?
set -e
echo "=== $(date -Is) pipeline command exited with $STATUS"
exit "$STATUS"
