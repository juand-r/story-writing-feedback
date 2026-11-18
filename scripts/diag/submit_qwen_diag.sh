#!/bin/bash
# From Spark: sync the committed code to mll and submit one part of the Qwen word-salad diagnosis.
#   env      : CPU job, build .venv-mll-tf58 (vllm 0.19.1 + transformers 5.8.0)
#   compare  : CPU job, compare the two environments' view of Qwen (needs env)
#   main | serial | eager | tf58 : GPU jobs (2 A40s), see scripts/diag/qwen_diag_job.sh
# Usage (project root): scripts/diag/submit_qwen_diag.sh <part> [--after <jobid>]
set -euo pipefail
cd "$(dirname "$0")/../.."
REMOTE=/datastor2/jdr/Projects/story-writing-feedback
rev() { awk -F'\t' -v m="$1" '$1 == m {r = $2} END {print r}' docs/models.lock; }
PART=${1:?part}
DEPENDENCY=""
if [[ ${2:-} == --after ]]; then DEPENDENCY="--dependency=afterok:${3:?--after needs a job id}"; fi
scripts/sync_to_mll.sh
raca ssh mll "mkdir -p $REMOTE/outputs/diag-qwen-degeneration"
case "$PART" in
  env) raca ssh mll "cd $REMOTE && ENV_NAME=.venv-mll-tf58 TRANSFORMERS_VERSION=5.8.0 sbatch --job-name=swf-setup-tf58 $DEPENDENCY scripts/setup_mll_env.sbatch"; exit ;;
  compare) raca ssh mll "cd $REMOTE && sbatch $DEPENDENCY scripts/diag/compare_hf_versions.sbatch"; exit ;;
  main|serial) ENV_DIR=$REMOTE/.venv-mll; EXTRA="" ;;
  eager) ENV_DIR=$REMOTE/.venv-mll; EXTRA="--enforce-eager" ;;
  tf58) ENV_DIR=$REMOTE/.venv-mll-tf58; EXTRA="" ;;
  *) echo "usage: $0 env|compare|main|serial|eager|tf58 [--after <jobid>]" >&2; exit 2 ;;
esac
MODEL=Qwen/Qwen3.8-27B; REVISION=$(rev "$MODEL")
[[ -n $REVISION ]] || { echo "FATAL: no revision for $MODEL in docs/models.lock" >&2; exit 1; }
# Same server settings as canary v2 (scripts/canary-v2/submit_mll.sh), plus EDITOR_EXTRA_ARGS.
raca ssh mll "cd $REMOTE && \
  EDITOR_MODEL=$MODEL EDITOR_REVISION=$REVISION EDITOR_TP=2 EDITOR_REASONING_PARSER=qwen3 \
  EDITOR_EXTRA_ARGS='$EXTRA' MAX_MODEL_LEN=32768 GENERATION_CONFIG=vllm VLLM_ENV=$ENV_DIR \
  sbatch --job-name=swf-diag-$PART --time=06:00:00 --gres=gpu:nvidia-A40:2 $DEPENDENCY \
  scripts/vllm_mll_pair.sbatch bash scripts/diag/qwen_diag_job.sh $PART"
