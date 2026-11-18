#!/bin/bash
# CPU job: compare how the two mll environments (transformers 5.5.4 vs 5.8.0) present Qwen3.8-27B
# to vLLM (config, tokenizer, chat-template prompts), and print the differences.
# Usage (from the project copy on mll, after both environments exist):
#   sbatch scripts/diag/compare_hf_versions.sbatch
#SBATCH --job-name=swf-diag-hfcmp
#SBATCH --partition=allnodes
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/datastor2/jdr/Projects/story-writing-feedback/logs/diag_compare_hf_%j.log
set -euo pipefail
PROJECT=/datastor2/jdr/Projects/story-writing-feedback
source "$PROJECT/scripts/mll_env.sh"
export HF_HOME=/datastor2/jdr/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
cd "$PROJECT"
OUT=outputs/diag-qwen-degeneration
for env in .venv-mll .venv-mll-tf58; do
  "$PROJECT/$env/bin/python" scripts/diag/compare_hf_versions.py --prompts configs/diag/qwen-degeneration-prompts.jsonl \
    --out "$OUT/hf-view-${env#.venv-}.json"
done
echo "=== differences (5.5.4 = left, 5.8.0 = right); only the versions line should differ if nothing else changed"
diff "$OUT/hf-view-mll.json" "$OUT/hf-view-mll-tf58.json" && echo "IDENTICAL" || true
