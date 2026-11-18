#!/bin/bash
# Build this project's Python environment on mll (vLLM for Gemma-4-31B-it).
#
# CPU-only: installs packages and checks imports; no GPU is needed or used.
# Run from the project copy on mll:
#   cd /datastor2/jdr/Projects/story-writing-feedback && sbatch scripts/setup_mll_env.sbatch
#
# Versions (chosen 2026-11-17):
#   vllm 0.19.1  - has the Gemma4ForConditionalGeneration model code; pins torch 2.10.0,
#                  the torch already used on mll's GPUs by analytic-combinatorics-llm.
#   transformers 5.5.4 - Gemma-4-31B-it's config.json names transformers 5.5.0.dev0;
#                  the vLLM in the other mll env had 4.57.6, which has no Gemma-4 config.
# The environment is refused if it already exists, so a rerun never overwrites it.
# Time limit: the first attempt (job 127154, 1 h) timed out while pip was still
# downloading; downloads from mll ran at well under 1 MB/s with long stalls.
#SBATCH --job-name=swf-setup-env
#SBATCH --partition=allnodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/datastor2/jdr/Projects/story-writing-feedback/logs/setup_mll_env_%j.log
set -euo pipefail
PROJECT=/datastor2/jdr/Projects/story-writing-feedback
source "$PROJECT/scripts/mll_env.sh"

PYTHON=/datastor2/jdr/miniforge3/bin/python3.13
# Overridable for a second environment (e.g. ENV_NAME=.venv-mll-tf58 TRANSFORMERS_VERSION=5.8.0,
# built 2026-11-18 to test whether transformers 5.5.4 vs 5.8.0 changes Qwen3.8 output).
ENV="$PROJECT/${ENV_NAME:-.venv-mll}"
VLLM_VERSION=0.19.1
TRANSFORMERS_VERSION=${TRANSFORMERS_VERSION:-5.5.4}
GEMMA_SNAPSHOT=/datastor2/jdr/.cache/huggingface/hub/models--google--gemma-4-31B-it/snapshots/518276fb130dc81caf9a4f772e65e63ef2526493
QWEN_SNAPSHOT=/datastor2/jdr/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0
echo "env=$ENV transformers=$TRANSFORMERS_VERSION vllm=$VLLM_VERSION"

echo "host=$(hostname) start=$(date -u +%FT%TZ)"
if [ -e "$ENV" ]; then
  echo "FATAL: $ENV already exists; move it aside before rebuilding" >&2
  exit 1
fi

"$PYTHON" -m venv "$ENV"
# Not --quiet: each "Collecting"/"Downloading" line shows in the log, so a slow job can be told
# apart from a stuck one.
echo "pip install vllm start=$(date -u +%FT%TZ)"
"$ENV/bin/pip" install --progress-bar off "vllm==$VLLM_VERSION" "transformers==$TRANSFORMERS_VERSION"
echo "pip install vllm done=$(date -u +%FT%TZ)"
# Pipeline client libraries, same pins as requirements.txt.
"$ENV/bin/pip" install --progress-bar off "openai==3.54.0" "anthropic==2.10.0" "pytest==9.2.0"
"$ENV/bin/pip" check

"$ENV/bin/python" - <<EOF
import torch, transformers, vllm
from transformers import AutoConfig
from vllm.model_executor.models.registry import ModelRegistry
print("python", __import__("sys").version.split()[0])
print("vllm", vllm.__version__, "| transformers", transformers.__version__)
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
archs = set(ModelRegistry.get_supported_archs())
for arch in ("Gemma4ForConditionalGeneration", "LlamaForCausalLM", "Qwen3_5ForConditionalGeneration"):
    print(arch, "supported:", arch in archs)
assert "Gemma4ForConditionalGeneration" in archs, "vLLM lacks Gemma-4"
cfg = AutoConfig.from_pretrained("$GEMMA_SNAPSHOT", local_files_only=True)
print("Gemma-4 config loads:", type(cfg).__name__)
assert transformers.__version__ == "$TRANSFORMERS_VERSION", transformers.__version__
qcfg = AutoConfig.from_pretrained("$QWEN_SNAPSHOT", local_files_only=True)
print("Qwen3.8 config loads:", type(qcfg).__name__)
EOF

FREEZE="$PROJECT/logs/pip-freeze-$(basename "$ENV" | sed 's/^\.venv-//').txt"
"$ENV/bin/pip" freeze > "$FREEZE"
echo "OK end=$(date -u +%FT%TZ); freeze in $FREEZE"
