#!/bin/bash
# Download one model at a pinned revision into the shared mll HuggingFace cache (CPU-only job).
#
# Usage (from the repository root on mll):
#   MODEL=Qwen/Qwen3.8-27B REVISION=37561816e66b5b9153b1b64c10968c18c1e6f4a0 sbatch scripts/download_model_mll.sbatch
# Revisions are pinned in docs/models.lock. Checks afterwards that every file of the repo at that
# revision is present with the right size.
#SBATCH --job-name=swf-download
#SBATCH --partition=allnodes
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/datastor2/jdr/Projects/story-writing-feedback/logs/download_model_mll_%j.log
set -euo pipefail
source /datastor2/jdr/Projects/story-writing-feedback/scripts/mll_env.sh
export HF_HOME=/datastor2/jdr/.cache/huggingface  # the cache vllm_mll.sbatch reads
check_no_home
: "${MODEL:?MODEL is not set}" "${REVISION:?REVISION is not set}"
PY=/datastor2/jdr/Projects/story-writing-feedback/.venv-mll/bin/python
echo "host=$(hostname) start=$(date -u +%FT%TZ) model=$MODEL revision=$REVISION"
"$PY" - <<PYEOF
import os
from huggingface_hub import HfApi, snapshot_download
model, revision = "$MODEL", "$REVISION"
path = snapshot_download(model, revision=revision)
info = HfApi().model_info(model, revision=revision, files_metadata=True)
bad = []
for f in info.siblings:
    local = os.path.join(path, f.rfilename)
    if not os.path.exists(local) or (f.size is not None and os.path.getsize(local) != f.size):
        bad.append(f.rfilename)
total = sum(f.size or 0 for f in info.siblings) / 1e9
print(f"{len(info.siblings)} files, {total:.1f} GB at {path}")
if bad:
    raise SystemExit(f"missing or wrong-size files: {bad}")
print("OK: every file present with the expected size")
PYEOF
echo "end=$(date -u +%FT%TZ)"
