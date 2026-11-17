#!/bin/bash
# Keep every mll job's files out of the home directory (/u/jdr, 20 GB quota).
#
# Copied from factprobe-aug11/scripts/mll_env.sh (2026-11-17); same content below the
# header. Sourced by every scripts/*.sbatch right after `set -euo pipefail`
# (tests/test_backends_scripts.py checks this). JD's rule: nothing goes in the home
# directory. On 2026-10-17 the home quota was full because vLLM jobs had been
# appending to ~/.config/vllm/usage_stats.json: vLLM writes it into
# VLLM_CONFIG_ROOT, which defaults to $XDG_CONFIG_HOME/vllm, then ~/.config/vllm
# (vllm/envs.py get_default_config_root; vllm/usage/usage_lib.py). Every tool's
# cache, config and data location is set here to /datastor2; a job's own later
# exports must also point to /datastor2. HF_HOME is not set here: each job sets it
# (this project: /datastor2/jdr/.cache/huggingface, where the Gemma-4 weights are).
# The check at the end stops the job if any location still points into $HOME.
R=/datastor2/jdr
export XDG_CACHE_HOME=$R/.cache
export XDG_CONFIG_HOME=$R/.config
export XDG_DATA_HOME=$R/.local/share
export PIP_CACHE_DIR=$R/.cache/pip
export TRITON_CACHE_DIR=$R/.cache/triton
export VLLM_CACHE_ROOT=$R/.cache/vllm
export VLLM_CONFIG_ROOT=$R/.config/vllm
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export MPLCONFIGDIR=$R/.config/matplotlib
export TORCHINDUCTOR_CACHE_DIR=$R/.cache/torchinductor
export WANDB_DIR=$R/.cache/wandb
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$VLLM_CONFIG_ROOT" "$MPLCONFIGDIR"
unset R

HOME_VARS="XDG_CACHE_HOME XDG_CONFIG_HOME XDG_DATA_HOME PIP_CACHE_DIR TRITON_CACHE_DIR \
VLLM_CACHE_ROOT VLLM_CONFIG_ROOT HF_HOME MPLCONFIGDIR TORCHINDUCTOR_CACHE_DIR WANDB_DIR"

# Stop if any location points into the home directory. Called here, and again
# by a job after its own exports (`check_no_home`).
check_no_home() {
  local v
  for v in $HOME_VARS; do
    case "${!v:-}" in
      "$HOME"|"$HOME"/*|/u/*) echo "FATAL: $v=${!v} is in the home directory" >&2; exit 1 ;;
    esac
  done
}
check_no_home
