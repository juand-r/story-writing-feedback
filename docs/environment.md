# Environments: how to run this project

Pinned package lists: `docs/pip-freeze-spark.txt` (Spark project venv) and
`docs/pip-freeze-mll.txt` (mll vLLM venv). Model revisions: `docs/models.lock`.
Data hashes: `docs/data.lock`.

## Spark (DGX Spark, aarch64, GB10 GPU)

**GPU unavailable since at least 2026-11-17:** the running kernel 6.17.0-1029-nvidia has no
NVIDIA driver module (`nvidia-smi` cannot reach the driver). Fix (needs sudo):
`sudo apt install linux-modules-nvidia-580-open-6.17.0-1029-nvidia && sudo modprobe nvidia`,
or reboot into a kernel that has the module. Open models run on mll until then.

- **Project code, tests, flattening measures, API models:** `.venv/` in the
  project root, Python 3.12. Install with `pip install -r requirements.txt`
  (torch must be the CPU build; see the comment in `requirements.txt`).
- **Open models (vLLM):** only through the NVIDIA container
  `nvcr.io/nvidia/vllm:26.03-py3` (vLLM 0.17.1); pip-installed vLLM does not work
  on this machine. Start a server with `scripts/vllm_spark.sh`.
- **What this vLLM can load** (checked 2026-11-17 against its model registry):
  Qwen3.8-27B (`Qwen3_5ForConditionalGeneration`) and Llama-3.1-8B-Instruct, yes;
  Gemma-4-31B-it (`Gemma4ForConditionalGeneration`) and Hemmingway-1
  (`Qwen3_5ForCausalLM`), no.

## mll (UT SLURM cluster, A40 GPUs)

- **Project copy:** `/datastor2/jdr/Projects/story-writing-feedback`. Never edit
  files there; edit here, commit, then run `scripts/sync_to_mll.sh`, which checks
  every file's checksum after copying.
- **vLLM environment:** `/datastor2/jdr/Projects/story-writing-feedback/.venv-mll`,
  built by `scripts/setup_mll_env.sbatch` (CPU-only Slurm job; refuses to
  overwrite an existing environment). Built 2026-11-17 by job 127200 in 10 minutes;
  the first attempt (job 127154) timed out at 1 hour on slow downloads.
  Python 3.13.12 (from `/datastor2/jdr/miniforge3`), vllm 0.19.1, transformers
  5.5.4, torch 2.10.0+cu128. Its registry includes Gemma-4, Llama and Qwen3.8,
  and Gemma-4-31B-it's config loads. Not yet tested on a GPU.
- **Every job** sources `scripts/mll_env.sh` (keeps caches out of the 20 GB home
  directory) and sets `VLLM_WORKER_MULTIPROC_METHOD=spawn`. Run vLLM jobs with
  `scripts/vllm_mll.sbatch`. Nothing runs on the login node except commands that
  read state (`squeue`, `ls`, `cat`).
- **Gemma-4-31B-it weights:** `/datastor2/jdr/.cache/huggingface/hub`, revision
  `518276fb130dc81caf9a4f772e65e63ef2526493` (older than the current Hub version).

## Chat dashboard (added 2026-12-07)

The shared raca chat dashboard (`raca/tools/claude-dashboard`) runs for this project on Spark at
http://100.88.20.39:8908 (Tailscale only, no password). Config: `dashboard.toml`; start or stop with
`scripts/dashboard.sh start|stop`. Chat messages live in `.dashboard/` (git-ignored). This is separate
from the Railway review site in `dashboard/`.
