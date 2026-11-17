"""Static checks of the vLLM serving scripts (nothing is started)."""

import re
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
SBATCH = SCRIPTS / "vllm_mll.sbatch"
SPARK = SCRIPTS / "vllm_spark.sh"
MLL_ENV = SCRIPTS / "mll_env.sh"
SET_LINE = "set -euo pipefail"


def _code_lines(path: Path) -> list[str]:
    """Non-empty lines without comments, #SBATCH directives or trailing ' # ...' comments."""
    out = []
    for line in path.read_text().splitlines():
        s = re.sub(r"\s+#\s.*$", "", line).strip()
        if s and not s.startswith("#"):
            out.append(s)
    return out


@pytest.mark.parametrize("path", [SBATCH, SPARK, MLL_ENV])
def test_bash_syntax(path: Path) -> None:
    subprocess.run(["bash", "-n", str(path)], check=True)


def test_sbatch_sources_mll_env_right_after_set() -> None:
    lines = _code_lines(SBATCH)
    i = lines.index(SET_LINE)
    assert lines[i + 1].startswith("source ") and lines[i + 1].split()[1].endswith("/scripts/mll_env.sh")


def test_sbatch_sets_spawn_before_starting_python() -> None:
    lines = _code_lines(SBATCH)
    spawn = lines.index("export VLLM_WORKER_MULTIPROC_METHOD=spawn")
    first_python = next(i for i, s in enumerate(lines) if "/bin/python" in s and "-x" not in s)
    assert spawn < first_python


def test_sbatch_never_points_at_home() -> None:
    code = "\n".join(_code_lines(SBATCH))
    assert "$HOME" not in code and "~/" not in code and "/u/jdr" not in code
    assert "check_no_home" in code


def _spark(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(SPARK), *args], capture_output=True, text=True)


def test_spark_dry_run_command() -> None:
    p = _spark(
        "--model", "Qwen/Qwen3.8-27B", "--revision", "abc123", "--max-model-len", "65536",
        "--reasoning-parser", "qwen3", "--generation-config", "vllm", "--port", "8123", "--dry-run",
    )  # fmt: skip
    assert p.returncode == 0, p.stderr
    cmd = p.stdout
    for flag in (
        "--gpus all", "--ipc=host", "--ulimit memlock=-1", "--ulimit stack=67108864",
        "/.cache/huggingface:/root/.cache/huggingface", "nvcr.io/nvidia/vllm:26.03-py3",
        "--revision abc123", "--max-model-len 65536", "--reasoning-parser qwen3",
        "--generation-config vllm", "--port 8123", "-p 8123:8123", "HF_HUB_OFFLINE=1",
    ):  # fmt: skip
        assert flag in cmd, flag


def test_spark_no_reasoning_parser_flag_for_none() -> None:
    p = _spark(
        "--model", "m/x", "--revision", "r", "--max-model-len", "8", "--reasoning-parser", "none",
        "--generation-config", "auto", "--dry-run",
    )  # fmt: skip
    assert p.returncode == 0, p.stderr
    assert "--reasoning-parser" not in p.stdout


@pytest.mark.parametrize("drop", ["--max-model-len", "--reasoning-parser", "--generation-config"])
def test_spark_required_choices(drop: str) -> None:
    full = {
        "--model": "m/x", "--revision": "r", "--max-model-len": "8",
        "--reasoning-parser": "none", "--generation-config": "auto",
    }  # fmt: skip
    args = [x for k, v in full.items() if k != drop for x in (k, v)]
    p = _spark(*args, "--dry-run")
    assert p.returncode != 0
