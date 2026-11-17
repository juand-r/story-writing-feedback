"""Download a HuggingFace model into the local HF cache and record the exact revision.

Run with the RACA tools venv (it has key_handler and huggingface_hub):

    /home/jdr/raca/.tools-venv/bin/python scripts/download_model.py Qwen/Qwen3.8-27B

The script refuses to start if the disk does not have room for the model plus a
safety margin, and it appends the downloaded commit hash to docs/models.lock so the
exact weights we used can be fetched again later.
"""

import argparse
import datetime
import shutil
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from key_handler import KeyHandler

SAFETY_MARGIN_GB = 10
LOCK_FILE = Path(__file__).resolve().parent.parent / "docs" / "models.lock"


def repo_size_gb(api: HfApi, repo_id: str, revision: str) -> float:
    """Total size of all files in the repo at this revision, in GB."""
    info = api.model_info(repo_id, revision=revision, files_metadata=True)
    return sum(s.size or 0 for s in info.siblings) / 1e9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_id", help="HuggingFace model id, e.g. Qwen/Qwen3.8-27B")
    parser.add_argument("--revision", default=None, help="Commit hash; default = current main")
    args = parser.parse_args()

    KeyHandler.set_env_key()
    api = HfApi()
    sha = api.model_info(args.repo_id, revision=args.revision).sha
    need_gb = repo_size_gb(api, args.repo_id, sha)

    from huggingface_hub.constants import HF_HUB_CACHE

    free_gb = shutil.disk_usage(HF_HUB_CACHE).free / 1e9
    print(f"{args.repo_id}@{sha}: {need_gb:.1f} GB needed, {free_gb:.1f} GB free in {HF_HUB_CACHE}")
    if free_gb < need_gb + SAFETY_MARGIN_GB:
        raise SystemExit(
            f"Not enough disk: need {need_gb:.1f} GB + {SAFETY_MARGIN_GB} GB margin, have {free_gb:.1f} GB"
        )

    path = snapshot_download(args.repo_id, revision=sha)
    print(f"Downloaded to {path}")

    LOCK_FILE.parent.mkdir(exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    with LOCK_FILE.open("a") as f:
        f.write(f"{args.repo_id}\t{sha}\t{need_gb:.1f}GB\t{stamp}\n")
    print(f"Recorded revision in {LOCK_FILE}")


if __name__ == "__main__":
    main()
