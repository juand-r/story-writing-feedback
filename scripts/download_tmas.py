"""Download, decrypt and validate the Tell Me A Story (TMAS) dataset.

Source: google-deepmind/tell_me_a_story (Huot et al., 2024, "Agents' Room",
arXiv:2410.02603), CC-BY 4.0. The stories are stored encrypted on Google Cloud
Storage; the decryption keys live in the GitHub repo. We pin the repo commit.

Usage (from the project root):

    .venv/bin/python scripts/download_tmas.py

Writes data/tmas/{train,validation,test}.jsonl. The first run records the SHA-256
of each encrypted file in docs/data.lock; later runs fail if a file has changed.
"""

import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

REPO_COMMIT = "e4910ea1d2bae82efcaf8ba9fde50ab3a419320e"
KEYS_URL = f"https://raw.githubusercontent.com/google-deepmind/tell_me_a_story/{REPO_COMMIT}/keys.zip"
DATA_URL = "https://storage.googleapis.com/tell-me-a-story/tell-me-a-story-{split}_encrypted.jsonl"
SPLITS = ("train", "validation", "test")
REQUIRED_FIELDS = ("example_id", "inputs", "targets")
# Li et al. (arXiv:2605.27878, Appendix A) report 230 TMAS stories in total.
EXPECTED_TOTAL = 230

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "tmas"
LOCK_FILE = ROOT / "docs" / "data.lock"


def fetch(url: str) -> bytes:
    """Download a URL and return its bytes."""
    with urllib.request.urlopen(url, timeout=60) as resp:
        return resp.read()


def load_fernet(keys_zip: bytes) -> Fernet:
    """Recover the symmetric key from keys.zip, following the repo's README."""
    with zipfile.ZipFile(io.BytesIO(keys_zip)) as z:
        files = {Path(n).name: z.read(n) for n in z.namelist() if not n.endswith("/")}
    private_key = serialization.load_pem_private_key(files["private_key.pem"], password=None)
    skey = private_key.decrypt(
        files["skey.key"],
        padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None),
    )
    return Fernet(skey)


def read_lock() -> dict[str, str]:
    """Return {filename: sha256} recorded by an earlier run, or {}."""
    if not LOCK_FILE.exists():
        return {}
    pairs = (line.split("\t") for line in LOCK_FILE.read_text().splitlines() if line.strip())
    return {name: sha for name, sha in pairs}


def validate(split: str, rows: list[dict]) -> None:
    """Fail loudly on missing fields, empty text or duplicate ids."""
    if not rows:
        raise ValueError(f"{split}: no rows")
    for i, row in enumerate(rows):
        missing = [f for f in REQUIRED_FIELDS if f not in row]
        if missing:
            raise ValueError(f"{split} row {i}: missing fields {missing}")
        empty = [f for f in REQUIRED_FIELDS if not str(row[f]).strip()]
        if empty:
            raise ValueError(f"{split} row {i} ({row['example_id']}): empty fields {empty}")
    ids = [r["example_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{split}: duplicate example_id values")


def main() -> None:
    fernet = load_fernet(fetch(KEYS_URL))
    recorded = read_lock()
    new_lock: dict[str, str] = {}
    all_ids: list[str] = []
    all_texts: list[str] = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        url = DATA_URL.format(split=split)
        encrypted = fetch(url)
        name = Path(url).name
        sha = hashlib.sha256(encrypted).hexdigest()
        if name in recorded and recorded[name] != sha:
            raise ValueError(f"{name} changed since it was recorded in {LOCK_FILE}: {recorded[name]} -> {sha}")
        new_lock[name] = sha

        text = fernet.decrypt(encrypted).decode("utf-8")
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        validate(split, rows)
        all_ids += [r["example_id"] for r in rows]
        all_texts += [r["targets"].strip() for r in rows]
        (OUT_DIR / f"{split}.jsonl").write_text(text)
        words = sorted(len(r["targets"].split()) for r in rows)
        print(f"{split}: {len(rows)} stories, words min/median/max = {words[0]}/{words[len(words) // 2]}/{words[-1]}")

    # example_id restarts at example_000 in every split, so ids repeat across
    # splits by design; a story is identified by (split, example_id). We check
    # instead that no story text appears twice anywhere.
    if len(set(all_texts)) != len(all_texts):
        raise ValueError("The same story text appears more than once")
    if len(all_ids) != EXPECTED_TOTAL:
        raise ValueError(f"Expected {EXPECTED_TOTAL} stories in total, got {len(all_ids)}")

    if not recorded:
        LOCK_FILE.parent.mkdir(exist_ok=True)
        LOCK_FILE.write_text("".join(f"{n}\t{s}\n" for n, s in new_lock.items()))
        print(f"Recorded SHA-256 hashes in {LOCK_FILE}")
    print(f"OK: {len(all_ids)} stories written to {OUT_DIR}")


if __name__ == "__main__":
    main()
