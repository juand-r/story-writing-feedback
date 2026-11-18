"""Run one command with the API keys from RACA's key_handler in its environment (Spark only).

Keys are never printed, written to disk, or sent to mll; only the child process sees them.
Usage (project root):
    /home/jdr/raca/.tools-venv/bin/python scripts/with_api_keys.py scripts/canary-v3/run_api.sh opus draft
"""

import os
import sys

from key_handler import KeyHandler

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
# Fill in only keys missing from the environment: a key already set in the shell wins. (key_handler's
# OpenAI key was out of date on 2026-11-18 and overwrote a working one, which broke the scoring.)
before = dict(os.environ)
KeyHandler.set_env_key()
for name, value in before.items():
    os.environ[name] = value
os.execvp(sys.argv[1], sys.argv[1:])
