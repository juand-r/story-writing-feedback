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
KeyHandler.set_env_key()
os.execvp(sys.argv[1], sys.argv[1:])
