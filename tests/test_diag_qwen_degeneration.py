"""scripts/diag/qwen_degeneration.py against a fake vLLM server (tokenize, prompt_logprobs, chat)."""

import importlib.util
import json
import math
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "diag" / "qwen_degeneration.py"
spec = importlib.util.spec_from_file_location("qwen_degeneration", SCRIPT)
diag = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)

PROMPT_IDS = [1, 2, 3]
NORMAL = " ".join(["the cat sat on the mat and it was happy"] * 30)
SALAD = " ".join(f"Pregnancy送料{i} SiderPointer" for i in range(150))


class FakeVLLM(BaseHTTPRequestHandler):
    requests: list = []

    def log_message(self, *args):  # quiet
        pass

    def _send(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeVLLM.requests.append((self.path, data))
        if self.path == "/tokenize":
            if "messages" in data:
                assert data["chat_template_kwargs"] == {"enable_thinking": False}
                assert data["add_generation_prompt"] is True
                return self._send({"tokens": PROMPT_IDS, "count": 3, "max_model_len": 32768})
            ids = [100 + i for i in range(len(data["prompt"].split()))]
            return self._send({"tokens": ids, "count": len(ids), "max_model_len": 32768})
        if self.path == "/v1/completions":
            ids = data["prompt"]
            assert data["prompt_logprobs"] == 20 and data["max_tokens"] == 1
            plp = [None]
            for pos, tid in enumerate(ids[1:], start=1):
                # First answer token: rank 5000 (garbage); others rank 1.
                is_first_answer = pos == len(PROMPT_IDS)
                entry = {"7": {"logprob": math.log(0.9), "rank": 1, "decoded_token": "NOTES"}}
                if is_first_answer:
                    entry[str(tid)] = {"logprob": -25.0, "rank": 5000, "decoded_token": " Pregnancy"}
                else:
                    entry = {str(tid): {"logprob": math.log(0.9), "rank": 1, "decoded_token": "w"}}
                plp.append(entry)
            return self._send({"choices": [{"text": "x", "prompt_logprobs": plp}]})
        if self.path == "/v1/chat/completions":
            text = SALAD if "salad" in data["messages"][-1]["content"] else NORMAL
            return self._send(
                {
                    "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 123},
                }
            )
        self.send_error(404)


@pytest.fixture()
def server():
    FakeVLLM.requests = []
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FakeVLLM)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()


@pytest.fixture()
def prompts(tmp_path):
    rows = [
        {
            "request_id": "s1|Q|E_craft|editor=Q",
            "kind": "degenerate",
            "input_has_salad": False,
            "system": None,
            "user": "please write salad",
            "original_text": "a b c d",
        },
        {
            "request_id": "s2|Q|P0",
            "kind": "degenerate",
            "input_has_salad": True,
            "system": "sys",
            "user": "please write normally",
            "original_text": "e f",
        },
        {
            "request_id": "s3|Q|E_craft|editor=Q",
            "kind": "control",
            "input_has_salad": False,
            "system": None,
            "user": "control",
            "original_text": "g h i",
        },
    ]
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def run(args: list[str]) -> subprocess.CompletedProcess:
    """Run the script as a direct run (not via pytest's import path)."""
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=ROOT, check=False)


def test_server_root():
    assert diag.server_root("http://127.0.0.1:20000/v1") == "http://127.0.0.1:20000"
    assert diag.server_root("http://127.0.0.1:20000/v1/") == "http://127.0.0.1:20000"


def test_score_records_rank_and_mass(server, prompts, tmp_path):
    out = tmp_path / "score.jsonl"
    proc = run(["score", "--prompts", str(prompts), "--out", str(out), "--base-url", server, "--label", "test"])
    assert proc.returncode == 0, proc.stderr
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["request_id"] for r in rows] == ["s1|Q|E_craft|editor=Q", "s2|Q|P0", "s3|Q|E_craft|editor=Q"]
    first = rows[0]["tokens"][0]
    assert first["rank"] == 5000 and first["top1"] == "NOTES"
    assert first["mass_above"] == pytest.approx(0.9)
    assert rows[0]["answer_tokens"] == 4 and len(rows[0]["tokens"]) == 4
    assert rows[0]["tokens"][1]["mass_above"] == 0.0
    # The full prompt is the chat prompt followed by the answer tokens.
    completions = [d for p, d in FakeVLLM.requests if p == "/v1/completions"]
    assert completions[0]["prompt"] == PROMPT_IDS + [100, 101, 102, 103]
    # Resumable: a rerun writes nothing new.
    assert (
        run(["score", "--prompts", str(prompts), "--out", str(out), "--base-url", server, "--label", "test"]).returncode
        == 0
    )
    assert len(out.read_text().splitlines()) == 3


def test_generate_flags_salad_and_sends_settings(server, prompts, tmp_path):
    out = tmp_path / "gen.jsonl"
    args = [
        "generate",
        "--prompts",
        str(prompts),
        "--out",
        str(out),
        "--base-url",
        server,
        "--condition",
        "rec",
        "--temperature",
        "0.7",
        "--top-p",
        "0.8",
        "--top-k",
        "20",
        "--presence-penalty",
        "1.5",
        "--samples",
        "3",
        "--concurrency",
        "2",
    ]
    proc = run(args)
    assert proc.returncode == 0, proc.stderr
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows) == 6  # 2 degenerate prompts x 3 samples; the control is not regenerated
    by_id = {}
    for r in rows:
        by_id.setdefault(r["request_id"], []).append(r)
    assert all(r["salad"] for r in by_id["s1|Q|E_craft|editor=Q"])
    assert not any(r["salad"] for r in by_id["s2|Q|P0"])
    sent = rows[0]["sent"]
    assert sent["temperature"] == 0.7 and sent["top_p"] == 0.8 and sent["top_k"] == 20
    assert sent["presence_penalty"] == 1.5 and sent["max_tokens"] == 4096
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert len({r["seed"] for r in rows}) == 6  # a different seed for every sample
    chats = [d for p, d in FakeVLLM.requests if p == "/v1/chat/completions"]
    assert any(m == {"role": "system", "content": "sys"} for d in chats for m in d["messages"])
    # Resumable, and no top_k / presence_penalty sent when not given.
    assert run(args).returncode == 0 and len(out.read_text().splitlines()) == 6
    out2 = tmp_path / "gen2.jsonl"
    proc = run(
        [
            "generate",
            "--prompts",
            str(prompts),
            "--out",
            str(out2),
            "--base-url",
            server,
            "--condition",
            "t1.2",
            "--temperature",
            "1.2",
            "--top-p",
            "0.95",
            "--samples",
            "1",
            "--concurrency",
            "1",
        ]
    )
    assert proc.returncode == 0, proc.stderr
    sent = json.loads(out2.read_text().splitlines()[0])["sent"]
    assert "top_k" not in sent and "presence_penalty" not in sent


def test_generate_fails_loudly_on_server_error(prompts, tmp_path):
    proc = run(
        [
            "generate",
            "--prompts",
            str(prompts),
            "--out",
            str(tmp_path / "g.jsonl"),
            "--base-url",
            "http://127.0.0.1:9/v1",
            "--condition",
            "x",
            "--temperature",
            "1",
            "--top-p",
            "1",
            "--samples",
            "1",
            "--concurrency",
            "1",
        ]
    )
    assert proc.returncode != 0
