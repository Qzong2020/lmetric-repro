"""Exercise the upstream Agent, Router wire format, and recording with loopback mocks."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

import requests
from minisweagent.exceptions import Submitted

from run_task import run


class FakeEnvironment:
    def execute(self, action):
        match action["command"]:
            case "fixture-read":
                return {"returncode": 0, "output": "fixture observation marker", "exception_info": ""}
            case "fixture-submit":
                raise Submitted({"role": "exit", "content": "mock submission",
                                 "extra": {"exit_status": "Submitted", "submission": "mock submission"}})
            case _:
                raise AssertionError("Unexpected fixture action")

    def get_template_vars(self):
        return {}

    def serialize(self):
        return {"info": {"fixture_environment": True}}


def tagged(action):
    return f"THOUGHT: Test the integration.\n```mswea_bash_command\n{action}\n```"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        assert self.path == "/v1/chat/completions"
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.received.append(payload)
        assert payload["stream"] is False and payload["max_tokens"] == 2048
        messages = payload["messages"]
        assert len(messages) == 1 and messages[0]["role"] == "user"
        prompt = messages[0]["content"]
        assert prompt.count("<|im_start|>") >= 3
        assert prompt.endswith("<|im_start|>assistant\n")
        index = len(self.server.received) - 1
        status, content, delay = self.server.responses[index]
        time.sleep(delay)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("x-request-id", str(index))
        self.end_headers()
        try:
            body = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
            self.wfile.write(json.dumps(body).encode())
        except BrokenPipeError:
            pass


def exercise(out, tokenizer_dir, task, responses, expected, **options):
    out.mkdir()
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.responses, server.received = responses, []
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            try:
                result = run(task, FakeEnvironment(), out,
                             endpoint=f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                             model_name="mock", tokenizer_dir=tokenizer_dir, provenance="mock", **options)
                status = result.get("exit_status")
            except requests.RequestException as exc:
                status = type(exc).__name__
        finally:
            server.shutdown()
            worker.join()
        assert status == expected, (status, expected)
        replay = json.loads((out / "replay.json").read_text())
        assert replay["provenance"] == "mock"
        return server.received, replay["requests"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("/models/Qwen2.5-14B-Instruct"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    task = json.loads(args.pilot.read_text())["tasks"][0]
    received, rows = exercise(args.out / "completion", args.tokenizer_dir, task, [
        (503, "", 0), (200, "format error test", 0), (200, tagged("fixture-read"), 0),
        (200, tagged("fixture-submit"), 0),
    ], "Submitted")
    assert received[0] == received[1]
    assert "Expected exactly 1 action" in received[2]["messages"][0]["content"]
    assert "fixture observation marker" in received[3]["messages"][0]["content"]
    assert [row["parents"] for row in rows] == [[], [0], [1]]
    assert rows[0]["format_error"] and len(rows[0]["attempts"]) == 2
    assert rows[1]["tools"][0]["output"]["returncode"] == 0 and rows[2]["tools"][0]["outcome"] == "Submitted"
    received, rows = exercise(args.out / "budget", args.tokenizer_dir, task,
                              [(200, tagged("fixture-read"), 0)], "LimitsExceeded", step_limit=1)
    assert len(received) == len(rows) == 1
    received, rows = exercise(args.out / "timeout", args.tokenizer_dir, task,
                              [(200, "", 0.3)], "ReadTimeout", timeout=0.07)
    assert len(received) == len(rows[0]["attempts"]) == 1 and rows[0]["observed_usage"] is None
    received, rows = exercise(args.out / "retry_budget", args.tokenizer_dir, task,
                              [(503, "", 0)] * 3, "HTTPError")
    assert len(received) == len(rows[0]["attempts"]) == 3 and not rows[0]["attempts"][-1]["retry"]
    report = {"passed": True, "provenance": "mock", "instance_used_as_input": task["instance_id"],
              "checked": ["upstream agent", "pre-rendered multi-turn request", "503 retry", "retry budget",
                          "format correction", "tool feedback", "submission", "step limit", "read timeout",
                          "dependency and request export"]}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
