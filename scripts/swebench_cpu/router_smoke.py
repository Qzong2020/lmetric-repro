"""Send captured multi-turn prompts through the Rust Router to a CPU backend."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import aiohttp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from cpu_backend import CpuEngine


async def check(args):
    cfg = json.loads((ROOT / "configs/cpu_benchmark.json").read_text())["backend"]
    engine = CpuEngine(0, cfg)
    gateway = None
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        address = await engine.start()
        clients = args.out / "clients.json"
        clients.write_text(json.dumps([address]))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = os.environ | {"HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "",
                            "ASCEND_RT_VISIBLE_DEVICES": "", "RUST_LOG": "warn"}
        command = [
            str(args.router.resolve()), "--hostname", "127.0.0.1", "--port", str(port),
            "--client-config", str(clients.resolve()), "--model-name", "cpu-mock",
            "--tokenizer-name", str(args.tokenizer_dir), "--use-tokenizer",
            "--chat-template-mode", "none", "--max-input-length", "8191", "--max-total-tokens", "8192",
        ]
        with (args.out / "router.log").open("x") as log:
            gateway = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        base = f"http://127.0.0.1:{port}"
        receipts = []
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=20)) as session:
            for _ in range(200):
                if gateway.poll() is not None:
                    raise RuntimeError("Router exited. See router.log.")
                try:
                    async with session.get(base + "/health") as response:
                        if response.status == 200 and engine.subscribers:
                            break
                except aiohttp.ClientError:
                    pass
                await asyncio.sleep(0.1)
            else:
                raise TimeoutError("Router or CPU backend event stream not ready")
            fixture = json.loads(args.replay.read_text())
            assert fixture["provenance"] == "mock"
            for row in fixture["requests"]:
                payload = row["payload"] | {"max_tokens": 2, "model": "cpu-mock"}
                async with session.post(base + "/v1/chat/completions", json=payload) as response:
                    body = await response.json()
                    assert response.status == 200, body
                    assert body["usage"]["prompt_tokens"] == row["input_tokens"]
                    assert body["usage"]["completion_tokens"] == 2
                    receipts.append({"call": row["source_index"], "prompt_tokens": row["input_tokens"],
                                     "router_request_id": response.headers["x-request-id"]})
        engine.assert_drained()
        report = {"passed": True, "backend": "CPU simulator", "router": str(args.router),
                  "calls": receipts, "all_token_counts_matched": True}
        (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
    finally:
        if gateway is not None and gateway.poll() is None:
            gateway.terminate()
            try:
                gateway.wait(timeout=5)
            except subprocess.TimeoutExpired:
                gateway.kill()
                gateway.wait()
        await engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--router", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("/models/Qwen2.5-14B-Instruct"))
    asyncio.run(check(parser.parse_args()))
