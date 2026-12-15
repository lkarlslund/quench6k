"""Run against a temporary two-slot server with a local Qwen checkpoint.

QUENCH6K_TEST_MODEL=/path/to/model python3 tools/test_capture.py
"""

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen


@unittest.skipUnless(os.getenv("QUENCH6K_TEST_MODEL"), "requires a Qwen checkpoint and GPU")
class CaptureTest(unittest.TestCase):
    def request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = Request(self.url + path, data, {"Content-Type": "application/json"})
        with urlopen(request, timeout=60) as response:
            return json.load(response)

    def capture(self, name, words, limit):
        return self.request("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Count from 1 to 1000 in words. " + words}],
            "max_tokens": limit, "temperature": 0, "capture": {"name": name},
        })["usage"]["prompt_tokens"]

    def test_overlapping_captures(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            addr = f"127.0.0.1:{sock.getsockname()[1]}"
        self.url = "http://" + addr
        with tempfile.TemporaryDirectory() as tmp:
            server = subprocess.Popen([
                "target/release/quench6k", "--kv", "fp8", "serve",
                "--model", os.environ["QUENCH6K_TEST_MODEL"], "--listen", addr,
                "--slots", "2", "--context", "8192", "--no-vision",
                "--stats-dir", str(Path(tmp) / "stats"), "--capture-dir", tmp,
                "--cache-host-gib", "0.001",
            ])
            try:
                deadline = time.monotonic() + 180
                while True:
                    self.assertIsNone(server.poll())
                    try:
                        self.request("/health")
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.2)
                with ThreadPoolExecutor(1) as pool:
                    first = pool.submit(self.capture, "first", "A", 80)
                    while not any(s["running"] for s in self.request("/v1/memory")["slots"]):
                        self.assertFalse(first.done(), "first request ended before overlap")
                        time.sleep(0.002)
                    second = self.capture("second", "Use commas. " * 30, 140)
                self.assertNotEqual(first.result(), second)
                for name, length in [("first", first.result()), ("second", second)]:
                    with (Path(tmp) / f"{name}.safetensors").open("rb") as f:
                        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
                    meta = json.loads(header["__metadata__"]["quench6k.capture"])
                    self.assertEqual(meta["sites"][0]["position"], length - 1)
                    self.assertEqual(meta["sites"][0]["token"], meta["prompt_ids"][-1])
                # No Qwen recurrent snapshot fits the tiny host tier.
                result = self.request("/v1/memory/free", {})
                self.assertEqual(len(result["freed"]), 2)
                self.assertTrue(all(slot["stored"] is None for slot in result["freed"]))
                self.assertEqual(result["memory"]["store"]["entries"], 0)
            finally:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(15)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    unittest.main()
