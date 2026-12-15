"""A/B runner regression tests with short, CPU-only child processes."""

from pathlib import Path
import subprocess
import sys
import unittest


class ABTest(unittest.TestCase):
    def compare(self, variant):
        return subprocess.run([
            sys.executable, str(Path(__file__).with_name("ab.py")),
            "--runs", "1", "--quiet", "-v", "base:AB_CASE=base", "-v", "variant:AB_CASE=" + variant,
            "--", sys.executable, "-c", """
import os
case = os.environ["AB_CASE"]
print("ctx 512: decode", 100 if case == "base" else 200, "tok/s")
if case == "fail":
    raise SystemExit(7)
if case != "partial":
    print("ctx 512: prefill 500 tok/s")
"""], text=True, capture_output=True)

    def test_comparison(self):
        p = self.compare("ok")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("+100.0%", p.stdout)

    def test_failure_after_printing_throughput(self):
        p = self.compare("fail")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("exit status 7", p.stderr)
        self.assertNotIn("+100.0%", p.stdout)

    def test_incomplete_measurement(self):
        p = self.compare("partial")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("inconsistent metrics", p.stderr)
