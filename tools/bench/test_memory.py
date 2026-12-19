import json
import subprocess
import sys
import time
import unittest

import memory


class MemorySamplerTests(unittest.TestCase):
    def test_process_tree_and_sampler_capture_growth(self):
        process = subprocess.Popen([
            sys.executable, "-c",
            "import time; data = bytearray(32 * 1024 * 1024); "
            "data[::4096] = b'x' * ((len(data) + 4095) // 4096); time.sleep(1.0)",
        ])
        try:
            sampler = memory.MemorySampler(process.pid, interval_seconds=0.05)
            sampler.start()
            time.sleep(0.25)
            summary = sampler.stop()
        finally:
            process.wait(timeout=5)
        self.assertGreaterEqual(summary["samples"], 2)
        self.assertGreater(summary["peak_rss_bytes"], 8 * 1024 * 1024)
        self.assertIsNotNone(summary["last_rss_bytes"])
        self.assertIsNotNone(summary["peak_vsz_bytes"])
        self.assertIn("page_fault_reason", summary)
        self.assertIn("swap_reason", summary)

    def test_empty_summary_and_missing_process_are_explicit(self):
        empty = memory.summarize([])
        self.assertEqual(empty["samples"], 0)
        self.assertIsNone(empty["peak_rss_bytes"])
        self.assertIsNotNone(empty["page_fault_reason"])
        sampler = memory.MemorySampler(999999999, interval_seconds=0.05)
        sampler.start()
        summary = sampler.stop()
        self.assertEqual(summary["samples"], 0)
        self.assertIsNone(summary["peak_rss_bytes"])

    def test_current_process_and_cli(self):
        tree = memory.process_tree(__import__("os").getpid())
        self.assertIsNotNone(tree)
        self.assertGreater(tree["rss_bytes"], 0)
        script = __import__("pathlib").Path(__file__).with_name("memory.py")
        result = subprocess.run(
            [sys.executable, str(script), "--pid", str(__import__("os").getpid()),
             "--duration", "0.1", "--interval", "0.05"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertGreater(payload["samples"], 0)
        self.assertGreater(payload["peak_rss_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
