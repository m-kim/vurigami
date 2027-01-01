"""Tests protect evidence capture and prevent inventory-only false success."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / "tools/run_experiment.py"
spec = importlib.util.spec_from_file_location("inventory", MODULE)
inventory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inventory)


class InventoryTests(unittest.TestCase):
    def test_preserves_failure_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp)
            result = inventory.capture("failure", [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(7)"], raw)
            self.assertEqual(result["exit_code"], 7)
            self.assertEqual(result["status"], "failed")
            self.assertEqual((raw / "failure.stdout.txt").read_text(), "out\n")
            self.assertEqual((raw / "failure.stderr.txt").read_text(), "err\n")

    def test_missing_command_is_not_success(self):
        with tempfile.TemporaryDirectory() as temp:
            result = inventory.capture("missing", ["/nonexistent/vurigami-tool"], Path(temp))
            self.assertEqual(result["status"], "missing")
            self.assertIsNone(result["exit_code"])

    def test_timeout_is_not_success(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(inventory.subprocess, "run", side_effect=subprocess.TimeoutExpired("probe", 45, output=b"partial", stderr=b"error")):
                result = inventory.capture("timeout", ["probe"], Path(temp))
            self.assertEqual(result["status"], "timeout")
            self.assertEqual((Path(temp) / "timeout.stdout.txt").read_text(), "partial")

    def test_successful_inventory_cannot_pass_dispatch_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            commands = [{"id": key, "status": "ok"} for key, _ in inventory.plan()]
            reasons = inventory.blockers(commands, Path(temp))
            self.assertEqual(len(reasons), 1)
            self.assertIn("dispatch", reasons[0])

    def test_inventory_pass_requires_real_dispatch_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp)
            (raw / "vulkan_dispatch.stderr.txt").write_text("All measured candidates passed native comparison, CPU samples and output sentinels.")
            commands = [{"id": key, "status": "ok"} for key, _ in inventory.plan()]
            self.assertEqual(inventory.blockers(commands, raw), [])

    def test_mismatch_diagnosis_is_from_saved_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp)
            (raw / "nvidia_smi.stderr.txt").write_text("Failed to initialize NVML: Driver/library version mismatch")
            reasons = inventory.blockers([], raw)
            self.assertIn("driver/library version mismatch", reasons[0])

    def test_dry_run_does_not_execute_or_create_output(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "should-not-exist"
            result = subprocess.run([sys.executable, str(MODULE), "--dry-run", "--output", str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0)
            self.assertFalse(output.exists())
            self.assertIn("no timed GEMMs", result.stdout)


if __name__ == "__main__":
    unittest.main()
