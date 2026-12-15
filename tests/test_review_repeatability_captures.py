import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmarks.plan_repeatability import plan_repeatability
from benchmarks.review_repeatability_captures import review_captures
from benchmarks.verify_captured_run import verify_run
from tests.test_captured_run import write_fixture


def build_capture(root, block, *, altered_budget=False):
    root.mkdir()
    run = write_fixture(root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    sources = {command["id"]: command for command in manifest["commands"]}
    captured = {command["id"]: command for command in run["commands"]}
    planned = [entry for pair in block["pairs"] for entry in pair["invocations"]]
    manifest["commands"] = [
        sources[entry["source_command_id"]] | {"id": entry["invocation_id"]} for entry in planned]
    run["commands"] = [
        captured[entry["source_command_id"]] | {"id": entry["invocation_id"]} for entry in planned]
    if altered_budget:
        manifest["budget"]["max_minutes"] += 1
    raw = json.dumps(manifest).encode()
    manifest_path.write_bytes(raw)
    run["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    (root / "run.json").write_text(json.dumps(run), encoding="utf-8")


class TestRepeatabilityCaptureIntegration(unittest.TestCase):
    def test_consumes_two_matching_blocks_and_excludes_altered_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "base"
            base.mkdir()
            write_fixture(base)
            base_path = base / "manifest.json"
            plan = plan_repeatability(json.loads(base_path.read_bytes()), 2)
            captures = {}
            for block in plan["blocks"]:
                path = root / block["block_id"]
                build_capture(path, block)
                captures[block["block_id"]] = path
            report = review_captures(base_path, 2, captures, minimum_complete_blocks=2)
            self.assertEqual(report["scientific_acceptance"], "unverified")
            self.assertEqual(report["summary"]["cells"][0]["complete_pairs"], 2, report)
            first = plan["blocks"][0]["block_id"]
            command = [sys.executable, "-m", "benchmarks.review_repeatability_captures",
                       str(base_path), "--blocks", "2", "--minimum-complete-blocks", "2",
                       "--capture", first, str(captures[first])]
            result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                    capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["summary"]["cells"][0]["complete_pairs"], 1)
            duplicate = subprocess.run(command + command[-3:], cwd=Path(__file__).resolve().parents[1],
                                       capture_output=True, timeout=10)
            self.assertEqual(duplicate.returncode, 2)
            second = plan["blocks"][1]
            run = json.loads((captures[second["block_id"]] / "run.json").read_bytes())
            output = captures[second["block_id"]] / run["commands"][0]["stdout"]["path"]
            output.write_bytes(output.read_bytes() + b" ")
            tampered = review_captures(base_path, 2, captures, minimum_complete_blocks=2)
            self.assertEqual(tampered["summary"]["cells"][0]["complete_pairs"], 1, tampered)
            self.assertEqual(tampered["blocks"][1]["status"], "excluded")
            self.assertEqual(tampered["blocks"][1]["streams"], [])
            changed_path = root / "changed"
            build_capture(changed_path, second, altered_budget=True)
            captures[second["block_id"]] = changed_path
            changed = review_captures(base_path, 2, captures, minimum_complete_blocks=2)
            self.assertEqual(changed["summary"]["cells"][0]["complete_pairs"], 1, changed)

    def test_inventory_changed_after_verification_excludes_block(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = root / "base"
            base.mkdir()
            write_fixture(base)
            base_path = base / "manifest.json"
            block = plan_repeatability(json.loads(base_path.read_bytes()), 1)["blocks"][0]
            capture = root / "capture"
            build_capture(capture, block)

            def verify_then_change(path):
                result = verify_run(path)
                self.assertTrue(result["checks_passed"])
                (path / "host-inventory.json").write_bytes(b"{}")
                return result

            with patch("benchmarks.review_repeatability_captures.verify_run", verify_then_change):
                report = review_captures(base_path, 1, {block["block_id"]: capture},
                                         minimum_complete_blocks=1)
            self.assertEqual(report["blocks"][0]["status"], "excluded")
            self.assertIn("inventory changed", report["blocks"][0]["reason"])
