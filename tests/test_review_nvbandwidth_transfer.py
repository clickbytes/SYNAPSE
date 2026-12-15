import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from benchmarks.review_nvbandwidth_transfer import review_transfer_output


class TestReviewNvbandwidthTransfer(unittest.TestCase):
    def setUp(self):
        self.testcase = "device_to_host_memcpy_sm"
        self.case = {"name": self.testcase, "status": "Passed", "bandwidth_matrix": [["N/A", "2.398e1"]],
                     "bandwidth_description": "memcpy SM CPU(row) <- GPU(column) bandwidth (GB/s)"}
        self.root = {"GPU Device list": ["0: Synthetic A", "1: Synthetic B"], "testcases": [self.case]}

    def review(self, *, device=1, returncode=0):
        self.raw = json.dumps({"nvbandwidth": self.root}).encode()
        return review_transfer_output(self.raw, self.testcase, device, returncode=returncode)

    def test_selects_reported_cell_and_hashes_exact_bytes(self):
        result = self.review()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["value_gb_per_second"], 23.98)
        self.assertEqual(result["device_declaration"], "1: Synthetic B")
        self.assertEqual(result["output_sha256"], hashlib.sha256(self.raw).hexdigest())
        self.assertEqual(result["scientific_acceptance"], "unverified")
        self.assertEqual(self.review(device=0)["status"], "incomplete")

    def test_incomplete_process_and_case_outcomes(self):
        for returncode in (None, 1):
            result = self.review(returncode=returncode)
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(result["reported_value"], "2.398e1")
            self.assertIsNone(result["value_gb_per_second"])
        for status in ("Running", "Waived", "Error", "ERROR", "Not Found"):
            with self.subTest(status=status):
                self.root["testcases"] = [{"name": self.testcase, "status": status}]
                result = self.review()
                self.assertEqual(result["status"], "incomplete")
                self.assertEqual(result["declared_testcase_status"], status)
                self.assertIsNone(result["value_gb_per_second"])
        self.root["testcases"] = []
        self.assertEqual(self.review()["status"], "incomplete")

    def test_error_even_when_matrix_reports_pass(self):
        self.case["error"] = "verification failed"
        self.assertEqual(self.review()["status"], "incomplete")
        self.case.pop("error")
        self.root["error"] = "failed"
        self.assertEqual(self.review()["status"], "incomplete")

    def test_module_cli_reports_distinct_exit_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "transfer.json"
            path.write_text(json.dumps({"nvbandwidth": self.root}), encoding="utf-8")
            command = [sys.executable, "-m", "benchmarks.review_nvbandwidth_transfer", str(path),
                       self.testcase, "--device-index", "1"]
            for arguments, exit_code, status in ((["--returncode", "0"], 0, "complete"),
                                                 ([], 1, "incomplete")):
                result = subprocess.run([*command, *arguments], capture_output=True, check=False)
                self.assertEqual(result.returncode, exit_code, result.stderr)
                self.assertEqual(json.loads(result.stdout)["status"], status)
            path.write_text("{", encoding="utf-8")
            result = subprocess.run([*command, "--returncode", "0"], capture_output=True, check=False)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], "invalid")

    def test_rejects_malformed_or_ambiguous_evidence(self):
        for value in ("Infinity", "0", "-3", "1e9999", 23.98):
            with self.subTest(value=value):
                self.case["bandwidth_matrix"][0][1] = value
                self.assertEqual(self.review()["status"], "invalid")
        self.case["bandwidth_matrix"] = [["1", "2"]]
        self.assertEqual(self.review(device=2)["status"], "invalid")
        self.case["bandwidth_description"] = "memory latency (ns)"
        self.assertEqual(self.review()["status"], "invalid")
        self.root["testcases"].append(self.case)
        self.assertEqual(self.review()["status"], "invalid")
        duplicate = review_transfer_output(b'{"nvbandwidth":{},"nvbandwidth":{}}', self.testcase, 0, returncode=0)
        self.assertEqual(duplicate["status"], "invalid")
