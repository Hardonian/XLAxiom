# SPDX-License-Identifier: Apache-2.0
"""Unit tests for `scripts/check_skipped_env.py` SKIPPED_ENV ledger and staleness guard."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType


def _load_checker() -> ModuleType:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "check_skipped_env.py"
    spec = importlib.util.spec_from_file_location("check_skipped_env", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_junit_skips_pass_locally_and_fail_when_forbidden_in_scheduled_ci(tmp_path: Path) -> None:
    checker = _load_checker()
    junit_xml = tmp_path / "pytest.xml"
    junit_xml.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<testsuite tests="3" skipped="2">
  <testcase classname="tests.unit.test_fx" name="test_export">
    <skipped message="PyTorch is required for FX tests"/>
  </testcase>
  <testcase classname="tests.unit.test_gpu_cuda" name="test_cuda">
    <skipped message="no GPU is available in this environment"/>
  </testcase>
  <testcase classname="tests.unit.test_interop" name="test_ok"/>
</testsuite>
""",
        encoding="utf-8",
    )

    out_local = tmp_path / "local.json"
    assert (
        checker.main(["--mode", "local", "--junit-xml", str(junit_xml), "--output", str(out_local)])
        == 0
    )
    report = json.loads(out_local.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["skipped_count"] == 2
    assert {e["reason"] for e in report["entries"]} == {"torch_missing", "gpu_unavailable"}

    # Scheduled CI lane forbidding torch_missing must fail closed.
    assert (
        checker.main(
            [
                "--mode",
                "scheduled-ci",
                "--junit-xml",
                str(junit_xml),
                "--forbid-reasons",
                "torch_missing",
            ]
        )
        == 1
    )


def test_missing_reason_code_and_staleness_window_fail_closed(tmp_path: Path) -> None:
    checker = _load_checker()

    # Unknown/missing reason in JUnit XML fails closed.
    bad_junit = tmp_path / "bad.xml"
    bad_junit.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<testsuite tests="1" skipped="1">
  <testcase classname="tests.unit.test_misc" name="test_mystery">
    <skipped message="flaky on tuesdays"/>
  </testcase>
</testsuite>
""",
        encoding="utf-8",
    )
    assert checker.main(["--mode", "local", "--junit-xml", str(bad_junit)]) == 1

    # Receipt JSON within staleness window passes; beyond staleness window fails closed.
    receipt_json = tmp_path / "ledger.json"
    receipt_json.write_text(
        json.dumps(
            {
                "skipped_env": [
                    {
                        "item": "vhlo-roundtrip",
                        "reason": "vhlo_toolchain_missing",
                        "message": "stablehlo-translate absent on Windows workstation",
                        "last_executed_utc": "2026-12-01T00:00:00Z",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    assert (
        checker.main(
            [
                "--mode",
                "local",
                "--receipt-json",
                str(receipt_json),
                "--max-stale-days",
                "14",
                "--now-utc",
                "2026-12-10T00:00:00Z",
            ]
        )
        == 0
    )

    assert (
        checker.main(
            [
                "--mode",
                "scheduled-ci",
                "--receipt-json",
                str(receipt_json),
                "--max-stale-days",
                "14",
                "--now-utc",
                "2026-12-21T00:00:00Z",
            ]
        )
        == 1
    )
