#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone CLI entrypoint for the XLAxiom fail-closed CI/CD rollback gate."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from xlaxiom.rollback_gate import run_rollback_gate_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_rollback_gate_cli())
