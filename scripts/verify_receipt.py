#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone CLI entrypoint for verifying signed XLAxiom provenance receipts."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow direct invocation from a source checkout without requiring editable install.
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from xlaxiom.provenance_receipt import run_verifier_cli  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(run_verifier_cli())
