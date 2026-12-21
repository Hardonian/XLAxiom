# SPDX-License-Identifier: Apache-2.0
"""Verify and summarize explicit `SKIPPED_ENV` entries across pytest JUnit XML and receipt JSON.

Fail-closed rules:
1. Every `SKIPPED_ENV` entry must map to a known, explicit reason code.
2. In `scheduled-ci` (or when `--forbid-reasons` is supplied), forbidden reason codes fail closed.
3. Any `SKIPPED_ENV` ledger entry whose `last_executed_utc` exceeds `--max-stale-days` fails closed.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

KNOWN_REASON_CODES: frozenset[str] = frozenset(
    {
        "torch_missing",
        "gpu_unavailable",
        "vhlo_toolchain_missing",
        "hardware_execution_unavailable",
    }
)


@dataclass(frozen=True)
class SkippedEnvEntry:
    """Normalized record of one environment-gated skip."""

    source: str
    item: str
    reason: str
    message: str
    last_executed_utc: str | None = None


def infer_reason_code(message: str) -> str | None:
    """Map a pytest skip message or explicit `SKIPPED_ENV:<reason>` marker to a known code."""
    trimmed = message.strip()
    if not trimmed:
        return None
    if trimmed.startswith("SKIPPED_ENV:"):
        candidate = trimmed.split(":", 1)[1].strip().split()[0]
        return candidate if candidate in KNOWN_REASON_CODES else None

    lowered = trimmed.lower()
    if "pytorch" in lowered or "torch" in lowered:
        return "torch_missing"
    if "gpu" in lowered or "cuda" in lowered:
        return "gpu_unavailable"
    if "stablehlo-translate" in lowered or "vhlo" in lowered:
        return "vhlo_toolchain_missing"
    if "hardware" in lowered:
        return "hardware_execution_unavailable"
    return None


def parse_junit_skips(junit_path: Path) -> list[SkippedEnvEntry]:
    """Extract all `<skipped>` testcases from a pytest JUnit XML report."""
    tree = ET.parse(junit_path)
    root = tree.getroot()
    entries: list[SkippedEnvEntry] = []
    for testcase in root.iter("testcase"):
        skipped = testcase.find("skipped")
        if skipped is None:
            continue
        classname = testcase.attrib.get("classname", "")
        name = testcase.attrib.get("name", "unknown")
        item = f"{classname}::{name}" if classname else name
        message = (skipped.attrib.get("message") or skipped.text or "").strip()
        reason = infer_reason_code(message) or ""
        entries.append(
            SkippedEnvEntry(
                source=str(junit_path),
                item=item,
                reason=reason,
                message=message,
            )
        )
    return entries


def parse_receipt_skips(receipt_path: Path) -> list[SkippedEnvEntry]:
    """Extract `SKIPPED_ENV` records from a receipt or summary JSON file."""
    raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{receipt_path}: expected top-level JSON object")

    entries: list[SkippedEnvEntry] = []
    if raw.get("hardware_execution_status") == "SKIPPED_ENV":
        reason = str(raw.get("skipped_env_reason", "hardware_execution_unavailable")).strip()
        last_exec = raw.get("last_executed_utc")
        entries.append(
            SkippedEnvEntry(
                source=str(receipt_path),
                item=str(raw.get("schema_version", "receipt")),
                reason=reason,
                message="hardware_execution_status=SKIPPED_ENV",
                last_executed_utc=str(last_exec) if isinstance(last_exec, str) else None,
            )
        )

    ledger = raw.get("skipped_env")
    if isinstance(ledger, list):
        for idx, item in enumerate(ledger):
            if not isinstance(item, dict):
                raise ValueError(f"{receipt_path}: skipped_env[{idx}] must be an object")
            reason = str(item.get("reason", "")).strip()
            last_exec = item.get("last_executed_utc")
            entries.append(
                SkippedEnvEntry(
                    source=str(receipt_path),
                    item=str(item.get("item", f"skipped_env[{idx}]")),
                    reason=reason,
                    message=str(item.get("message", "")),
                    last_executed_utc=str(last_exec) if isinstance(last_exec, str) else None,
                )
            )
    return entries


def _parse_utc(raw: str) -> datetime:
    normalized = raw.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def evaluate_entries(
    entries: list[SkippedEnvEntry],
    *,
    mode: str,
    forbid_reasons: set[str],
    max_stale_days: int,
    now_utc: datetime,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate normalized `SKIPPED_ENV` entries and return `(ok, errors, report)`."""
    errors: list[str] = []
    max_age = timedelta(days=max_stale_days)

    for entry in entries:
        if not entry.reason or entry.reason not in KNOWN_REASON_CODES:
            errors.append(
                f"{entry.item}: missing or unknown SKIPPED_ENV reason code "
                f"(reason={entry.reason!r}, message={entry.message!r})"
            )
            continue

        if entry.reason in forbid_reasons:
            errors.append(
                f"{entry.item}: forbidden SKIPPED_ENV reason {entry.reason!r} in mode={mode!r}"
            )

        if entry.last_executed_utc is not None:
            try:
                last_dt = _parse_utc(entry.last_executed_utc)
            except ValueError:
                errors.append(
                    f"{entry.item}: invalid ISO-8601 last_executed_utc={entry.last_executed_utc!r}"
                )
                continue
            age = now_utc - last_dt
            if age > max_age:
                errors.append(
                    f"{entry.item}: SKIPPED_ENV reason {entry.reason!r} is stale "
                    f"({age.days}d > max {max_stale_days}d)"
                )

    report: dict[str, Any] = {
        "schema_version": "xlaxiom.skipped-env-ledger.v1",
        "mode": mode,
        "evaluated_utc": now_utc.isoformat(),
        "max_stale_days": max_stale_days,
        "forbid_reasons": sorted(forbid_reasons),
        "skipped_count": len(entries),
        "entries": [asdict(e) for e in entries],
        "errors": errors,
        "passed": len(errors) == 0,
    }
    return len(errors) == 0, errors, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("local", "pr-ci", "scheduled-ci"),
        default="local",
        help="Execution environment policy mode.",
    )
    parser.add_argument(
        "--junit-xml",
        action="append",
        default=[],
        help="Path to pytest JUnit XML report (may be repeated).",
    )
    parser.add_argument(
        "--receipt-json",
        action="append",
        default=[],
        help="Path to receipt or summary JSON containing SKIPPED_ENV metadata (may be repeated).",
    )
    parser.add_argument(
        "--forbid-reasons",
        default="",
        help="Comma-separated list of SKIPPED_ENV reason codes that must fail closed.",
    )
    parser.add_argument(
        "--max-stale-days",
        type=int,
        default=14,
        help="Maximum allowed age in days since last_executed_utc for a skipped capability.",
    )
    parser.add_argument(
        "--now-utc",
        default="",
        help="Override evaluation timestamp (ISO-8601 UTC) for deterministic testing.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional path to write the canonical JSON ledger report.",
    )
    args = parser.parse_args(argv)

    if args.max_stale_days < 0:
        print("ERROR: --max-stale-days must be >= 0", file=sys.stderr)
        return 2

    now_utc = _parse_utc(args.now_utc) if args.now_utc else datetime.now(UTC)
    forbid_reasons = {r.strip() for r in args.forbid_reasons.split(",") if r.strip()}
    unknown_forbidden = forbid_reasons - KNOWN_REASON_CODES
    if unknown_forbidden:
        print(
            f"ERROR: unknown --forbid-reasons value(s): {sorted(unknown_forbidden)}",
            file=sys.stderr,
        )
        return 2

    entries: list[SkippedEnvEntry] = []
    for junit_str in args.junit_xml:
        entries.extend(parse_junit_skips(Path(junit_str)))
    for receipt_str in args.receipt_json:
        entries.extend(parse_receipt_skips(Path(receipt_str)))

    ok, errors, report = evaluate_entries(
        entries,
        mode=args.mode,
        forbid_reasons=forbid_reasons,
        max_stale_days=args.max_stale_days,
        now_utc=now_utc,
    )

    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)

    if not ok:
        for err in errors:
            print(f"SKIPPED_ENV GATE FAILURE: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
