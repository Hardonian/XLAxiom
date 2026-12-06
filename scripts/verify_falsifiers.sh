#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

TMP_DIR="$(mktemp -d)"
cleanup() {
  if [[ -n "${TMP_DIR:-}" && -d "${TMP_DIR}" ]]; then
    rm -rf "${TMP_DIR}"
  fi
}
trap cleanup EXIT ERR INT TERM

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

echo "=== Gate 1: Cargo fmt check ==="
cargo fmt --all -- --check

echo "=== Gate 2: Cargo clippy (-D warnings) ==="
cargo clippy --workspace --all-targets --all-features -- -D warnings

echo "=== Gate 3: Bare-metal #![no_std] check ==="
if rustup target list --installed | grep -qx "wasm32-unknown-unknown"; then
  cargo check -p xlaxiom-core --no-default-features --target wasm32-unknown-unknown
  if [[ -f "crates/xlaxiom-pjrt-abi/Cargo.toml" ]]; then
    cargo check -p xlaxiom-pjrt-abi --no-default-features --target wasm32-unknown-unknown
  fi
else
  echo "WARNING: wasm32-unknown-unknown target not installed; skipping bare-metal check."
fi

echo "=== Gate 4: Cargo workspace tests ==="
cargo test --workspace --all-features

echo "=== Gate 5: Milestone verification binaries ==="
if [[ -f "crates/xlaxiom-ir/src/bin/xlaxiom-diff-fuzz.rs" ]]; then
  cargo run --release --bin xlaxiom-diff-fuzz
fi
if [[ -f "crates/xlaxiom-receipt/src/bin/xlaxiom-receipt-verify.rs" ]]; then
  cargo run --release --bin xlaxiom-receipt-verify
fi
if [[ -f "crates/xlaxiom-bench/src/bin/xlaxiom-bench-gate.rs" ]]; then
  cargo run --release --bin xlaxiom-bench-gate
fi

echo "=== Gate 6: Python verification gates ==="
uv lock --check
if [[ ! -d ".venv" ]]; then
  uv sync --extra dev --frozen
fi
uv run ruff check .
uv run ruff format --check .
uv run mypy src

PYTEST_XML="${TMP_DIR}/pytest.xml"
if command -v cygpath >/dev/null 2>&1; then
  PYTEST_XML="$(cygpath -m "${PYTEST_XML}")"
fi
uv run pytest -q -o junit_family=xunit2 --junitxml="${PYTEST_XML}"
uv run xlaxiom corpus validate --corpus corpus/findings.json

echo "=== Gate 7: Zero-stub, SPDX, dependency & // SAFETY: static audit ==="
uv run python - <<'PY'
from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

errors: list[str] = []

crates_dir = Path("crates")
src_dir = Path("src")

rs_files = sorted(crates_dir.rglob("*.rs")) if crates_dir.exists() else []
py_files = sorted(src_dir.rglob("*.py")) if src_dir.exists() else []

unsafe_item_re = re.compile(r"\bunsafe\s*(?:\{|fn\b|impl\b|trait\b|extern\b)")
issue_ref_re = re.compile(r"#\d+|https://")
rs_vacuous_re = re.compile(r"\bassert!\(\s*true\s*(?:,|\))|\bassert_eq!\(\s*true\s*,\s*true\s*(?:,|\))")
py_vacuous_re = re.compile(r"\bassert\s+True\b")

# Check zero third-party Cargo dependencies across all workspace crate manifests.
if crates_dir.exists():
    for manifest in sorted(crates_dir.glob("*/Cargo.toml")):
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        for section in ("dependencies", "dev-dependencies", "build-dependencies"):
            deps = data.get(section, {})
            if isinstance(deps, dict):
                for dep_name, dep_spec in deps.items():
                    if not (isinstance(dep_spec, dict) and isinstance(dep_spec.get("path"), str)):
                        errors.append(
                            f"{manifest}: non-workspace dependency {dep_name!r} in [{section}]"
                        )

for rs_path in rs_files:
    raw_bytes = rs_path.read_bytes()
    if b"\r\n" in raw_bytes:
        errors.append(f"{rs_path}: contains CRLF line endings; expected LF")
    lines = raw_bytes.decode("utf-8").splitlines()

    if not any(line.strip() == "// SPDX-License-Identifier: Apache-2.0" for line in lines[:3]):
        errors.append(f"{rs_path}:1: missing '// SPDX-License-Identifier: Apache-2.0' in first 3 lines")

    in_block_comment = False
    for idx, line in enumerate(lines):
        lineno = idx + 1
        stripped = line.strip()

        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
            continue
        if stripped.startswith("/*"):
            if "*/" not in stripped[2:]:
                in_block_comment = True
            continue
        if stripped.startswith("//"):
            continue

        code_part = line.split("//", 1)[0]

        if "todo!(" in code_part or "unimplemented!(" in code_part:
            errors.append(f"{rs_path}:{lineno}: stub macro found in source code")
        if "NotImplementedError" in code_part:
            errors.append(f"{rs_path}:{lineno}: NotImplementedError found in source code")

        if "#[ignore" in code_part:
            prev_line = lines[idx - 1] if idx > 0 else ""
            context = f"{prev_line}\n{line}"
            if not issue_ref_re.search(context):
                errors.append(
                    f"{rs_path}:{lineno}: #[ignore requires an issue reference (#123 or https://) on this or previous line"
                )

        if rs_vacuous_re.search(code_part):
            errors.append(f"{rs_path}:{lineno}: vacuous Rust assertion")

        if (
            "#![forbid(unsafe_code)]" in stripped
            or "#![deny(unsafe_op_in_unsafe_fn)]" in stripped
        ):
            continue

        if unsafe_item_re.search(code_part):
            window = lines[max(0, idx - 6) : idx + 1]
            if not any("// SAFETY:" in w for w in window):
                errors.append(
                    f"{rs_path}:{lineno}: unsafe item missing '// SAFETY:' proof within preceding 6 lines"
                )

for py_path in py_files:
    lines = py_path.read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines):
        lineno = idx + 1
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if "NotImplementedError" in line:
            errors.append(f"{py_path}:{lineno}: NotImplementedError found in source code")
        if "todo!(" in line or "unimplemented!(" in line:
            errors.append(f"{py_path}:{lineno}: Rust stub marker found in Python source")
        if py_vacuous_re.search(line):
            errors.append(f"{py_path}:{lineno}: vacuous Python assertion 'assert True'")

if errors:
    for err in errors:
        print(f"AUDIT FAILURE: {err}", file=sys.stderr)
    sys.exit(1)

print(
    f"Static audit passed: {len(rs_files)} Rust files and {len(py_files)} Python files verified."
)
PY

echo "=== ALL FALSIFIER GATES PASSED ==="
