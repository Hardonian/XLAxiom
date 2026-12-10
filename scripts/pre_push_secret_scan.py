# SPDX-License-Identifier: Apache-2.0
"""Pre-push and pre-commit secret and local-path scanner for XLAxiom."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ScanRule:
    """Named regular-expression rule for detecting leaked secrets or local paths."""

    rule_id: str
    description: str
    pattern: re.Pattern[str]


@dataclass(frozen=True)
class Finding:
    """Location and rule metadata for a single secret-scan match."""

    path: str
    line_number: int
    rule_id: str
    description: str


def _build_rules() -> tuple[ScanRule, ...]:
    # Construct patterns via string concatenation so the scanner never flags itself.
    aws_pat = r"\b" + "AKIA" + r"[A-Za-z0-9]{16}\b"
    gh_pat = r"\b(?:gh" + r"p|gh" + r"o)_[A-Za-z0-9]{20,}\b|\bgithub_" + r"pat_[A-Za-z0-9_]{20,}\b"
    pypi_pat = r"\bpypi" + r"-[A-Za-z0-9_-]{16,}\b"
    slack_pat = r"\bxox" + r"[baprs]-[A-Za-z0-9-]{10,}\b"
    openai_pat = r"\bsk" + r"-[A-Za-z0-9]{20,}\b"
    pem_pat = "-----BEGIN " + r"(?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    bearer_pat = r"\bBearer\s+" + r"[A-Za-z0-9._~+/=-]{16,}"
    win_path_pat = "Users" + r"[/\\]" + "scott"
    lin_path_pat = "/home/" + "scott"

    return (
        ScanRule("aws-access-key", "AWS access key ID", re.compile(aws_pat)),
        ScanRule("github-pat", "GitHub personal access token", re.compile(gh_pat)),
        ScanRule("pypi-token", "PyPI API token", re.compile(pypi_pat)),
        ScanRule("slack-token", "Slack API token", re.compile(slack_pat)),
        ScanRule("openai-key", "OpenAI-style API key", re.compile(openai_pat)),
        ScanRule("pem-private-key", "PEM private key header", re.compile(pem_pat)),
        ScanRule("bearer-secret", "HTTP Bearer credential", re.compile(bearer_pat, re.IGNORECASE)),
        ScanRule(
            "local-path-windows",
            "Leaked developer Windows path",
            re.compile(win_path_pat, re.IGNORECASE),
        ),
        ScanRule("local-path-linux", "Leaked developer Linux path", re.compile(lin_path_pat)),
    )


RULES: tuple[ScanRule, ...] = _build_rules()
HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def _is_redacted(line: str, match: re.Match[str]) -> bool:
    if "****" in match.group(0):
        return True
    start = match.start()
    while start > 0 and not line[start - 1].isspace():
        start -= 1
    end = match.end()
    while end < len(line) and not line[end].isspace():
        end += 1
    return "****" in line[start:end]


def _scan_text(path: str, raw_bytes: bytes, rules: tuple[ScanRule, ...]) -> list[Finding]:
    if b"\x00" in raw_bytes:
        return []
    text = raw_bytes.decode("utf-8", errors="replace")
    findings: list[Finding] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for rule in rules:
            for match in rule.pattern.finditer(line):
                if _is_redacted(line, match):
                    continue
                findings.append(
                    Finding(
                        path=path,
                        line_number=line_number,
                        rule_id=rule.rule_id,
                        description=rule.description,
                    )
                )
                break
    return findings


def _run_git(args: Sequence[str], repo_root: Path) -> bytes:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed (exit {proc.returncode}): {stderr}")
    return proc.stdout


def _repo_root() -> Path:
    out = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"],
        stderr=subprocess.STDOUT,
    )
    return Path(out.decode("utf-8").strip())


def _scan_staged(repo_root: Path, rules: tuple[ScanRule, ...]) -> tuple[int, list[Finding]]:
    raw_names = _run_git(
        ["diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"],
        repo_root,
    )
    staged_paths = [p.decode("utf-8", errors="replace") for p in raw_names.split(b"\x00") if p]

    findings: list[Finding] = []
    seen: set[tuple[str, int, str]] = set()

    for rel_path in staged_paths:
        blob = _run_git(["show", f":{rel_path}"], repo_root)
        for item in _scan_text(rel_path, blob, rules):
            key = (item.path, item.line_number, item.rule_id)
            if key not in seen:
                seen.add(key)
                findings.append(item)

    diff_bytes = _run_git(["diff", "--cached", "--no-color", "-U0"], repo_root)
    current_path = "<staged-diff>"
    current_line = 0
    for raw_line in diff_bytes.decode("utf-8", errors="replace").splitlines():
        if raw_line.startswith("+++ b/"):
            current_path = raw_line[6:]
            continue
        if raw_line.startswith("+++ ") or raw_line.startswith("--- "):
            continue
        hunk_match = HUNK_HEADER_RE.match(raw_line)
        if hunk_match:
            current_line = int(hunk_match.group(1))
            continue
        if raw_line.startswith("+"):
            added_line = raw_line[1:]
            for rule in rules:
                for match in rule.pattern.finditer(added_line):
                    if _is_redacted(added_line, match):
                        continue
                    key = (current_path, current_line, rule.rule_id)
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            Finding(
                                path=current_path,
                                line_number=current_line,
                                rule_id=rule.rule_id,
                                description=rule.description,
                            )
                        )
                    break
            current_line += 1

    return len(staged_paths), findings


def _scan_tracked(repo_root: Path, rules: tuple[ScanRule, ...]) -> tuple[int, list[Finding]]:
    raw_names = _run_git(["ls-files", "-z"], repo_root)
    tracked_paths = [p.decode("utf-8", errors="replace") for p in raw_names.split(b"\x00") if p]

    scanned = 0
    findings: list[Finding] = []
    for rel_path in tracked_paths:
        file_path = repo_root / rel_path
        if not file_path.is_file():
            continue
        scanned += 1
        findings.extend(_scan_text(rel_path, file_path.read_bytes(), rules))
    return scanned, findings


def _print_remediation(findings: Sequence[Finding]) -> None:
    print("ERROR: Secret or local-path scan detected potential leaks:", file=sys.stderr)
    for item in findings:
        print(
            f"  - {item.path}:{item.line_number}: [{item.rule_id}] {item.description}",
            file=sys.stderr,
        )
    print(
        "\nRemediation & rollback instructions:\n"
        "  1. Remove the secret or developer local path from the listed file(s), "
        "and rotate any exposed token immediately.\n"
        "  2. If the file is staged for commit, unstage it without losing local edits:\n"
        "       git restore --staged <file>\n"
        "  3. If the change was already committed locally (not yet pushed), "
        "undo the commit while keeping edits:\n"
        "       git reset --soft HEAD~1\n"
        "  4. Re-run `uv run python scripts/pre_push_secret_scan.py` (or `--staged`) "
        "until 0 findings remain.",
        file=sys.stderr,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scan XLAxiom tracked files or staged changes for leaked credentials, "
            "private keys, and developer local paths."
        )
    )
    parser.add_argument(
        "--staged",
        action="store_true",
        help="Scan the staged Git index diff and staged files instead of all tracked files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        repo_root = _repo_root()
        if args.staged:
            scanned_count, findings = _scan_staged(repo_root, RULES)
            scope = "staged file(s) and index diff"
        else:
            scanned_count, findings = _scan_tracked(repo_root, RULES)
            scope = "tracked file(s)"
    except (RuntimeError, subprocess.CalledProcessError, OSError) as exc:
        print(f"ERROR: secret scan failed to inspect repository: {exc}", file=sys.stderr)
        return 2

    if findings:
        _print_remediation(findings)
        return 1

    print(f"Secret scan passed: {scanned_count} {scope} scanned, 0 findings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
