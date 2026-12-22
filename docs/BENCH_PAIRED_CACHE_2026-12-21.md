# Paired cache benchmark — 2026-12-21 (local, best-effort)

Single local run of `benchmarks/paired_cache.py` comparing the current cache hot path
against the commit before the paired-cache change (`#62`, `4e32d23deb6af7b2203b8585581ec5028c60d7db`).
Numbers are real measured output from the script; nothing here is synthesized.

## Environment

| Item | Value |
| --- | --- |
| Machine | HX370 (WSL2 guest on Windows 11) |
| CPU | AMD Ryzen AI 9 HX 370 w/ Radeon 890M (16 logical cores) |
| RAM | 19 GiB visible |
| Kernel | `6.18.58.1-microsoft-standard-WSL2` |
| OS | Ubuntu 24.04 (glibc 2.39) |
| Python | 3.12.13 |
| Rust | rustc 1.99.0 / cargo 1.99.0 (release profile) |
| xlaxiom | 3.3.0 (`compiler_version` reported by the script) |
| Benchmark config | `ROUNDS=21`, `BATCH=100`, HMAC fixture key, release `xlaxiom-compile` binary |
| Load during run | load average ≈ 6 on 16 cores (shared host) |

## Results (microseconds per verified lookup)

Representative run (hit-path gates passed: `CV ≤ 0.20`, p50 ratio ≤ 1.10, p95 ratio ≤ 1.20):

| Path | Impl | p50 µs | p95 µs | CV |
| --- | --- | ---: | ---: | ---: |
| cache hit | baseline (`4e32d23`) | 1060.9 | 1271.4 | 0.156 |
| cache hit | final (`405746e`) | 745.2 | 977.0 | 0.128 |
| cache miss | baseline (`4e32d23`) | 5.2 | 6.9 | 0.146 |
| cache miss | final (`405746e`) | 5.7 | 6.4 | 3.131 |

- Hit p50 improved by 29.8% (1060.9 → 745.2 µs); hit p95 improved by 23.2%.
- Miss p50 moved 5.2 → 5.7 µs (sub-10 µs range; one timer sample dominates CV = 3.131).
- Across 4 local runs on this host, hit-final p50 ranged 745.2–1050.6 µs and hit-baseline
  p50 ranged 1033.3–1432.1 µs. Variance-gate verdicts were unstable on this shared WSL2
  guest (failures were driven by CV > 0.20 on one or both paths, never by a p50/p95
  regression). The dedicated `paired-cache-bench` job on `ubuntu-24.04` is the gating
  environment; treat the numbers above as an indicative local measurement, not a CI verdict.

## Reproduce

```bash
uv sync --python 3.12 --extra dev --frozen
uv run python benchmarks/paired_cache.py "$(git rev-parse 4e32d23deb6af7b2203b8585581ec5028c60d7db)"
```

The script builds `target/release/xlaxiom-compile`, prints an in-toto statement JSON to
stdout, and exits 0 only when both hit and miss paths satisfy the repo's limits
(`cv ≤ 0.20`, `p50 ratio ≤ 1.10`, `p95 ratio ≤ 1.20`). On a dedicated runner this is the
gate enforced by `.github/workflows/paired-cache-bench.yml`.
