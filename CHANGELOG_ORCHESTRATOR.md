# XLAxiom Orchestrator Changelog

This log tracks the multi-phase Antigravity orchestrator rollout for XLAxiom, recording baseline state, governance gates, verified invariants, and deterministic rollback procedures.

---

## Phase 0 — Baseline Verification Snapshot

- **Base Commit**: `2298fed` (`chore(ci): remove duplicate spdx-audit.yml and deduplicate ATTRIBUTION.md`)
- **Isolated Worktree**: `../XLAxiom-worktrees/chore-antigravity-orchestrator-gates`
- **Branch**: `chore/antigravity-orchestrator-gates`
- **Toolchain Observed**:
  - `rustc 1.98.1` (`cargo 1.98.1`) with `wasm32-unknown-unknown` installed
  - `uv 0.13.5` (Python `3.13.9`, `uv.lock` resolving 103 packages)
- **Pre-existing Python Suite Baseline**:
  - `uv run ruff check .`: 0 errors
  - `uv run ruff format --check .`: 200 files formatted
  - `uv run mypy src`: 0 issues across 76 source files
  - `uv run pytest -q`: 553 passed, 5 skipped (optional PyTorch FX and GPU hardware tests skipped on CPU-only host without `torch`)
  - `uv run xlaxiom corpus validate --corpus corpus/findings.json`: 14 entries validated (`known-historical: 1`, `metamorphic-property: 13`, `reproduced-finding: 0`)

---

## Phase 1 — Antigravity Orchestrator Gates & `no_std` `xlaxiom-core`

### Deliverables Added
- `.gitattributes`: Enforces strict LF (`eol=lf`) for `*.sh` and `*.rs` while preserving `* text=auto`.
- `.antigravity/agents/xlaxiom-builder.md`: Executor agent specification codifying Rust/Python compiler standards (`#![forbid(unsafe_code)]` on pure crates, `#![deny(unsafe_op_in_unsafe_fn)]` + `// SAFETY:` proofs on FFI crates, SPDX `Apache-2.0` headers, zero third-party Cargo crates), isolated Git worktree workflow, mandatory 7-gate falsifier exit checks, Two-Strike Escalation rule, and zero-stub rule.
- `.antigravity/agents/xlaxiom-auditor.md`: Clean-context `/teamwork` critic specification codifying read-only discipline (`git status --porcelain` clean), full diff inspection (`git diff <base>..HEAD`), IEEE-754/overflow/SSA/Shardy/crypto/FFI soundness checklists, mutation-sharpness checks, and structured audit report schema (`STATUS`, `BLOCKING_FINDINGS`, `NON_BLOCKING_NOTES`, `SAFETY_AUDIT`, `FALSIFIER_AUDIT`).
- `Cargo.toml` & `crates/xlaxiom-core`:
  - Workspace (`resolver = "2"`, `version = "3.2.0"`, `edition = "2021"`, `license = "Apache-2.0"`, `rust-version = "1.80"`, `unsafe_op_in_unsafe_fn = "deny"`, `missing_debug_implementations = "warn"`, `clippy::all = "deny"`).
  - Pure `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]`, zero third-party dependencies) crate implementing:
    - `error::CoreError`: `Debug`, `Clone`, `PartialEq`, `Eq`, `core::fmt::Display`, `core::error::Error`.
    - `sha256`: FIPS 180-4 streaming `Sha256`, `sha256`, RFC 2104/4231 `hmac_sha256`, constant-time `ct_eq_32`, `hex_encode`, strict lowercase `hex_decode_32`.
    - `dtype::DType`: `F16`, `BF16`, `F32`, `F64`, `I32`, `I64`, `Bool` with `byte_width()`, `is_float()`, `mlir_name()`, `from_mlir_name()`.
    - `shape::Shape`: positive-dim validation + 0-D scalar support, overflow-checked `checked_num_elements()` and `checked_byte_len()`, NumPy/XLA `broadcast_with()`.
    - `ulp`: `i128` ordered `ulp_distance_f32` / `ulp_distance_f64` (`-0.0`/`+0.0`, adjacent subnormals, NaN asymmetry, `-f64::MAX` vs `+f64::MAX`), `same_sign_zero_f32`, `same_bits_or_both_nan_f32`, `bf16_bits_to_f32`, and `f32_to_bf16_bits_rne`.
    - `prng::SplitMix64`: deterministic PRNG (`next_u64`, `next_f32_unit`, `next_f32_range`, `next_edge_f32`).
- `scripts/verify_falsifiers.sh`: Strict-LF 7-gate falsifier harness (`cargo fmt --all -- --check`, `cargo clippy -D warnings`, `wasm32-unknown-unknown` `no_std` check, `cargo test`, milestone verification binaries hook, Python `uv` / `ruff` / `mypy` / `pytest` / `corpus validate`, and static audit of zero-stubs, SPDX headers, zero third-party Cargo deps, and `// SAFETY:` proofs).

### Invariants Proven
- `cargo fmt --all -- --check`: passes with 0 formatting diffs.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`: passes with 0 warnings/errors.
- `cargo check -p xlaxiom-core --no-default-features --target wasm32-unknown-unknown`: compiles cleanly in bare-metal `no_std` + `alloc` mode.
- `cargo test --workspace --all-features`: 19/19 unit tests pass, including NIST FIPS 180-4 SHA-256 vectors, RFC 4231 HMAC-SHA256 vectors 1/2/3/4/6, constant-time bit flip checks, strict lowercase hex rejection, `Shape` overflow (`[usize::MAX, 2]`), broadcasting, `-f64::MAX` vs `+f64::MAX` ULP distance, BF16 RNE tie-to-even + quiet NaN preservation, and deterministic `SplitMix64` edge coverage.
- Python + Corpus gates (`uv lock --check`, `ruff`, `mypy src`, `pytest`, `xlaxiom corpus validate`): 553 passed, 5 skipped (no PyTorch/GPU on host), 0 lint/type errors, 14 corpus entries validated.
- Static audit (Gate 7): 7 `.rs` files in `crates/` and 76 `.py` files in `src/` pass zero-stub, SPDX, zero-dependency Cargo, and `// SAFETY:` verification.

### Rollback Commands
To revert Phase 1 commits while preserving branch history:
```bash
git revert --no-commit 2298fed..HEAD && git commit -m "chore(governance): revert Phase 1 orchestrator gates"
```

To reset the local isolated worktree directly back to Phase 0 baseline (`2298fed`):
```bash
git reset --hard 2298fed
```

To remove the isolated Phase 1 worktree and branch from the main repository:
```bash
git worktree remove ../XLAxiom-worktrees/chore-antigravity-orchestrator-gates
git branch -D chore/antigravity-orchestrator-gates
```

---

## Phases 3–6 Orchestrator Ledger (`v3.3.0`)

| Phase | Branch | Tip SHA | Scope & Invariants Proven | Key Verification Metrics | Rollback Command |
|---|---|---|---|---|---|
| Phase 1 | `chore/antigravity-orchestrator-gates` | `b63b07e` | Orchestrator governance specs, `xlaxiom-core` (`#![no_std]`, `#![forbid(unsafe_code)]`), initial `verify_falsifiers.sh` | 19 core tests, `wasm32` `no_std` check, `553 passed / 5 skipped` pytest | `git revert -m 1 <merge_sha>` / `git reset --hard 2298fed` |
| Phase 3 | `feat/phase3-adversarial-fuzzing` | `45579c7` | `/swarm` (`@ir-fuzzer`, `@receipt-prover`, `@verifier`, `@monitor`): `xlaxiom-ir`, `xlaxiom-receipt`, `xlaxiom.receipts`, `stablehlo.py` ops | `12,000` differential fuzz iterations (`24,000` MLIR roundtrips, `12,000` SPMD), 3x replay digest `af543b0c...2676`, `10/10` tamper vectors rejected | `git branch -D feat/phase3-adversarial-fuzzing` |
| Phase 4 | `feat/phase4-abi-edge-benchmarks` | `86064c2` | `/teamwork` Critic/Challenger/Auditor: `#![no_std]` `xlaxiom-pjrt-abi`, `SramArena`, `ffi_firewall`, `xlaxiom-bench`, `benchmarks/baseline.json` | Miri `16/16` std + `13/13` `no_std`; `peak_sram_bytes=736/32768`, `heap_allocations_in_sram_path=0` across 4 benchmark workloads; `66/66` Rust tests | `git branch -D feat/phase4-abi-edge-benchmarks` |
| Phase 5 | `chore/phase5-ci-release-hardening` | `0a274f4` | `xlaxiom-ir::cost`, `xlaxiom-compile`, `xlaxiom.interop` (`IncrementalReceiptCache`), CLI `compile`/`receipt verify`, 8-gate CI + `pre_push_secret_scan.py`, `Dockerfile` | All 8 gates green (`76/76` Rust tests, Miri `19/19` + `13/13`, `567 passed / 5 skipped` pytest with `0` warnings, `403` tracked files scanned = `0` findings) | `git branch -D chore/phase5-ci-release-hardening` |
| Phase 6 | `release/xlaxiom-orchestrator-next` | Convergence commit on top of `261dc0e` | Upstream `#54`/`#55` merge, crate doc-tests, `3.3.0` version/lockfile sync, `CHANGELOG.md`/`roadmap.md`/`.antigravity/ROADMAP_NEXT.md` | Full 8-gate exit gate + `cargo test --doc --workspace --all-features --locked` + `uv build` / `twine check` / `verify_distribution.py --tag v3.3.0` | `git revert -m 1 <merge_sha>` |

### Benchmark Baseline (`benchmarks/baseline.json`)

- `core.sha256_ulp_64k`: `54.1253 ms` median (`p95 = 61.6126 ms`, `3695.13 ops/s`)
- `ir.stablehlo_shardy_4pass_compile`: `7.0996 ms` median (`p95 = 8.5945 ms`, `8451.18 ops/s`)
- `receipt.merkle_prove_verify`: `39.8342 ms` median (`p95 = 40.7103 ms`, `1255.20 ops/s`)
- `pjrt_abi.sram_compile_execute`: `23.0308 ms` median (`p95 = 24.2130 ms`, `3473.61 ops/s`, `peak_sram_bytes = 736 / 32768`, `heap_allocations_in_sram_path = 0`)

