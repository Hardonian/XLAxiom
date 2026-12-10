# XLAxiom Orchestrator Release Integration Bundle (`release/xlaxiom-orchestrator-next`)

This document records the Phase 1, Phase 3, Phase 4, and Phase 5 release integration ledger for `release/xlaxiom-orchestrator-next`, prepared in the isolated worktree `../XLAxiom-worktrees/release-xlaxiom-orchestrator-next` without mutating `../XLAxiom` (`main`).

---

## 1. Integration Topology & Exact `git merge --no-ff` Commands

- **Common Ancestor (`main` merge-base / Phase 0 baseline)**: `2298fed25211d1037d40ce688a6b8845d30abb75` (`2298fed`, `chore(ci): remove duplicate spdx-audit.yml and deduplicate ATTRIBUTION.md`)
- **Starting Branch (Phase 1)**: `chore/antigravity-orchestrator-gates` (`b63b07e1ee6b4d4f8a81e9df336aea6329a77b63`)
- **Integration Branch**: `release/xlaxiom-orchestrator-next`
- **Isolated Worktree**: `../XLAxiom-worktrees/release-xlaxiom-orchestrator-next`

### Exact Worktree Creation & Sequential Merge Commands

```bash
git -C ../XLAxiom worktree add -b release/xlaxiom-orchestrator-next \
  ../XLAxiom-worktrees/release-xlaxiom-orchestrator-next \
  chore/antigravity-orchestrator-gates

cd ../XLAxiom-worktrees/release-xlaxiom-orchestrator-next

git merge --no-ff feat/phase3-adversarial-fuzzing \
  -m "Merge branch 'feat/phase3-adversarial-fuzzing' into release/xlaxiom-orchestrator-next"

git merge --no-ff feat/phase4-abi-edge-benchmarks \
  -m "Merge branch 'feat/phase4-abi-edge-benchmarks' into release/xlaxiom-orchestrator-next"

git merge --no-ff chore/phase5-ci-release-hardening \
  -m "Merge branch 'chore/phase5-ci-release-hardening' into release/xlaxiom-orchestrator-next"
```

### Resulting Integration Merge Commits

| Order | Source Branch | Source Tip SHA | `--no-ff` Merge Commit SHA | Parents (`P1` `P2`) |
|---|---|---|---|---|
| Base (Phase 1) | `chore/antigravity-orchestrator-gates` | `b63b07e1ee6b4d4f8a81e9df336aea6329a77b63` | — (starting tip) | `66e0e5120afbab718b7dbca9b6990cd9a4ca4865` |
| Merge 1 (Phase 3) | `feat/phase3-adversarial-fuzzing` | `45579c7afbb58c916921c661bcf2cb2faf6b68ea` | `20417d4cc23d3d805a9b557a0a4ac3d69270689e` | `b63b07e` `45579c7` |
| Merge 2 (Phase 4) | `feat/phase4-abi-edge-benchmarks` | `86064c2a16cb0d8508c49cafdddc1162bd9fb4a1` | `6d8ff842b1acbad099bbb87fc7c783b8e9a6ee80` | `20417d4` `86064c2` |
| Merge 3 (Phase 5) | `chore/phase5-ci-release-hardening` | `0a274f4f717e7fadc9843b89bd7306a4b3ac20c6` | `aeefa863de928ae0f113138cb36684af7fb4cc0e` | `6d8ff84` `0a274f4` |

---

## 2. Squash-Ready PR Summaries

### PR 1 — Phase 1: Antigravity Orchestrator Gates & `#![no_std]` `xlaxiom-core`

- **Branch**: `chore/antigravity-orchestrator-gates`
- **Worktree**: `../XLAxiom-worktrees/chore-antigravity-orchestrator-gates`
- **Base -> Tip**: `2298fed25211d1037d40ce688a6b8845d30abb75..b63b07e1ee6b4d4f8a81e9df336aea6329a77b63` (15 files changed, +1,755 insertions)
- **Suggested Squash Commit Title**: `chore(governance,core): add Antigravity orchestrator gates and no_std xlaxiom-core`
- **Exact Constituent Commits**:
  - `66e0e5120afbab718b7dbca9b6990cd9a4ca4865` (`66e0e51`) — `feat(core): initialize xlaxxiom-core workspace with initial datatypes, PRNG, and error handling`
  - `b63b07e1ee6b4d4f8a81e9df336aea6329a77b63` (`b63b07e`) — `chore(governance): add Antigravity orchestrator gates and no_std xlaxiom-core`
- **Summary of Changes**:
  - Added `.antigravity/agents/xlaxiom-builder.md`, `.antigravity/agents/xlaxiom-auditor.md`, `.gitattributes` (strict LF for `*.sh` and `*.rs`), `CHANGELOG_ORCHESTRATOR.md`, and the `scripts/verify_falsifiers.sh` verification harness.
  - Initialized the Rust Cargo workspace (`Cargo.toml`, `Cargo.lock`, `edition = "2021"`, `rust-version = "1.80"`, `version = "3.2.0"`, `license = "Apache-2.0"`, `unsafe_op_in_unsafe_fn = "deny"`, `clippy::all = "deny"`, zero third-party crates).
  - Implemented `crates/xlaxiom-core` (`#![cfg_attr(not(feature = "std"), no_std)]`, `#![forbid(unsafe_code)]`, `alloc`-ready): `error::CoreError`, FIPS 180-4 `sha256` & RFC 2104/4231 `hmac_sha256` with constant-time `ct_eq_32` and strict lowercase hex codecs, `dtype::DType`, overflow-checked `shape::Shape` with NumPy/XLA broadcasting, IEEE-754 `ulp` distance & `bf16` RNE conversions, and deterministic `prng::SplitMix64`.

### PR 2 — Phase 3: Typed StableHLO/Shardy IR, Differential Fuzzer & Proof-Carrying Receipts

- **Branch**: `feat/phase3-adversarial-fuzzing`
- **Worktree**: `../XLAxiom-worktrees/feat-phase3-adversarial-fuzzing`
- **Base -> Tip**: `b63b07e1ee6b4d4f8a81e9df336aea6329a77b63..45579c7afbb58c916921c661bcf2cb2faf6b68ea` (24 files changed, +14,482 / -18 lines)
- **Integration Merge SHA**: `20417d4cc23d3d805a9b557a0a4ac3d69270689e` (`20417d4`)
- **Suggested Squash Commit Title**: `feat(ir,receipt): add StableHLO/Shardy differential fuzzer and xlaxiom.receipt.v1 verifier`
- **Exact Constituent Commits**:
  - `582e2a48f0667b6dd76695543bb2f60838e817d4` (`582e2a4`) — `chore(phase3): scaffold xlaxiom-ir and xlaxiom-receipt workspace crates`
  - `d49e2165a40a7812112841996e95075850bb4af8` (`d49e216`) — `feat: add initial error types, IR definitions, MLIR bindings, and verification logic for xlaixom-ir`
  - `4a2880bd39fbca9012bcffed1eeb8492c852f41f` (`4a2880b`) — `feat(ir): implement StableHLO/Shardy IR, passes, SPMD interpreter, 12k diff fuzzer, and Python lowerings`
  - `f1d24ef3a74825b65f4f88618146dd297b133cf5` (`f1d24ef`) — `Merge swarm/phase3-ir-fuzzer into feat/phase3-adversarial-fuzzing`
  - `7f428a405fb9b0fd1f5a0d5765d2eb0f9391f6d2` (`7f428a4`) — `feat: add xlaxiom-receipt crate and python bindings for receipt verification and tamper detection`
  - `688d9cd90478c8ff368b184a4394560e2807cbff` (`688d9cd`) — `feat: implement deterministic compilation receipts and canonical JSON verification`
  - `45579c7afbb58c916921c661bcf2cb2faf6b68ea` (`45579c7`) — `Merge swarm/phase3-receipt-prover into feat/phase3-adversarial-fuzzing`
- **Summary of Changes**:
  - Implemented `crates/xlaxiom-ir` (`#![forbid(unsafe_code)]`, zero third-party deps): typed StableHLO + OpenXLA Shardy IR (`ir`, `verify`), MLIR printer/parser (`mlir`), IEEE-754 safe pass pipeline (`ShardyPropagationAndCollectivePass`, `Ieee754SafeAlgebraicSimplifyPass`, `CommonSubexpressionEliminationPass`, `DeadCodeEliminationPass`, plus `UnsafeFastMathMutationPass` negative control), global reference & multi-device SPMD interpreter (`interp`), bounded differential fuzzer & delta-minimizer (`fuzzer`), `tests/regression_seeds.rs`, and the `xlaxiom-diff-fuzz` verification binary.
  - Implemented `crates/xlaxiom-receipt` (`#![forbid(unsafe_code)]`, zero third-party deps): `xlaxiom.receipt.v1` deterministic proof-carrying compilation receipts (`receipt`) with strict canonical JSON parsing (`MAX_JSON_DEPTH = 64`), RFC 6962 domain-separated Merkle trees (`merkle`, preventing CVE-2012-2459 tail duplication), 10-vector tamper suite (`tamper`), and the `xlaxiom-receipt-verify` binary.
  - Added Python canonical receipt parity and StableHLO lowering updates (`src/xlaxiom/receipts.py`, `src/xlaxiom/stablehlo.py`, `tests/unit/test_receipts.py`, `tests/unit/test_stablehlo.py`).

### PR 3 — Phase 4: `#![no_std]` PJRT C-ABI Plugin, Zero-Heap SRAM Arena & Benchmark Gate

- **Branch**: `feat/phase4-abi-edge-benchmarks`
- **Worktree**: `../XLAxiom-worktrees/feat-phase4-abi-edge-benchmarks`
- **Base -> Tip**: `45579c7afbb58c916921c661bcf2cb2faf6b68ea..86064c2a16cb0d8508c49cafdddc1162bd9fb4a1` (22 files changed, +8,278 / -89 lines)
- **Integration Merge SHA**: `6d8ff842b1acbad099bbb87fc7c783b8e9a6ee80` (`6d8ff84`)
- **Suggested Squash Commit Title**: `feat(abi,bench): add no_std PJRT C-ABI plugin, zero-heap SRAM arena, and benchmark gate`
- **Exact Constituent Commits**:
  - `7400d48c562203709676ca7f1e6e84102d8e2480` (`7400d48`) — `feat: add xlaxium-pjrt-abi crate with zero-heap SRAM arena and C ABI bindings`
  - `8f2220ab39141e1c8b073dd87b429e4c6f522ffa` (`8f2220a`) — `feat(phase4): complete xlaxiom-pjrt-abi, xlaxiom-bench, baseline, and verifier gates`
  - `389b19fe32f90d2fac66a4a9fa2c6b2b6e8d6edc` (`389b19f`) — `fix(abi,ir): enforce isize::MAX bounds, pre-borrow disjointness, and bounded MLIR literals`
  - `86064c2a16cb0d8508c49cafdddc1162bd9fb4a1` (`86064c2`) — `fix(abi): enforce pre-borrow disjointness in receipt_digest and to_host`
- **Summary of Changes**:
  - Implemented `crates/xlaxiom-pjrt-abi` (`#![cfg_attr(not(feature = "std"), no_std)]`, `#![deny(unsafe_op_in_unsafe_fn)]`, `// SAFETY:` proofs on all `unsafe` items): `#[repr(C)]` PJRT C ABI descriptors (`abi`), fixed-capacity zero-heap `SramArena` (`sram`), ABI firewall & bounds validator (`validate`: `AbiSizedStruct`, `isize::MAX` / address-wraparound checks, pre-borrow `ranges_are_disjoint`, `ffi_firewall` `catch_unwind` boundary), `extern "C"` entrypoints (`entrypoints`), execution planner (`plan`), safe Rust wrappers (`safe`), and adversarial/contract/SRAM test suites (`abi_contracts`, `challenger_adversarial`, `zero_heap_sram`).
  - Implemented `crates/xlaxiom-bench` (`#![forbid(unsafe_code)]`), `benchmarks/baseline.json` (`xlaxiom.bench.v1` covering `core.sha256_ulp_64k`, `ir.stablehlo_shardy_4pass_compile`, `receipt.merkle_prove_verify`, and `pjrt_abi.sram_compile_execute`), `xlaxiom-bench-gate` binary, and Python schema contract tests (`tests/unit/test_rust_bench_contract.py`).
  - Hardened MLIR literal parsing in `crates/xlaxiom-ir/src/mlir.rs` (`tests/regression_seeds.rs`) and extended `scripts/verify_falsifiers.sh` for `xlaxiom-pjrt-abi` and `xlaxiom-bench-gate`.

### PR 4 — Phase 5: Shardy Cost Estimator, `xlaxiom-compile`, Python Interop & CI/Security Hardening

- **Branch**: `chore/phase5-ci-release-hardening`
- **Worktree**: `../XLAxiom-worktrees/chore-phase5-ci-release-hardening`
- **Base -> Tip**: `86064c2a16cb0d8508c49cafdddc1162bd9fb4a1..0a274f4f717e7fadc9843b89bd7306a4b3ac20c6` (25 files changed, +3,307 / -40 lines)
- **Integration Merge SHA**: `aeefa863de928ae0f113138cb36684af7fb4cc0e` (`aeefa86`)
- **Suggested Squash Commit Title**: `feat(interop,ci,security): add Shardy cost estimator, xlaxiom-compile CLI, and 8-gate release hardening`
- **Exact Constituent Commits**:
  - `c64acfc3c700c6287fc401f876a8844e9e409460` (`c64acfc`) — `feat(interop,cost): add Shardy cost estimator, xlaxiom-compile CLI, Python cache bridge, and model probe fix`
  - `0a274f4f717e7fadc9843b89bd7306a4b3ac20c6` (`0a274f4`) — `chore(ci,security): wire 8-gate falsifiers, secret scanner, container/cloudbuild parity, and receipt CLI`
- **Summary of Changes**:
  - Added `crates/xlaxiom-ir/src/cost.rs` (`estimate_module_cost`, `ModuleCostReport`) for static FLOP, peak live memory, and per-device Shardy ICI collective byte accounting, plus `crates/xlaxiom-pjrt-abi/src/bin/xlaxiom-compile.rs` (`tests/compile_cli.rs`) emitting `xlaxiom.compile.v1` JSON + `xlaxiom.receipt.v1` receipts.
  - Added Python-Rust compiler interop and fail-closed `IncrementalReceiptCache` (`src/xlaxiom/interop.py`, `src/xlaxiom/__init__.py`), `xlaxiom receipt verify` and `xlaxiom compile` CLI commands (`src/xlaxiom/cli.py`), portable `gpu_environment_dir()` probing in `src/xlaxiom/hardware.py`, `np.ones` + `np.errstate(all="ignore")` dtype probing in `src/xlaxiom/model.py`, and unit tests (`tests/unit/test_interop.py`, `tests/unit/test_cli_receipt.py`).
  - Wired 8-gate falsifiers (`scripts/verify_falsifiers.sh` including Gate 3 cross-target/Miri checks and Gate 8 secret/local-path scan via `scripts/pre_push_secret_scan.py`), CI `falsifier-gate` (`.github/workflows/ci.yml`), release/publish Rust verification (`.github/workflows/release.yml`, `.github/workflows/publish.yml`), `.pre-commit-hooks.yaml`, multi-stage `Dockerfile` + `cloudbuild.yaml`, `SECURITY.md`, and local-path scrubbing in `docs/experiments/epyc-cuda13-compatibility.json`.

---

## 3. Per-Phase `git revert` Rollback Commands

Because Phases 3, 4, and 5 were merged sequentially with `--no-ff` onto `release/xlaxiom-orchestrator-next` (where mainline parent `-m 1` is the integration branch state prior to each merge), roll back in **reverse dependency order** when reverting across dependent phases.

### 3.1 Rolling Back Merge Commits on `release/xlaxiom-orchestrator-next`

- **Rollback Phase 5 (`chore/phase5-ci-release-hardening`)**:
  ```bash
  git revert -m 1 aeefa863de928ae0f113138cb36684af7fb4cc0e
  ```
- **Rollback Phase 4 (`feat/phase4-abi-edge-benchmarks`)** *(requires Phase 5 reverted first because `xlaxiom-compile`, `xlaxiom-ir::cost`, and Gate 8 reference Phase 4 crates)*:
  ```bash
  git revert --no-commit -m 1 aeefa863de928ae0f113138cb36684af7fb4cc0e
  git revert --no-commit -m 1 6d8ff842b1acbad099bbb87fc7c783b8e9a6ee80
  git commit -m "chore(release): revert Phase 4 and Phase 5 from release/xlaxiom-orchestrator-next"
  ```
- **Rollback Phase 3 (`feat/phase3-adversarial-fuzzing`)** *(requires Phases 5 and 4 reverted first)*:
  ```bash
  git revert --no-commit -m 1 aeefa863de928ae0f113138cb36684af7fb4cc0e
  git revert --no-commit -m 1 6d8ff842b1acbad099bbb87fc7c783b8e9a6ee80
  git revert --no-commit -m 1 20417d4cc23d3d805a9b557a0a4ac3d69270689e
  git commit -m "chore(release): revert Phases 3, 4, and 5 from release/xlaxiom-orchestrator-next"
  ```
- **Rollback Phase 1 (`chore/antigravity-orchestrator-gates`)** *(after Phases 5, 4, and 3 are reverted back to `b63b07e`)*:
  ```bash
  git revert --no-commit 2298fed25211d1037d40ce688a6b8845d30abb75..b63b07e1ee6b4d4f8a81e9df336aea6329a77b63
  git commit -m "chore(governance): revert Phase 1 orchestrator gates"
  ```

### 3.2 Rolling Back Individual Feature/Chore Branches Directly

If reverting commits inside an individual phase branch prior to integration:

- **Phase 5 branch (`chore/phase5-ci-release-hardening`)**:
  ```bash
  git revert --no-commit 86064c2a16cb0d8508c49cafdddc1162bd9fb4a1..0a274f4f717e7fadc9843b89bd7306a4b3ac20c6
  git commit -m "chore(ci,security): revert Phase 5 hardening"
  ```
- **Phase 4 branch (`feat/phase4-abi-edge-benchmarks`)**:
  ```bash
  git revert --no-commit 45579c7afbb58c916921c661bcf2cb2faf6b68ea..86064c2a16cb0d8508c49cafdddc1162bd9fb4a1
  git commit -m "feat(abi,bench): revert Phase 4 PJRT ABI and benchmark gate"
  ```
- **Phase 3 branch (`feat/phase3-adversarial-fuzzing`)**:
  ```bash
  git revert --no-commit -m 1 45579c7afbb58c916921c661bcf2cb2faf6b68ea
  git revert --no-commit -m 1 f1d24ef3a74825b65f4f88618146dd297b133cf5
  git revert --no-commit 582e2a48f0667b6dd76695543bb2f60838e817d4
  git commit -m "feat(ir,receipt): revert Phase 3 IR fuzzer and receipt prover"
  ```
- **Phase 1 branch (`chore/antigravity-orchestrator-gates`)**:
  ```bash
  git revert --no-commit 2298fed25211d1037d40ce688a6b8845d30abb75..b63b07e1ee6b4d4f8a81e9df336aea6329a77b63
  git commit -m "chore(governance): revert Phase 1 orchestrator gates"
  ```

---

## 4. Mandatory Release Verification Gate

Run inside `../XLAxiom-worktrees/release-xlaxiom-orchestrator-next`:

```powershell
uv sync --extra dev --frozen
& "C:\Program Files\Git\bin\bash.exe" scripts/verify_falsifiers.sh
```

All 8 gates (`cargo fmt`, `cargo clippy`, `#![no_std]` / cross-target / Miri checks, `cargo test`, milestone verification binaries + `xlaxiom-compile`, Python `uv`/`ruff`/`mypy`/`pytest`/`xlaxiom corpus validate`, static zero-stub/SPDX/dependency/`// SAFETY:` audit, and `pre_push_secret_scan.py`) must exit `0` prior to committing or pushing.
