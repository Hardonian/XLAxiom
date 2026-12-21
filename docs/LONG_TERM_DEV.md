# XLAxiom Long-Term Developer Guide

This guide documents the architectural invariants, extension workflows, cross-repo receipt joins, error/ABI contracts, and constrained-environment developer rules for maintaining XLAxiom over the long term.

---

## 1. Adding a New StableHLO Op or OpenXLA Shardy Pass

Every IR or pass extension must preserve roundtrip canonicalization, IEEE-754 safety, static cost accounting, and differential fuzz coverage.

### Checklist for a New StableHLO Op
1. **IR definition (`crates/xlaxiom-ir/src/ir.rs`)**:
   - Add the variant to `OpKind` and its canonical mnemonic to `OpKind::mnemonic`.
   - Keep `Module`, `Operation`, and `ValueId` free of `unsafe` and third-party dependencies.
2. **Verifier (`crates/xlaxiom-ir/src/verify.rs`)**:
   - Enforce operand dominance, shape/rank/dtype rules, and return typed `IrError` variants (never panic on untrusted input).
3. **Canonical MLIR printer & strict parser (`crates/xlaxiom-ir/src/mlir.rs`)**:
   - Update `emit_mlir` and `Parser` so `emit_mlir(&parse_mlir(&emit_mlir(&m))?) == emit_mlir(&m)` holds deterministically.
4. **Reference & SPMD interpreters (`crates/xlaxiom-ir/src/interp.rs`)**:
   - Implement exact IEEE-754 semantics (signed zero, NaN payload/propagation, subnormals) in both `eval_reference` and `eval_spmd`.
5. **Static cost model (`crates/xlaxiom-ir/src/cost.rs`)**:
   - Account for FLOPs, live bytes, and any Shardy ICI collective bytes with checked arithmetic (`CoreError::ShapeOverflow` / `ByteLengthOverflow`).
6. **PJRT execution plan (`crates/xlaxiom-pjrt-abi/src/plan.rs`)**:
   - Lower the op into `PlanOpKind` and execute it inside the zero-heap `SramArena` without allocating on the global heap.
7. **Python canonical emitter (`src/xlaxiom/interop.py` & `src/xlaxiom/stablehlo.py`)**:
   - If exposed to Python `Workload` graphs, mirror the canonical MLIR syntax and cost calculation in `_emit_canonical_mlir_and_cost`.

### Checklist for a New Shardy or Optimization Pass
1. **Pass implementation (`crates/xlaxiom-ir/src/passes.rs`)**:
   - Implement `CompilerPass` with bounded iteration counts (fail closed with `IrError::ShardingDidNotConverge` or `IrError::ValueIdOverflow` rather than looping or wrapping).
   - Register the pass in `crates/xlaxiom-pjrt-abi/src/bin/xlaxiom-compile.rs` and `crates/xlaxiom-pjrt-abi/src/plan.rs`.
2. **Differential fuzz seeds & mutation checks**:
   - Add deterministic regression seeds to `crates/xlaxiom-ir/tests/regression_seeds.rs` exercising both valid rewrites and fail-closed rejection paths.
   - Extend `crates/xlaxiom-ir/src/fuzzer.rs` (`run_differential_fuzz` and `run_mutation_sharpness_checks`) so the new op/pass is sampled by `xlaxiom-diff-fuzz` and a deliberate semantic mutation (analogous to `UnsafeFastMathMutationPass`) is proven to be caught by the differential oracle.
   - Run `cargo run --release --locked --bin xlaxiom-diff-fuzz` (Gate 5 of `scripts/verify_falsifiers.sh`).

---

## 2. Proof-Carrying Receipts & Cross-Repo Joins (`hardonian-core` & `axiom-edge-lab`)

XLAxiom emits RFC 8785 canonical JSON (JCS) compilation receipts (`xlaxiom.receipt.v1`) and `in-toto` v1 benchmark/attestation statements (`https://in-toto.io/Statement/v1`).

### Cryptographic Join Key (`mlir_sha256`)
Across the Hardonian ecosystem, artifacts join deterministically by SHA-256 digest of the canonical MLIR text:

| Repository / Schema | Join Field | Binds To |
| --- | --- | --- |
| **XLAxiom** (`xlaxiom.receipt.v1`) | `source_ir_sha256` / `target_ir_sha256` | SHA-256 of canonical input/optimized StableHLO + Shardy MLIR (`emit_mlir`). |
| **XLAxiom** (`in-toto` Statement v1) | `subject[].digest.sha256` (`optimized.mlir`) | Matches `receipt.target_ir_sha256`. |
| **hardonian-core** | `mlir_sha256` / `receipt_sha256` | Cross-verifies compiler receipt integrity and Merkle pass log (`merkle_root`) before deployment policy admission. |
| **axiom-edge-lab** (`AxiomReceiptV3`) | `mlir_sha256` | Joins edge-runtime execution traces and SRAM telemetry to the exact verified `target_ir_sha256` compiled by XLAxiom. |

### Secure HMAC Key Transport
- `xlaxiom-compile` accepts signing keys over stdin via `--hmac-key-stdin` using a length-delimited frame: `[4-byte big-endian u32 key_len][raw key bytes][optional UTF-8 MLIR when --mlir -]`.
- Key bytes are held in an owned `ZeroizingKey` buffer that scrubs memory on drop and redacts `Debug` output.
- Process-argument key transport (`--hmac-key-hex`) is **disabled by default** and fails closed unless explicitly opted in with `--allow-insecure-hmac-key-arg` (or `XLAXIOM_ALLOW_INSECURE_HMAC_KEY_ARG=1` for legacy benchmark baselines). Never pass secret keys via CLI arguments in production callers.

---

## 3. StableHLO v1.0+ Version-Skew & VHLO Portable Bytecode Roadmap

- **Current supported wire format**: XLAxiom supports the pinned `1.0.0` canonical textual StableHLO profile (`crates/xlaxiom-ir/src/capability.rs`, `STABLEHLO_TEXT_PROFILE_VERSION = "1.0.0"`).
  - Unversioned legacy MLIR modules are accepted as `CompatibilityStatus::UnversionedLegacy`.
  - Explicit `attributes {xlaxiom.stablehlo_version = "1.0.0"}` modules are accepted as `CompatibilityStatus::Supported`.
  - Any other version (older, newer, or malformed) fails closed with `IrError::UnsupportedStablehloVersion`.
- **Upstream VHLO portable bytecode target**: OpenXLA StableHLO/VHLO portable bytecode specifies **5-year backward** and **2-year forward** compatibility (`VHLO_BACKWARD_COMPAT_YEARS = 5`, `VHLO_FORWARD_COMPAT_YEARS = 2`). Until a native VHLO codec is implemented, `negotiate_vhlo_bytecode_version` fails closed.
- **Golden test matrix**: Maintained in `crates/xlaxiom-ir/tests/version_skew_matrix.rs` and `tests/unit/test_interop.py`.

---

## 4. Exhaustive `IrError` Matching & ABI Stability Contract

- **Workspace exhaustive matching**: `crates/xlaxiom-ir/src/error.rs::IrError` is intentionally **not** marked `#[non_exhaustive]` while all Rust consumers live inside this workspace.
- **Compile-time ABI gate**: `crates/xlaxiom-pjrt-abi/src/plan.rs::map_ir_error_to_pjrt` exhaustively matches every `IrError` variant with no wildcard `_` arm. Adding any new `IrError` variant immediately fails compilation in `xlaxiom-pjrt-abi` until its `PJRT_Error_Code` mapping is explicitly reviewed and added.
- **Python callers**: Receive structured `ReceiptVerificationError(code, message)` codes from `src/xlaxiom/interop.py` and `src/xlaxiom/receipts.py`; compiler rejections map to typed codes (`unsupported_stablehlo_version`, `compiler_rejected_mlir`, `compiler_io_error`, etc.).
- **Future `#[non_exhaustive]` trigger**: Only add `#[non_exhaustive]` to `IrError` when `xlaxiom-ir` is published as an external semver crate on `crates.io` with third-party downstream Rust callers. Until then, keep exhaustive matching to prevent silent error-swallowing across the PJRT boundary.

---

## 5. Local / WSL2 / Termux Workflows & `SKIPPED_ENV` Rules

XLAxiom is designed to build and verify on CPU-only laptops, WSL2, and ARM64 Termux environments where CUDA GPUs, Cloud TPUs, or PyTorch (`torch`) are unavailable.

### Local vs. Scheduled Linux CI Compatibility Matrix

To prevent `SKIPPED_ENV` from becoming a permanent blind spot, every environment-gated suite has an explicit local allowance and a mandatory scheduled Linux CI lane in `.github/workflows/scheduled-compat-gates.yml` (weekly Sundays 06:00 UTC + `workflow_dispatch`):

| Capability / Suite | Local (Windows / WSL2 / Termux) | PR CI (`ci.yml` / `paired-cache-bench.yml`) | Scheduled Linux CI (`scheduled-compat-gates.yml`) | `SKIPPED_ENV` Reason Code |
| --- | --- | --- | --- | --- |
| 8-gate falsifiers, Rust/Miri, CPU `pytest` | **Mandatory** | **Mandatory** (`ubuntu-24.04` / matrix) | **Mandatory** | Never skipped |
| `hardonian-core` JCS & `AxiomReceiptV3` contract | **Mandatory** | **Mandatory** (`paired-cache-bench.yml`) | **Mandatory** (`provenance-contract-gate`) | Never skipped |
| Paired cache latency (`p50`/`p95`/`CV`) | Optional local check | **Mandatory** on IR/interop/bench PRs (30-day artifact retention) | On-demand via `workflow_dispatch` | Never skipped |
| VHLO portable bytecode (`stablehlo-translate`) | `SKIPPED_ENV` if binary absent | Not required on hosted PR runners | **Mandatory** (`vhlo-roundtrip` on `ubuntu-24.04`; fails loudly if missing) | `vhlo_toolchain_missing` |
| PyTorch FX & patch tests (`test_fx.py`, `test_patch_testing.py`) | `SKIPPED_ENV` unless `--extra torch` | **Mandatory** (`test-torch` job in `ci.yml`) | **Mandatory** (`torch-fx-lane` on `ubuntu-24.04`, forbids `torch_missing`) | `torch_missing` |
| CUDA GPU tests (`test_gpu_cuda.py`) | `SKIPPED_ENV` if no GPU | `SKIPPED_ENV` on CPU hosted runners | **Mandatory** on `[self-hosted, linux, gpu]` (`gpu-cuda-lane`, forbids `gpu_unavailable`) | `gpu_unavailable` |

### `SKIPPED_ENV` Ledger & Staleness Guard (`scripts/check_skipped_env.py`)
Validate pytest JUnit XML and receipt JSON `SKIPPED_ENV` entries locally or in CI:
```bash
# Enforce known reason codes, forbidden CI skips, and 14-day staleness limit
uv run python scripts/check_skipped_env.py \
  --mode scheduled-ci \
  --junit-xml pytest.xml \
  --forbid-reasons torch_missing \
  --max-stale-days 14
```
Any unknown/missing reason code, forbidden reason in `scheduled-ci`, or stale `last_executed_utc` beyond `--max-stale-days` fails closed with exit code `1`.

### Explicit `SKIPPED_ENV` Policy
When a hardware accelerator or optional Python extra is absent:
1. **Never fabricate pass verdicts or mock hardware metrics.** Emit an explicit `SKIPPED_ENV` status (with the missing capability recorded) for GPU/TPU/PyTorch-only suites while keeping all CPU/Rust/falsifier gates mandatory.
2. **Mandatory baseline on every environment** (CPU-only, WSL2, Termux):
   ```bash
   # Full 8-gate falsifier suite (fmt, clippy, no_std/miri when installed, tests,
   # milestone binaries, ruff, mypy, pytest, static SPDX/safety audit, secret scan)
   bash scripts/verify_falsifiers.sh

   # Paired cache regression benchmark against a trusted base commit
   uv run python benchmarks/paired_cache.py "$(git rev-parse main)"
   ```
3. **Optional PyTorch FX tests**: Only run when `--extra torch` is installed (`uv sync --extra dev --extra torch && uv run pytest tests/unit/test_fx.py tests/unit/test_nn_parity.py`); otherwise `test_fx.py` / `test_patch_testing.py` skip cleanly under `SKIPPED_ENV` rules.
4. **Cross-target & Miri checks on WSL2 / Termux**:
   - Gate 3 automatically detects installed `rustup` targets (`wasm32-unknown-unknown`, `wasm32-wasip2`, `x86_64-unknown-linux-gnu`) and nightly `miri`, warning if a cross-target is not installed locally while enforcing full coverage in CI.
   - Never commit `.astra/receipt.json` or local machine benchmark JSON artifacts; keep them in temporary directories or 30-day CI artifacts.
