# XLAxiom v3.4.0 Release Notes

**Release date:** 2026-12-24
**Repository:** [Hardonian/XLAxiom](https://github.com/Hardonian/XLAxiom)

XLAxiom `v3.4.0` completes the Phases 7–9 Rust/Python compiler, native ABI, sound FP8 abstract interpretation, cryptographic artifact-binding CLI, and consolidated release-pipeline milestones on top of the `v3.3.0` foundation.

---

## Highlights & New Capabilities

### 1. Deterministic E-Graph Equality Saturation & Shardy ICI Minimizer (Phase 7)
- Added `crates/xlaxiom-ir/src/egraph.rs` (`#![forbid(unsafe_code)]`, zero third-party dependencies, deterministic `BTreeMap`/`BTreeSet` congruence closure and lowest-ID union-find).
- Implements IEEE-754-sound algebraic identities (`x + -0.0 == x`, `x - +0.0 == x`, `x * 1.0 == x`, `x / 1.0 == x`, `-(-x) == x`, `abs(abs(x)) == abs(x)`, `abs(-x) == abs(x)`, commutativity, and identity data-movement folding) while explicitly refusing unsound fast-math rewrites (`x + +0.0 -> x`, `x * 0.0 -> 0.0`, `x - x -> 0.0`, `x / x -> 1.0`).
- Implements OpenXLA Shardy `sdy.reshard` multi-hop coalescing, identity reshard elimination, layout-preserving `Transpose`/elementwise commutation, and binary reshard factoring via cost-guided extraction (`EGraphOptimizerPass`, enabled by default in `xlaxiom-compile` with `--egraph` / `--no-egraph`).

### 2. In-Process `cdylib` C-ABI & Zero-Copy Python `ctypes` Bridge (Phase 8)
- Added `crates/xlaxiom-capi` (`crate-type = ["cdylib", "rlib"]`, `#![deny(unsafe_op_in_unsafe_fn)]`, full `// SAFETY:` proofs) exporting panic-firewalled `xlaxiom_capi_version`, `xlaxiom_capi_get_pjrt_api`, `xlaxiom_capi_max_ulp_f32`, `xlaxiom_capi_compile_mlir`, and `xlaxiom_capi_sram_execute_unary_f32`.
- Added `src/xlaxiom/pjrt_bridge.py` with process-scoped temporary-copy DLL loading on Windows (preventing native artifact file locks) and automatic pure-NumPy/subprocess fallback, wired into `src/xlaxiom/interop.py` (`prefer_in_process`, `fast_max_ulp_f32`, `fast_sram_unary_f32`).

### 3. Sound FP8 (`E4M3`/`E5M2`) & Subnormal Abstract Interpreter (Phase 9)
- Added `crates/xlaxiom-ir/src/abstract_interp.rs` (`#![forbid(unsafe_code)]`) and `src/xlaxiom/precision_abstract.py` computing outward-rounded scalar intervals (`min`, `max`, `may_be_nan`, `may_be_inf`, `may_flush_subnormal`) across StableHLO/Shardy and declarative `Workload` DAGs.
- Reports typed overflow, subnormal latency-trap flush, NaN propagation, and division-by-zero hazards for FP8 E4M3 (`max = 448.0`, `min_normal = 2^-6`), FP8 E5M2 (`max = 57344.0`, `min_normal = 2^-14`), and FP16 (`max = 65504.0`, `min_normal = 2^-14`).
- Exposed `precision_hazards` in `xlaxiom-compile` JSON output and added the `xlaxiom precision-audit` CLI command.

### 4. Cryptographic Artifact-to-Receipt Binding & Release Consolidation
- Exposed `xlaxiom receipt bind` and `xlaxiom receipt verify-binding` CLI commands over `xlaxiom.artifact-binding.v1` (`ArtifactBindingManifest`) with canonical JSON, artifact SHA-256, `rustc`/toolchain version, git commit SHA, canonicalized parameters, HMAC-SHA256, and optional OpenSSL Ed25519 signing/verification.
- Added JSON Schema [`docs/schemas/artifact-binding-v1.schema.json`](docs/schemas/artifact-binding-v1.schema.json).
- Extended `scripts/verify_falsifiers.sh` Gate 3 to run Miri UB checks across `xlaxiom-core`, `xlaxiom-receipt`, `xlaxiom-pjrt-abi`, and `xlaxiom-capi`, plus the `-C panic=abort` zero-panic-branch assembly audit on `xlaxiom-receipt::merkle_verify`.
- Consolidated `.github/workflows/release.yml` and `.github/workflows/publish.yml` so `v*` tags trigger a single deterministic release workflow (no duplicate PyPI uploads) attaching reproducible wheels/sdists, release native binaries, `xlaxiom.artifact-binding.v1` manifests, Sigstore `actions/attest` provenance, and TPU evidence manifests.

---

## Verified Invariants

- **0-ULP Semantic Equivalence & Shardy ICI Reduction**: 12,000/12,000 iterations of `xlaxiom-diff-fuzz --iterations 12000` (with `EGraphOptimizerPass` active in the 5-pass pipeline), 1,200 seeded E-Graph DAGs, and exhaustive 65,536-pattern `f16`/`bf16` rewrite proofs pass with exact `-0.0`/`NaN`/subnormal preservation.
- **Memory & FFI Soundness**: Nightly Miri UB checks pass cleanly across `xlaxiom-core`, `xlaxiom-receipt`, `xlaxiom-pjrt-abi`, and `xlaxiom-capi`; `-C panic=abort` assembly audit confirms zero panic/unwind/trap symbols in `#![no_std]` `xlaxiom-receipt::merkle_verify`.
- **Bit-Exact ULP Parity**: Exhaustive 19×19 IEEE-754 edge-case grid (`+/-0.0`, subnormals, normals, `+/-MAX`, `+/-Inf`, quiet/signaling `NaN`s) confirms bit-exact parity between in-process Rust `xlaxiom_capi_max_ulp_f32` and Python `xlaxiom.ulp.max_ulp_error`.
- **0 False Negatives in Abstract Interpretation**: 1,200 randomized concrete-vs-abstract evaluations in Rust and 1,200 in Python confirm 0 concrete escapes from abstract intervals.
- **Fail-Closed Distribution & Secret Hygiene**: All 8 gates of `./scripts/verify_falsifiers.sh`, `cargo test --doc --workspace --all-features --locked`, `uv build`, `twine check`, and `scripts/verify_distribution.py --tag v3.4.0` pass.

---

## Explicit `SKIPPED_ENV` & Hardware Boundaries

No hardware results, cryptographic publisher signatures, or formal-prover runs were fabricated during local release qualification:
- **Physical accelerators (`CUDA`, `ROCm`, `MPS`, `Cloud TPU`)**: Not attached in the local Windows CPU qualification host; hardware execution paths remain fail-closed (`SKIPPED_ENV` / `Unavailable`). Previously retained physical TPU v5e and GPU evidence under `evidence/` and `docs/experiments/` is unchanged.
- **Optional external formal/SMT toolchains (`cargo-kani`, `z3`/`bitwuzla`/`cvc5`, `aeneas`/`kraken`)**: Not installed in the local qualification environment; Rust `#![no_std]` + `-C panic=abort` + Miri + 12,000-iteration differential fuzzing + exhaustive 16-bit proofs were executed directly.
- **Optional Python extras (`torch`)**: Covered by dedicated CI job `test-torch` when installed; base CPU + JAX dev environment was verified locally.
- **Maintainer PyPI & Sigstore signing**: Executed by `.github/workflows/release.yml` via OIDC Trusted Publishing and `actions/attest` upon pushing an annotated `v3.4.0` tag.
