# XLAxiom Next-Horizon Roadmap (`v3.4.0`: Phases 7–9)

This roadmap defines the next three highest-leverage compiler, native ABI, and floating-point soundness milestones planned for `XLAxiom v3.4.0` from the `v3.3.0` baseline.

---

## Milestone 1 (Phase 7) — Deterministic E-Graph Equality Saturation & Shardy Reshard ICI Cost Minimizer

- **Scope:**
  - Implement `crates/xlaxiom-ir/src/egraph.rs` (`#![forbid(unsafe_code)]`) using deterministic `BTreeMap` / `BTreeSet` / `Vec` structures for congruence closure, union-find with canonical representative selection, sound IEEE-754 algebraic identities (`x + -0.0 == x`, `x - +0.0 == x`, `-(-x) == x`, `abs(abs(x)) == abs(x)`), and Shardy `sdy.reshard` coalescing / layout-preserving transpose-elementwise commutation rules.
  - Add cost-guided extraction weighing FLOPs + Shardy ICI communication bytes (`EGraphOptimizerPass`), and wire `--egraph` (enabled by default in `xlaxiom-compile`).
- **Invariants Proven:**
  - `0 ULP` semantic equivalence and exact `-0.0`/`NaN`/subnormal bit preservation across 1,000+ seeded expression DAGs.
  - Strict reduction in `collective_ici_bytes` and `reshard_count` on multi-hop Shardy reshard chains.
- **Exact Falsifier Command:**
  ```bash
  cargo test --locked -p xlaxiom-ir egraph --all-features && cargo run --release --locked --bin xlaxiom-diff-fuzz -- --iterations 12000 && ./scripts/verify_falsifiers.sh
  ```

---

## Milestone 2 (Phase 8) — In-Process Native Shared-Library (`cdylib`) C-ABI & Zero-Copy Python `ctypes` Bridge

- **Scope:**
  - Add `crates/xlaxiom-capi` (`crate-type = ["cdylib", "rlib"]`, `#![deny(unsafe_op_in_unsafe_fn)]`, complete `// SAFETY:` proofs) exporting `xlaxiom_capi_version`, `xlaxiom_capi_get_pjrt_api`, `xlaxiom_capi_max_ulp_f32`, `xlaxiom_capi_compile_mlir`, and `xlaxiom_capi_sram_execute_unary_f32` with caller-buffer lengths and zero panics across FFI.
  - Add `src/xlaxiom/pjrt_bridge.py` using process-scoped temp-copy DLL loading on Windows (avoiding native artifact file locks) with automatic pure-NumPy/subprocess fallback, and wire in-process fast paths into `src/xlaxiom/interop.py`.
- **Invariants Proven:**
  - Miri UB cleanliness over all `xlaxiom-capi` FFI validation/execution tests (`+nightly miri test -p xlaxiom-capi`).
  - Bit-exact ULP parity between in-process Rust C-ABI computation and Python `xlaxiom.ulp` across `+/-0.0`, subnormals, `+/-inf`, and quiet/signaling `NaN` bit patterns.
- **Exact Falsifier Command:**
  ```bash
  cargo +nightly-x86_64-pc-windows-msvc miri test --locked -p xlaxiom-pjrt-abi -p xlaxiom-capi && cargo build --release --locked -p xlaxiom-capi && uv run pytest tests/unit/test_pjrt_bridge.py tests/unit/test_interop.py -q && ./scripts/verify_falsifiers.sh
  ```

---

## Milestone 3 (Phase 9) — Sound FP8 (`E4M3`/`E5M2`) & Subnormal Latency-Trap Symbolic Abstract Interpreter

- **Scope:**
  - Implement `crates/xlaxiom-ir/src/abstract_interp.rs` (`#![forbid(unsafe_code)]`) computing sound scalar intervals (`min`, `max`, `may_be_nan`, `may_be_inf`, `may_flush_subnormal`) across StableHLO DAGs and reporting typed FP8 (`E4M3` max `448.0`, min normal `2^-6`; `E5M2` max `57344.0`, min normal `2^-14`) and FP16 overflow/subnormal/NaN/div-by-zero hazards.
  - Expose `precision_hazards` in `xlaxiom-compile` JSON output and add `src/xlaxiom/precision_abstract.py` + `xlaxiom precision-audit` CLI command.
- **Invariants Proven:**
  - Sound over-approximation (`0` false negatives across 1,000+ randomized concrete interval evaluations vs abstract bounds) and reproducible hazard audits in `xlaxiom precision-audit`.
- **Exact Falsifier Command:**
  ```bash
  cargo test --locked -p xlaxiom-ir abstract_interp --all-features && uv run pytest tests/unit/test_precision_abstract.py -q && ./scripts/verify_falsifiers.sh
  ```
