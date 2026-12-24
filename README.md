# XLAxiom — Bit-Exact Numerical Verification, Proof-Carrying Compilers & Zero-Code Pytest Forensics

[![PyPI version](https://img.shields.io/pypi/v/xlaxiom.svg?color=blue)](https://pypi.org/project/xlaxiom/)
[![PyPI Downloads](https://img.shields.io/pypi/dm/xlaxiom.svg?color=brightgreen)](https://pypi.org/project/xlaxiom/)
[![Python 3.11–3.13](https://img.shields.io/pypi/pyversions/xlaxiom.svg)](https://pypi.org/project/xlaxiom/)
[![Rust 1.80+ Zero-Dep Workspace](https://img.shields.io/badge/Rust-6--crate%20zero--dep%20workspace-orange?logo=rust)](crates/)
[![Pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![CI](https://github.com/Hardonian/XLAxiom/actions/workflows/ci.yml/badge.svg)](https://github.com/Hardonian/XLAxiom/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Stop staring at `Mismatched elements: 3 / 4096`. Upgrade every `np.testing.assert_allclose` and `torch.testing.assert_close` in your repo with one flag — backed by a zero-dependency Rust verification core, an IEEE-754-sound E-Graph optimizer, an FP8/subnormal abstract interpreter, and cryptographic compilation receipts.**

```bash
pip install xlaxiom
pytest --xlaxiom-rich-asserts
```

When a numerical test fails, XLAxiom intercepts it with **zero code changes** and tells you *exactly why*: Signal-to-Noise Ratio (dB), cosine similarity, bit-exact ULP distance, error percentiles (`p50`/`p90`/`p99`), root-cause classification (NaN/Inf divergence, `-0.0` sign flips, subnormal latency traps, catastrophic cancellation, quantization drift), a minimal repro snippet, and — with `--xlaxiom-save-html` — a single-file offline interactive HTML report. The Python core depends only on `numpy>=1.24`.

![XLAxiom pipeline: assert_close fails, XLAxiom intercepts, diagnoses, emits evidence](docs/assets/hero-flow.svg)

![Animated terminal demo of pytest --xlaxiom-rich-asserts](docs/assets/terminal-demo.svg)

XLAxiom is independently developed and is not affiliated with, sponsored by, or endorsed by Google.

**Explore:** [landing page](docs/site/index.html) · [architecture overview](docs/architecture/overview.md) · [CLI reference](docs/cli.md) · [sample checkpoint diff report](docs/assets/report-sample-checkpoint.html) · [v3.4.0 release notes](RELEASE_NOTES_v3.4.0.md) · [docs index](docs/index.md)

---

## What's New in v3.4.0

XLAxiom v3.4.0 pairs everyday Python numerical forensics with a **6-crate, zero-third-party-dependency Rust verification & compiler workspace (`crates/`)**:

- **Deterministic E-Graph & Shardy ICI Minimizer (`xlaxiom-ir::egraph`)**: `#![forbid(unsafe_code)]`, `BTreeMap`/`BTreeSet`-backed equality saturation proving **0-ULP equivalence** (exact `-0.0`, `NaN`, and subnormal bit preservation) while coalescing multi-hop OpenXLA Shardy `sdy.reshard` chains and minimizing inter-chip interconnect (ICI) bytes. Verified across **12,000 differential fuzz iterations**.
- **Zero-Copy In-Process `cdylib` C-ABI & Python Bridge (`xlaxiom-capi` + `xlaxiom.pjrt_bridge`)**: Panic-firewalled `extern "C"` shared library (`#![deny(unsafe_op_in_unsafe_fn)]`, full `// SAFETY:` proofs, **Miri UB-clean** across `xlaxiom-core`, `xlaxiom-receipt`, `xlaxiom-pjrt-abi`, and `xlaxiom-capi`) with process-scoped temp-copy DLL loading on Windows and automatic pure-NumPy/subprocess fallback.
- **Sound FP8 (`E4M3`/`E5M2`) & Subnormal Abstract Interpreter (`xlaxiom-ir::abstract_interp` + `xlaxiom precision-audit`)**: Outward-rounded scalar interval analysis catching FP8 E4M3 (`max = 448.0`, `min_normal = 2^-6`), FP8 E5M2 (`max = 57344.0`, `min_normal = 2^-14`), and FP16 overflow, subnormal latency traps, NaN propagation, and division-by-zero with **0 false negatives** across 1,200+ randomized evaluations.
- **Cryptographic Artifact-to-Receipt Binding (`xlaxiom receipt bind` / `verify-binding`)**: Deterministic `xlaxiom.artifact-binding.v1` manifests ([JSON Schema](docs/schemas/artifact-binding-v1.schema.json)) linking built artifact SHA-256 digests to RFC 6962 Merkle-backed `CompilationReceipt`s, `rustc` toolchain versions, git commits, canonical parameters, HMAC-SHA256, and optional detached OpenSSL Ed25519 signatures.

---

## Who it's for / not for

**For:** ML, kernel, quantization, and compiler engineers who already have numerical tests (NumPy, PyTorch, JAX, StableHLO/Shardy) and want instant root-cause diagnostics, sound FP8/subnormal risk audits, checkpoint parity gates, and tamper-evident compilation receipts.

**Not for:** a general correctness oracle, a performance benchmark suite, or a replacement for your reference implementation. Hardware claims are strictly fail-closed: CPU runs never substitute for physical GPU/TPU evidence.

## Install

```bash
pip install xlaxiom                 # NumPy-only core (<5 MB)
pip install "xlaxiom[torch]"        # + torch.testing interception & FX graph parity
pip install "xlaxiom[hf]"           # + Safetensors checkpoint tools
pip install "xlaxiom[all]"          # jax + torch + safetensors
```

## Five jobs, one command each

| Job | Command |
| :--- | :--- |
| **1. Upgrade failing numerical tests** | `pytest --xlaxiom-rich-asserts --xlaxiom-save-html` |
| **2. Diff two checkpoints layer by layer** | `xlaxiom diff model_v1.safetensors model_v2.safetensors --top-k 10 --html diff.html` |
| **3. Lint weights & audit FP8/INT4 risk** | `xlaxiom lint-checkpoint model.safetensors --fail-on-warning` and `xlaxiom quant-audit model.safetensors --dtype fp8_e4m3` |
| **4. Sound FP8/subnormal interval audit** | `xlaxiom precision-audit --case workload.json --input-min -4 --input-max 4 --fail-on-critical` |
| **5. Compile & cryptographically bind artifacts** | `xlaxiom compile --case workload.json --output report.json` and `xlaxiom receipt bind --artifact build.bin --receipt report.json --output build.binding.json` |

Prefer enabling pytest interception in code? Add two lines to your root `conftest.py`:

```python
import xlaxiom as xl

xl.enable_rich_asserts(save_html=True)  # offline HTML reports land in .xlaxiom-reports/
```

See a [sample checkpoint diff report](docs/assets/report-sample-checkpoint.html) and the [CLI reference](docs/cli.md) for every command and flag.

## Why not just `assert_allclose`?

| Capability | `np.testing` / `torch.testing` | **XLAxiom v3.4.0** |
| :--- | :---: | :---: |
| SNR (dB), cosine similarity, p50/p90/p99 error | ❌ | ✅ |
| Root-cause diagnosis (NaN/Inf, `-0.0`, subnormals, cancellation) | ❌ | ✅ |
| Bit-exact ULP assertions (f16, bf16, f32, f64) + Rust C-ABI fast path | ❌ | ✅ `xl.assert_ulp_close` / `xl.max_ulp_f32` |
| Minimal repro snippet + offline interactive HTML dashboard | ❌ | ✅ |
| Zero-code pytest interception | — | ✅ `--xlaxiom-rich-asserts` |
| Checkpoint diff, health lint, FP8/INT4 quant & interval hazard audits | ❌ | ✅ `diff`, `lint-checkpoint`, `quant-audit`, `precision-audit` |
| Sound StableHLO/Shardy E-Graph optimizer & RFC 6962 receipts | ❌ | ✅ `compile`, `receipt verify`, `receipt bind` |
| Pre-commit hooks, GitHub Action & Sigstore provenance | ❌ | ✅ |

## Everyday Python API

```python
import xlaxiom as xl

# Drop-in rich numerical assertions & bit-exact ULP checks
xl.assert_close(actual, reference, rtol=1e-4, atol=1e-5)
xl.assert_ulp_close(actual, reference, max_ulp=2.0)
xl.check_golden("model_golden.npz", output, max_ulp=4.0)  # record once, verify forever

# In-process Rust C-ABI fast path (automatic NumPy fallback when DLL/SO is absent)
worst_ulp = xl.max_ulp_f32(actual_f32, reference_f32)

# Checkpoint parity, weight health linting & FP8/FP4 quantization risk
print(xl.audit_checkpoint_parity("base.safetensors", "quantized.safetensors").format_summary())
print(xl.lint_checkpoint("model.safetensors").format_summary())
print(
    xl.audit_checkpoint_quantization("model.safetensors", target_dtype="fp8_e4m3").format_summary()
)

# Sound FP8/FP16/subnormal interval abstract interpretation (0 false negatives)
audit = xl.audit_workload_precision(workload, default_bounds=(-2.0, 2.0))
print(f"Critical precision hazards: {audit.critical_hazards}")

# Kernel fuzzing, layer-by-layer parity & CI regression gating
res = xl.fuzz_kernel(
    my_kernel, reference_fn, shape_spec=((1, 8), (16, 128), [32, 64]), dtypes=["float32"]
)
print(xl.audit_layer_parity(model_eager, model_compiled, sample_input).format_table())
gate = xl.evaluate_ci_gate([("model_output", xl.diff(candidate, baseline))], min_snr_db=30.0)
print(gate.summary_markdown)
```

## CI integration

Pre-commit (`.pre-commit-config.yaml`):

```yaml
repos:
  - repo: https://github.com/Hardonian/XLAxiom
    rev: v3.4.0
    hooks:
      - id: xlaxiom-lint-checkpoint
      - id: xlaxiom-snapshot-check
```

GitHub Actions:

```yaml
- name: Verify Numerical Parity Gate
  uses: Hardonian/XLAxiom@v3
  with:
    actual: "candidate_weights.safetensors"
    desired: "reference_weights.safetensors"
    rtol: "1e-4"
    atol: "1e-5"
    min-snr: "25.0"
    comment-on-pr: "true"
```

## Beyond tests: proof-carrying compilation & JAX/XLA evidence bundles

XLAxiom turns suspicious numerical behavior into portable, checksummed, tamper-evident evidence:

```text
observe → classify → minimize → reproduce in a fresh process
        → compile with E-Graph + RFC 6962 receipt → bind artifact manifest → bundle evidence
```

```console
uv sync --extra dev --frozen
uv run xlaxiom doctor
uv run xlaxiom generate --synthetic --seed 7 --output results/original.json
uv run xlaxiom minimize --case results/original.json --output results/reduced.json
uv run xlaxiom reproduce --case results/reduced.json
uv run xlaxiom report --case results/reduced.json --output results/report
uv run xlaxiom compile --case results/reduced.json --output results/compile.json
uv run xlaxiom precision-audit --case results/reduced.json --output results/precision.json
uv run xlaxiom receipt bind --artifact results/reduced.json --receipt results/compile.json --output results/binding.json
uv run xlaxiom receipt verify-binding --binding results/binding.json --artifact results/reduced.json --receipt results/compile.json
```

`--synthetic` injects a clearly labelled offset after JAX execution: it proves the workflow, never a JAX, XLA, hardware, or model defect. See the [artifact guide](docs/artifacts.md), [support matrix](docs/support.md), and [experiment records](docs/experiments/) for what is verified on physical hardware versus software-implemented.

| Goal | Primary commands |
| --- | --- |
| Inspect an environment | `doctor`, `environment capture`, `runtime compare` |
| Investigate one case | `trace`, `generate`, `run`, `compare`, `minimize`, `reproduce` |
| Pinpoint compiler regression | `bisect` |
| Hand off upstream | `triage`, `report`, `bundle create`, `bundle validate`, `readiness` |
| Test known relations | `property list`, `property run`, `property campaign`, `relation` |
| Accelerators & Cloud TPU | `gpu doctor`, `gpu validate`, `cloud tpu-run`, `cloud tpu-status` |
| Parity, lint & precision audits | `diff`, `lint-checkpoint`, `quant-audit`, `precision-audit` |
| Compiler, receipts & bindings | `compile`, `receipt verify`, `receipt bind`, `receipt verify-binding` |

## Safety and interpretation

Workloads are deterministic JSON data selected from a closed operation registry; XLAxiom never loads pickle files or executes workload-supplied code. The Rust verification workspace enforces zero third-party Cargo dependencies, `#![forbid(unsafe_code)]` across `xlaxiom-core`/`xlaxiom-ir`/`xlaxiom-receipt`, `#![deny(unsafe_op_in_unsafe_fn)]` + Miri UB verification across `xlaxiom-pjrt-abi`/`xlaxiom-capi`, and `-C panic=abort` zero-panic-branch verification on `xlaxiom-receipt::merkle_verify`. Read [SECURITY.md](SECURITY.md) before sharing artifacts or reporting a vulnerability.

## Development and release qualification

```console
uv sync --extra dev --frozen
./scripts/verify_falsifiers.sh
cargo test --doc --workspace --all-features --locked
cargo run --release --locked --bin xlaxiom-diff-fuzz -- --iterations 12000
uv build --out-dir .release-dist
uv run twine check .release-dist/*
uv run python scripts/verify_distribution.py --dist-dir .release-dist --tag v3.4.0
```

The [release policy](docs/release.md) defines quality gates, consolidated release automation (`.github/workflows/release.yml`), and the OIDC Trusted Publishing boundary. The [roadmap](docs/roadmap.md) tracks every implemented and hardware-verified capability.
