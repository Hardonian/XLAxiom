# XLAxiom — Upgrade every numerical test with one flag

[![PyPI version](https://img.shields.io/pypi/v/xlaxiom.svg?color=blue)](https://pypi.org/project/xlaxiom/)
[![PyPI Downloads](https://img.shields.io/pypi/dm/xlaxiom.svg?color=brightgreen)](https://pypi.org/project/xlaxiom/)
[![Python 3.11–3.13](https://img.shields.io/pypi/pyversions/xlaxiom.svg)](https://pypi.org/project/xlaxiom/)
[![Pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![CI](https://github.com/Hardonian/XLAxiom/actions/workflows/ci.yml/badge.svg)](https://github.com/Hardonian/XLAxiom/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Your existing `np.testing.assert_allclose` and `torch.testing.assert_close` calls, upgraded with zero code changes:**

```bash
pip install xlaxiom
pytest --xlaxiom-rich-asserts
```

When a numerical assertion fails, XLAxiom intercepts it and tells you *why*: SNR in dB, cosine similarity, error percentiles (p50/p90/p99), a root-cause diagnosis (NaN/Inf divergence, signed zeros, subnormal underflow, catastrophic cancellation, drift), a minimal repro snippet and, with `--xlaxiom-save-html`, an offline interactive HTML report. The core depends only on `numpy>=1.24`.

![XLAxiom pipeline: assert_close fails, XLAxiom intercepts, diagnoses, emits evidence](docs/assets/hero-flow.svg)

![Animated terminal demo of pytest --xlaxiom-rich-asserts](docs/assets/terminal-demo.svg)

XLAxiom is independently developed and is not affiliated with, sponsored by, or endorsed by Google.

**Explore:** [landing page](docs/site/index.html) · [architecture overview](docs/architecture/overview.md) · [CLI reference](docs/cli.md) · [sample checkpoint diff report](docs/assets/report-sample-checkpoint.html) · [docs index](docs/index.md)

---

## Who it's for / not for

**For:** ML, kernel, and compiler engineers who already have numerical tests (NumPy, PyTorch, JAX) and keep staring at "Mismatched elements: 3 / 4096" with no idea why; teams shipping fine-tuned or quantized checkpoints who want a pre-deploy sanity gate.

**Not for:** a general correctness oracle, a performance benchmark suite, or a replacement for your reference implementation. A mismatch directs investigation; it does not establish root cause or severity by itself.

## Install

```bash
pip install xlaxiom                 # NumPy-only core
pip install "xlaxiom[torch]"        # + torch.testing interception
pip install "xlaxiom[hf]"           # + Safetensors checkpoint tools
pip install "xlaxiom[all]"          # jax + torch + safetensors
```

## Three jobs, one command each

| Job | Command |
| :--- | :--- |
| **1. Explain failing numerical tests** | `pytest --xlaxiom-rich-asserts --xlaxiom-save-html` |
| **2. Diff two checkpoints layer by layer** | `xlaxiom diff model_v1.safetensors model_v2.safetensors --top-k 10 --html diff.html` |
| **3. Pre-deploy lint & quantization audit** | `xlaxiom lint-checkpoint model.safetensors --fail-on-warning` and `xlaxiom quant-audit model.safetensors --dtype fp8_e4m3` |

Prefer enabling interception in code? Put this in your root `conftest.py`:

```python
import xlaxiom as xl

xl.enable_rich_asserts(save_html=True)  # reports land in .xlaxiom-reports/
```

See a [sample checkpoint diff report](docs/assets/report-sample-checkpoint.html) and the [CLI reference](docs/cli.md) for every flag.

## Why not just `assert_allclose`?

| Capability | `np.testing` / `torch.testing` | **XLAxiom** |
| :--- | :---: | :---: |
| SNR (dB), cosine similarity, p50/p90/p99 error | ❌ | ✅ |
| Root-cause diagnosis (NaN/Inf, signed zero, subnormal, cancellation) | ❌ | ✅ |
| Bit-exact ULP assertions (float16, bfloat16, float32, float64) | ❌ | ✅ `xl.assert_ulp_close` |
| Minimal repro snippet + offline HTML report | ❌ | ✅ |
| Zero-code pytest interception | — | ✅ `--xlaxiom-rich-asserts` |
| Checkpoint diff, health lint, FP8/INT4 quant audit | ❌ | ✅ `diff`, `lint-checkpoint`, `quant-audit` |
| Pre-commit hooks & GitHub Action | ❌ | ✅ |

## Everyday Python API

```python
import xlaxiom as xl

xl.assert_close(actual, reference, rtol=1e-4, atol=1e-5)  # rich diagnostics on failure
xl.assert_ulp_close(actual, reference, max_ulp=2.0)  # bit-level ULP distance
xl.check_golden("model_golden.npz", output, max_ulp=4.0)  # record once, verify forever

print(xl.audit_checkpoint_parity("base.safetensors", "quantized.safetensors").format_summary())
print(xl.lint_checkpoint("model.safetensors").format_summary())
print(
    xl.audit_checkpoint_quantization("model.safetensors", target_dtype="fp8_e4m3").format_summary()
)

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
    rev: v3.2.0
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

## Beyond tests: evidence for JAX/XLA investigations

XLAxiom also turns a suspicious JAX/XLA result into a portable, checksummed evidence bundle:

```text
observe → classify → minimize → reproduce in a fresh process
        → bundle evidence → compare environments
```

```console
uv sync --extra dev --frozen
uv run xlaxiom doctor
uv run xlaxiom generate --synthetic --seed 7 --output results/original.json
uv run xlaxiom minimize --case results/original.json --output results/reduced.json
uv run xlaxiom reproduce --case results/reduced.json
uv run xlaxiom report --case results/reduced.json --output results/report
uv run xlaxiom bundle create --case results/reduced.json --output results/control.zip
uv run xlaxiom bundle validate --bundle results/control.zip
```

`--synthetic` injects a clearly labelled offset after JAX execution: it proves the workflow, but is never evidence of a JAX, XLA, hardware, or model defect. For real observations start with the [artifact guide](docs/artifacts.md); accelerator requests must prove actual placement, and unavailable GPU/TPU hardware is never reported as a CPU success. See the [support and verification matrix](docs/support.md) and [experiment records](docs/experiments/) for what is verified versus merely implemented.

| Goal | Primary commands |
| --- | --- |
| Inspect an environment | `doctor`, `environment capture`, `runtime compare` |
| Investigate one case | `trace`, `generate`, `run`, `compare`, `minimize`, `reproduce` |
| Pinpoint compiler regression | `bisect` |
| Hand off upstream | `triage`, `report`, `bundle create`, `bundle validate`, `readiness` |
| Test known relations | `property list`, `property run`, `property campaign`, `relation` |
| Accelerators & Cloud TPU | `gpu doctor`, `gpu validate`, `cloud tpu-run`, `cloud tpu-status` |
| Parity & quantization | `diff`, `lint-checkpoint`, `quant-audit` |
| Hybrid compiler & receipts | `compile`, `receipt verify` |

Run `xlaxiom <command> --help` or see the [CLI reference](docs/cli.md).

## Safety and interpretation

Workloads are deterministic JSON data selected from a closed operation registry; XLAxiom does not load pickle files or execute workload-supplied code. Run untrusted artifacts with suitable resource isolation, and read [SECURITY.md](SECURITY.md) before sharing artifacts or reporting a vulnerability. NumPy is not an independent oracle for every JAX semantic, dtype-promotion rule, compiler setting, or hardware implementation.

## Development and release

```console
uv sync --extra dev --frozen
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src
cargo test --workspace --all-features --locked
cargo test --doc --workspace --all-features --locked
./scripts/verify_falsifiers.sh
uv build --out-dir .release-dist
uv run twine check .release-dist/*
uv run python scripts/verify_distribution.py --dist-dir .release-dist --tag v3.3.0
```

The [release policy](docs/release.md) defines quality gates, versioning, and the Trusted Publishing boundary. The [roadmap](docs/roadmap.md) distinguishes implemented capability from physical-hardware evidence.
