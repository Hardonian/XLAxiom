# XLAxiom Architecture

XLAxiom is built around a **zero-dependency pure-NumPy core** (`numpy>=1.24`) that separates numerical observation from framework adapters, evidence persistence, and user-facing surfaces.

## System Overview

```mermaid
flowchart LR
  subgraph Surfaces["User & CI Surfaces"]
    CLI["CLI (cli.py + commands/{core,advanced,cloud})"]
    Pytest["pytest plugin & patch_testing"]
    UI["Offline HTML Dashboards (ui.py)"]
    Action["GitHub Action & Pre-commit Hooks"]
  end

  subgraph Core["Pure-NumPy Core (numpy>=1.24)"]
    Assert["assertions & ulp"]
    Comp["comparison & drift"]
    Model["model, operations & generation"]
    Meta["metamorphic, fuzzing, bisect & minimization"]
    Lint["lint & quantization"]
  end

  subgraph Adapters["Optional Framework & Hardware Adapters"]
    JAX["execution (NumPy / JAX) & flax"]
    Torch["fx & nn_parity"]
    HF["hf & safetensors_io"]
    HLO["stablehlo, stablehlo_interpreter & xla_passes"]
    Rust["interop & receipts (crates/xlaxiom-*)"]
    Cloud["cuda, hardware & cloud/{tpu,vertex,xpk,storage}"]
  end

  subgraph Evidence["Evidence, Attestation & Telemetry"]
    Store["storage (SHA-256 canonical JSON) & bundle"]
    Attest["attestation, kms & ledger"]
    Rep["reporting, bigquery & telemetry"]
  end

  Surfaces --> Core
  Surfaces --> Adapters
  Adapters --> Core
  Core --> Evidence
  Evidence --> UI
```

## Zero-Code Pytest Interception Flow

When `pytest --xlaxiom-rich-asserts` (or `xlaxiom.enable_rich_asserts()`) is active, XLAxiom wraps `numpy.testing.assert_allclose` and `torch.testing.assert_close` without modifying test code:

```mermaid
sequenceDiagram
  participant Test as "Test Suite"
  participant Patch as "patch_testing / pytest_plugin"
  participant Orig as "np.testing / torch.testing"
  participant Core as "assertions.compute_numerical_diff"
  participant UI as "ui.generate_visualizer_html"

  Test->>Patch: assert_allclose(actual, desired, rtol, atol)
  Patch->>Orig: run original assertion
  alt Passes
    Orig-->>Test: None (zero overhead on success)
  else Fails (AssertionError)
    Orig-->>Patch: AssertionError
    Patch->>Core: compute SNR (dB), cosine, ULP, percentiles, diagnosis
    opt --xlaxiom-save-html
      Patch->>UI: render single-file offline HTML report
      UI-->>Patch: .xlaxiom-reports/<test>.html
    end
    Patch-->>Test: AssertionError enriched with diagnostics + report path
  end
```

## Evidence & Reproducibility Lifecycle

```mermaid
flowchart TD
  Obs["Execution Observation (model + execution)"] --> Diff["Numerical Classification (comparison / assertions)"]
  Diff --> Min["Delta Minimization (minimization)"]
  Min --> Canon["Canonical JSON + SHA-256 (storage)"]
  Canon --> Bundle["Portable Evidence Bundle (bundle)"]
  Bundle --> Sign["Optional KMS Signing & Ledger (attestation / kms / ledger)"]
  Bundle --> Report["Human & Machine Reports (reporting / ui / bigquery)"]
```

## Design Principles

- **Observation vs. root cause**: The abstraction intentionally distinguishes an execution observation from a compiler root-cause assertion. Synthetic controls are carried in `fault` and `provenance`, preserving that distinction in the case and report.
- **Fail-closed backend boundary**: CPU, CUDA, and TPU requests must verify a genuine initialized device and real numerical operation before returning support; they otherwise return an unsupported-backend result without silent CPU fallback. Physical TPU execution remains unverified even though the fail-closed backend path is implemented.
- **Closed, audited registries**: `model` validates graph references and shapes against a closed operation registry (`operations`), and `metamorphic` executes only checked-in, audited relation builders—never arbitrary code from manifests.
- **Array API extensibility**: For integrations exposing a NumPy-compatible namespace, `execute_array_api` binds the same validated execution plan without adding a framework dependency to XLAxiom:

```python
from xlaxiom import execute_array_api

result = execute_array_api(workload, compatible_namespace, backend="my-array-backend")
```

## Module Map

| Layer | Key Modules | Responsibility |
| :--- | :--- | :--- |
| **Core** | `assertions.py`, `ulp.py`, `comparison.py`, `drift.py`, `lint.py`, `quantization.py` | Bit-exact ULP distance, SNR/cosine metrics, checkpoint sanity linting, FP8/INT4 risk profiling |
| **Differential & Metamorphic** | `model.py`, `operations.py`, `generation.py`, `metamorphic.py`, `fuzzing.py`, `minimization.py`, `bisect.py` | Deterministic graph workloads, curated metamorphic corpus, delta minimization, pass/commit bisection |
| **Adapters** | `execution.py`, `hf.py`, `safetensors_io.py`, `flax.py`, `fx.py`, `stablehlo.py`, `xla_passes.py`, `interop.py`, `cloud/` | NumPy/JAX/PyTorch/HuggingFace/StableHLO/Rust-compiler/GCP execution and checkpoint I/O |
| **Evidence** | `storage.py`, `bundle.py`, `receipts.py`, `attestation.py`, `kms.py`, `ledger.py`, `reporting.py`, `bigquery.py` | Canonical SHA-256 artifacts, proof-carrying receipts, portable handoff bundles, optional cryptographic signing |
| **Surfaces** | `cli.py`, `commands/{core,advanced,cloud}.py`, `pytest_plugin.py`, `patch_testing.py`, `ui.py` | Tiered CLI, zero-code pytest interception, standalone offline HTML dashboards |

## Hybrid Rust Compiler & Verification Architecture (v3.3.0+)

- **`crates/xlaxiom-core`**: Zero-dependency `#![no_std]`, `#![forbid(unsafe_code)]` SHA-256, ULP distance, `DType`, and checked `Shape`.
- **`crates/xlaxiom-ir`**: Typed StableHLO + OpenXLA Shardy IR parser/emitter, IEEE-754 safe simplification, SPMD collective propagation, static FLOP/memory/ICI cost estimation, and `xlaxiom-diff-fuzz`.
- **`crates/xlaxiom-receipt`**: Canonical `xlaxiom.receipt.v1` proof-carrying receipts, RFC 6962 Merkle proofs, and tamper verification (`xlaxiom-receipt-verify`).
- **`crates/xlaxiom-pjrt-abi`**: Fail-closed `#![no_std]` PJRT C-ABI plugin, zero-heap `SramArena`, and `xlaxiom-compile`.
- **`crates/xlaxiom-bench`**: Deterministic latency and SRAM high-water-mark benchmark regression suite (`benchmarks/baseline.json`).
- **`xlaxiom.interop` & `xlaxiom.receipts`**: Python bridges (`xlaxiom compile`, `xlaxiom receipt verify`, `IncrementalReceiptCache`).
