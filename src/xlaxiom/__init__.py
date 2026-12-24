# SPDX-License-Identifier: Apache-2.0
"""XLAxiom: evidence-first differential testing, kernel fuzzing, and numerical verification."""

from ._version import __version__
from .assertions import (
    NumericalAssertionError,
    NumericalDiff,
    ParityResult,
    assert_close,
    check_parity,
    diff,
)
from .bisect import bisect_versions
from .calibration import CalibratedTolerances, calibrate_tolerances
from .ci import CIRegressionGateResult, evaluate_ci_gate, generate_pr_comment
from .drift import HardwareDriftReport, audit_hardware_drift
from .execution import execute_array_api, execute_torch
from .fuzzing import KernelFuzzResult, fuzz_kernel
from .golden import UPDATE_ENV_VAR, check_golden, load_golden, save_golden
from .hardware import discover_apple_silicon, discover_rocm_devices
from .hf import (
    CheckpointParityReport,
    ServingParityReport,
    audit_checkpoint_parity,
    audit_serving_parity,
)
from .interop import (
    COMPILE_SCHEMA_VERSION,
    CompiledWorkloadArtifact,
    IncrementalReceiptCache,
    ModuleCostReport,
    compile_workload_with_receipt,
)
from .lint import (
    CheckpointHealthReport,
    TensorHealthRecord,
    lint_checkpoint,
    lint_tensor,
)
from .metamorphic_decorator import metamorphic, test_invariants
from .model import SCHEMA_VERSION, Workload
from .nn_parity import LayerMetric, LayerParityReport, audit_layer_parity
from .patch_testing import (
    disable as disable_rich_asserts,
)
from .patch_testing import (
    enable as enable_rich_asserts,
)
from .patch_testing import (
    patch as patch_testing,
)
from .pjrt_bridge import (
    CapiVersion,
    PjrtCapiBridge,
    load_capi_bridge,
    max_ulp_f32,
    sram_execute_unary_f32,
)
from .precision_abstract import (
    PRECISION_AUDIT_SCHEMA_VERSION,
    PrecisionAuditReport,
    PrecisionHazard,
    ScalarInterval,
    audit_workload_precision,
)
from .quantization import (
    CheckpointQuantAuditReport,
    QuantizationAuditReport,
    audit_checkpoint_quantization,
    audit_quantization_risk,
)
from .receipts import (
    ARTIFACT_BINDING_SCHEMA_VERSION,
    RECEIPT_SCHEMA_VERSION,
    ArtifactBindingManifest,
    CompilationReceipt,
    MerkleInclusionProof,
    PassRecord,
    PassWitness,
    PrecisionContract,
    ReceiptVerificationError,
    verify_artifact_binding_json,
    verify_receipt_json,
)
from .safetensors_io import (
    INDEX_FILENAME,
    read_checkpoint,
    read_safetensors,
    write_safetensors,
)
from .serving import (
    TopKParityReport,
    audit_topk_parity,
    huggingface_topk,
    openai_compatible_topk,
    topk_from_logits,
)
from .tracing import capture, extract_subgraph, trace_jax
from .triage import format_triage_issue
from .ui import generate_checkpoint_html, generate_visualizer_html
from .ulp import UlpStats, assert_ulp_close, max_ulp_error, ulp_distance, ulp_stats

__all__ = [
    "__version__",
    "ARTIFACT_BINDING_SCHEMA_VERSION",
    "ArtifactBindingManifest",
    "assert_close",
    "assert_ulp_close",
    "audit_checkpoint_parity",
    "audit_checkpoint_quantization",
    "audit_hardware_drift",
    "audit_layer_parity",
    "audit_quantization_risk",
    "audit_serving_parity",
    "audit_topk_parity",
    "audit_workload_precision",
    "bisect_versions",
    "calibrate_tolerances",
    "CalibratedTolerances",
    "CapiVersion",
    "capture",
    "check_golden",
    "check_parity",
    "CheckpointHealthReport",
    "CheckpointParityReport",
    "CheckpointQuantAuditReport",
    "CIRegressionGateResult",
    "COMPILE_SCHEMA_VERSION",
    "CompilationReceipt",
    "CompiledWorkloadArtifact",
    "compile_workload_with_receipt",
    "diff",
    "disable_rich_asserts",
    "discover_apple_silicon",
    "discover_rocm_devices",
    "enable_rich_asserts",
    "evaluate_ci_gate",
    "execute_array_api",
    "execute_torch",
    "extract_subgraph",
    "format_triage_issue",
    "fuzz_kernel",
    "generate_checkpoint_html",
    "generate_pr_comment",
    "generate_visualizer_html",
    "HardwareDriftReport",
    "huggingface_topk",
    "IncrementalReceiptCache",
    "INDEX_FILENAME",
    "KernelFuzzResult",
    "LayerMetric",
    "LayerParityReport",
    "lint_checkpoint",
    "lint_tensor",
    "load_capi_bridge",
    "load_golden",
    "max_ulp_error",
    "max_ulp_f32",
    "MerkleInclusionProof",
    "metamorphic",
    "ModuleCostReport",
    "NumericalAssertionError",
    "NumericalDiff",
    "openai_compatible_topk",
    "ParityResult",
    "PassRecord",
    "PassWitness",
    "patch_testing",
    "PjrtCapiBridge",
    "PRECISION_AUDIT_SCHEMA_VERSION",
    "PrecisionAuditReport",
    "PrecisionContract",
    "PrecisionHazard",
    "QuantizationAuditReport",
    "read_checkpoint",
    "read_safetensors",
    "RECEIPT_SCHEMA_VERSION",
    "ReceiptVerificationError",
    "save_golden",
    "ScalarInterval",
    "SCHEMA_VERSION",
    "ServingParityReport",
    "sram_execute_unary_f32",
    "TensorHealthRecord",
    "test_invariants",
    "topk_from_logits",
    "TopKParityReport",
    "trace_jax",
    "ulp_distance",
    "ulp_stats",
    "UlpStats",
    "UPDATE_ENV_VAR",
    "verify_artifact_binding_json",
    "verify_receipt_json",
    "Workload",
    "write_safetensors",
]
