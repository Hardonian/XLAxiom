# SPDX-License-Identifier: Apache-2.0
"""The stable command-line interface for the CPU-first evidence pipeline."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np

from . import __version__
from .assertions import diff
from .attestation import (
    load_attestation,
    save_attestation,
    sign_attestation,
    verify_subject_attestation,
)
from .bisect import bisect_versions
from .bundle import create_bundle, run_bundle, validate_bundle
from .campaign import CAMPAIGN_PROFILES as CAMPAIGN_PROFILES
from .campaign import configure_campaign, run_cpu_campaign
from .ci import evaluate_ci_gate
from .comparison import Classification
from .cuda import cuda_capability, driver_capability, recommended_variant
from .efficiency import profile_efficiency
from .environment import (
    capture_environment,
    compare_environments,
    load_environment,
    save_environment,
)
from .execution import benchmark_jax, doctor
from .generation import GenerationConfig, generate, synthetic_control
from .golden import check_golden, save_golden
from .gpu_campaign import (
    CampaignBudget,
    replay_jax_40634_on_gpu,
    run_gpu_campaign,
)
from .gpu_validation import JAX_GPU_PREALLOCATE, DeviceState, validate_all, variant_python
from .gradient_artifacts import (
    GradientArtifactError,
    compare_gradient_campaigns,
    load_gradient_campaign,
)
from .gradients import (
    generate_gradient_case,
    run_gradient_campaign,
    run_gradient_case,
    run_higher_order_gradient_case,
)
from .hardware import (
    enumerate_physical_gpus,
    library_path_risk,
    ordinal_ordering_risk,
    select_variant,
)
from .hf import audit_checkpoint_parity
from .interop import COMPILE_SCHEMA_VERSION, compile_workload_with_receipt
from .precision_abstract import audit_workload_precision
from .quantization import (
    audit_checkpoint_quantization,
    audit_quantization_risk,
)
from .receipts import (
    ArtifactBindingManifest,
    CompilationReceipt,
    ReceiptVerificationError,
    parse_canonical_json,
    parse_json_strict,
    to_canonical_json,
    verify_artifact_binding_json,
    verify_receipt_json,
)
from .safetensors_io import read_checkpoint
from .ui import generate_checkpoint_html, generate_visualizer_html

try:
    from xlaxiom_adapter.epyc_router import env_for_route, select_device_for_task
except ImportError:
    select_device_for_task = None
    env_for_route = None
from .historical import hyperbolic_gradient_study, replay_jax_40634
from .historical_matrix import run_hyperbolic_matrix
from .ledger import completed_shard, load_ledger, save_shard
from .matrix import run_matrix, run_relation_matrix
from .metamorphic import (
    PROPERTY_BACKENDS as PROPERTY_BACKENDS,
)
from .metamorphic import (
    MetamorphicEvidenceError,
    MetamorphicPropertyError,
    build_property_artifact,
    compare_property_evidence,
    curated_properties,
    load_property_evidence,
    property_coverage,
    run_curated_properties,
    run_property_campaign,
)
from .minimization import minimize
from .model import ComparisonPolicy
from .mutation import evaluate_property_sharpness
from .outcomes import compare_outcomes
from .performance import PerformanceArtifactError, compare_benchmarks, compare_compilation_cache
from .pipeline import FaultInjection, run_backend, run_comparison
from .readiness import (
    ReadinessEvidenceError,
    assess_upstream_readiness,
    build_reproduction_evidence,
    load_reproduction_evidence,
    run_readiness_preflight,
)
from .relational import (
    minimize_relational,
    reproduce_relational_isolated,
    run_relational_comparison,
    write_relational_report,
)
from .reporting import write_report
from .runtime import RUNTIME_PROFILES, runtime_profile
from .stability import check_stability
from .stablehlo import export_stablehlo
from .storage import (
    ArtifactError,
    CaseArtifact,
    RelationalArtifact,
    load_case,
    load_relational_case,
    save_case,
    save_json,
    save_relational_case,
)
from .tracing import load_and_trace_target
from .triage import format_triage_issue


def _emit(data: Any) -> None:
    print(json.dumps(data, indent=2, sort_keys=True, default=str))


def _load(path: str) -> CaseArtifact:
    try:
        return load_case(path)
    except ArtifactError as exc:
        raise SystemExit(f"invalid case artifact: {exc}") from exc


def _load_relation(path: str) -> RelationalArtifact:
    try:
        return load_relational_case(path)
    except ArtifactError as exc:
        raise SystemExit(f"invalid relational artifact: {exc}") from exc


def command_doctor(_: argparse.Namespace) -> int:
    _emit(doctor())
    return 0


def command_generate(args: argparse.Namespace) -> int:
    workload = (
        synthetic_control(args.seed)
        if args.synthetic
        else generate(
            GenerationConfig(
                seed=args.seed,
                max_rank=args.max_rank,
                max_nodes=args.max_nodes,
                dtype=args.dtype,
                input_mode=args.input_mode,
            )
        )
    )
    artifact = CaseArtifact(
        workload=workload,
        expected_classification=Classification.NUMERICAL_DISCREPANCY.value
        if args.synthetic
        else None,
        fault=FaultInjection(args.offset) if args.synthetic else None,
        provenance="synthetic-control" if args.synthetic else "generated",
    )
    output = save_case(args.output, artifact)
    _emit({"case": str(output), "workload_sha256": workload.digest(), "synthetic": args.synthetic})
    return 0


def command_run(args: argparse.Namespace) -> int:
    artifact = _load(args.case)
    result = run_backend(artifact.workload, args.backend)
    _emit(result.summary())
    return 0 if result.status.value == "ok" else 2


def command_diff(args: argparse.Namespace) -> int:
    actual_path = None
    desired_path = None
    if getattr(args, "paths", None) and len(args.paths) == 2:
        actual_path = args.paths[0]
        desired_path = args.paths[1]
    elif getattr(args, "actual", None) and getattr(args, "desired", None):
        actual_path = args.actual
        desired_path = args.desired
    else:
        sys.stderr.write(
            "Error: Must specify two paths to diff "
            "(e.g. `xlaxiom diff a.safetensors b.safetensors` "
            "or `--actual a --desired b`)\n"
        )
        return 2

    p_act = Path(actual_path)
    p_des = Path(desired_path)
    if not p_act.exists():
        raise FileNotFoundError(f"Actual path not found: {p_act}")
    if not p_des.exists():
        raise FileNotFoundError(f"Desired path not found: {p_des}")

    is_checkpoint = (
        p_act.is_dir()
        or p_act.suffix.lower() in {".safetensors", ".npz", ".json"}
        or p_des.is_dir()
        or p_des.suffix.lower() in {".safetensors", ".npz", ".json"}
    )

    if is_checkpoint:
        report = audit_checkpoint_parity(
            actual_path,
            desired_path,
            rtol=args.rtol,
            atol=args.atol,
        )
        print(report.format_summary())
        if getattr(args, "html", None):
            out_html = Path(args.html)
            out_html.parent.mkdir(parents=True, exist_ok=True)
            out_html.write_text(generate_checkpoint_html(report), encoding="utf-8")
        if getattr(args, "output", None):
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if out_p.suffix == ".html":
                out_p.write_text(generate_checkpoint_html(report), encoding="utf-8")
            else:
                save_json(out_p, asdict(report))

        min_snr = getattr(args, "min_snr", None)
        if min_snr is not None:
            for _, d in report.weight_diffs:
                if not math.isnan(d.snr_db) and d.snr_db < min_snr:
                    return 1
        return 0 if report.is_identical else 1
    else:
        actual = np.load(actual_path)
        desired = np.load(desired_path)
        d = diff(
            actual,
            desired,
            rtol=args.rtol,
            atol=args.atol,
            equal_nan=args.equal_nan,
            check_signed_zero=args.check_signed_zero,
        )
        print(d.format_summary())
        if getattr(args, "html", None):
            out_html = Path(args.html)
            out_html.parent.mkdir(parents=True, exist_ok=True)
            out_html.write_text(generate_visualizer_html(d), encoding="utf-8")
        if getattr(args, "output", None):
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if out_p.suffix == ".html":
                out_p.write_text(generate_visualizer_html(d), encoding="utf-8")
            else:
                save_json(out_p, asdict(d))
        return 0 if d.is_close else 1


def command_quant_audit(args: argparse.Namespace) -> int:
    target_str = getattr(args, "target", None) or getattr(args, "tensor", None)
    if not target_str:
        sys.stderr.write("Error: Must specify tensor or checkpoint path for quant-audit.\n")
        return 2

    p = Path(target_str)
    if not p.exists():
        raise FileNotFoundError(f"Target path not found: {p}")

    is_checkpoint = p.is_dir() or p.suffix.lower() in {".safetensors", ".npz", ".json"}
    if is_checkpoint:
        ckpt_report = audit_checkpoint_quantization(p, target_dtype=args.dtype)
        print(ckpt_report.format_summary())
        if getattr(args, "output", None):
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            save_json(out_p, asdict(ckpt_report))
        return 0 if ckpt_report.critical_risk_weights == 0 else 1
    else:
        tensor = np.load(p)
        report = audit_quantization_risk(
            tensor,
            target_dtype=args.dtype,
            scale=args.scale,
            percentile=args.percentile,
        )
        print(report.format_summary())
        if getattr(args, "output", None):
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if out_path.suffix == ".html":
                out_path.write_text(report._repr_html_(), encoding="utf-8")
            else:
                save_json(out_path, asdict(report))
        return 0 if report.risk_level != "CRITICAL" else 1


def command_precision_audit(args: argparse.Namespace) -> int:
    artifact = _load(args.case)
    formats = ("fp8_e4m3", "fp8_e5m2", "fp16") if args.format == "all" else (args.format,)
    report = audit_workload_precision(
        artifact.workload,
        default_bounds=(float(args.input_min), float(args.input_max)),
        formats=formats,
    )
    payload = report.to_dict()
    if getattr(args, "output", None):
        save_json(args.output, payload)
    _emit(payload)
    if getattr(args, "fail_on_critical", False) and report.critical_hazards > 0:
        return 1
    return 0


def command_lint_checkpoint(args: argparse.Namespace) -> int:
    from .lint import lint_checkpoint

    report = lint_checkpoint(args.checkpoint)
    print(report.format_summary())
    if getattr(args, "output", None):
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        save_json(out_p, asdict(report))

    if report.status == "CORRUPTED":
        return 1
    if report.status == "WARNING" and getattr(args, "fail_on_warning", False):
        return 1
    return 0


def _load_cli_tensors(path_str: str) -> dict[str, np.ndarray[Any, Any]]:
    p = Path(path_str)
    if not p.exists():
        raise FileNotFoundError(f"Input path not found: {p}")
    if p.is_dir() or p.suffix.lower() in (".safetensors", ".json"):
        return read_checkpoint(p)
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as data:
            return {k: np.asarray(data[k]) for k in data.files if not k.startswith("__")}
    return {"output": np.load(p, allow_pickle=False)}


def _write_junit_xml(diffs: list[tuple[str, Any]], out_path: Path) -> None:
    total = len(diffs)
    failures = sum(1 for _, d in diffs if not d.is_close)
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        (
            f'<testsuite name="xlaxiom-ci-gate" tests="{total}" '
            f'failures="{failures}" errors="0" time="0.000">'
        ),
    ]
    for name, d in diffs:
        lines.append(f'  <testcase classname="xlaxiom.ci" name="{name}">')
        if not d.is_close:
            diag = (
                d.diagnosis.replace("&", "&amp;")
                .replace("<", "&lt;")
                .replace(">", "&gt;")
                .replace('"', "&quot;")
            )
            lines.append(f'    <failure message="{diag}">{diag}</failure>')
        lines.append("  </testcase>")
    lines.append("</testsuite>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def command_ci_gate(args: argparse.Namespace) -> int:
    try:
        dict_actual = _load_cli_tensors(args.actual)
        dict_desired = _load_cli_tensors(args.desired)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"ci-gate could not load inputs: {exc}") from exc

    common_keys = sorted(set(dict_actual) & set(dict_desired))
    if not common_keys:
        cands = list(dict_actual.keys())[:5]
        bases = list(dict_desired.keys())[:5]
        raise SystemExit(
            f"ci-gate error: no matching tensor keys between "
            f"candidate ({cands}) and baseline ({bases})."
        )

    diff_items = [
        (k, diff(dict_actual[k], dict_desired[k], rtol=args.rtol, atol=args.atol))
        for k in common_keys
    ]
    gate = evaluate_ci_gate(
        diff_items,
        min_snr_db=args.min_snr,
        commit_sha=args.commit,
        baseline_ref=args.baseline_ref,
    )
    print(gate.summary_markdown)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(gate.pr_comment_markdown, encoding="utf-8")
    if getattr(args, "junit_xml", None):
        _write_junit_xml(diff_items, Path(args.junit_xml))
    return 0 if gate.passed else 1


def command_snapshot(args: argparse.Namespace) -> int:
    if args.snapshot_command == "record":
        try:
            tensors = _load_cli_tensors(args.input)
        except Exception as exc:
            raise SystemExit(f"snapshot record failed to read input: {exc}") from exc
        payload = tensors if len(tensors) > 1 or "output" not in tensors else tensors["output"]
        save_golden(args.path, payload)
        print(f"Recorded golden snapshot to '{args.path}' ({len(tensors)} tensor(s)).")
        return 0
    elif args.snapshot_command == "check":
        try:
            tensors = _load_cli_tensors(args.input)
            payload = tensors if len(tensors) > 1 or "output" not in tensors else tensors["output"]
            diffs = check_golden(
                args.path,
                payload,
                rtol=args.rtol,
                atol=args.atol,
                max_ulp=args.max_ulp,
            )
            print(f"Snapshot check PASSED against '{args.path}' ({len(diffs)} tensor(s) verified).")
            return 0
        except Exception as exc:
            print(f"Snapshot check FAILED: {exc}")
            return 1
    return 0


def command_checkpoint_audit(args: argparse.Namespace) -> int:
    try:
        report = audit_checkpoint_parity(
            args.baseline, args.candidate, rtol=args.rtol, atol=args.atol
        )
    except (FileNotFoundError, ValueError, ImportError) as exc:
        raise SystemExit(f"checkpoint-audit failed: {exc}") from exc
    print(report.format_summary())
    if args.output:
        save_json(args.output, asdict(report))
    return 0 if report.is_identical else 1


def command_compare(args: argparse.Namespace) -> int:
    artifact = _load(args.case)
    comparison = run_comparison(
        artifact.workload,
        args.mode or artifact.comparison_mode,
        artifact.fault if args.inject else None,
    )
    record = comparison.to_dict()
    if args.output:
        save_json(args.output, record)
    _emit(record)
    return 0 if comparison.classification == Classification.PASS else 1


def command_outcomes(args: argparse.Namespace) -> int:
    """Compare execution terminal states without conflating them with output equality."""
    artifact = _load(args.case)
    left = run_backend(artifact.workload, args.left_backend)
    right = run_backend(artifact.workload, args.right_backend)
    result = compare_outcomes(left, right, artifact.workload.policy)
    record = result.to_dict()
    if args.output:
        save_json(args.output, record)
    _emit(record)
    return 0 if result.classification == Classification.PASS else 1


def command_minimize(args: argparse.Namespace) -> int:
    artifact = _load(args.case)
    baseline = run_comparison(artifact.workload, artifact.comparison_mode, artifact.fault)
    expected_text = artifact.expected_classification or baseline.classification.value
    try:
        expected = Classification(expected_text)
    except ValueError as exc:
        raise SystemExit(f"case has invalid expected classification {expected_text!r}") from exc
    if baseline.classification != expected:
        _emit(
            {
                "baseline": baseline.to_dict(),
                "error": "failure predicate is not currently reproducible",
            }
        )
        return 2

    outcome = minimize(
        artifact.workload,
        lambda candidate: run_comparison(
            candidate, artifact.comparison_mode, artifact.fault
        ).failure_signature(),
        baseline.failure_signature(),
        args.max_evaluations,
    )
    minimized = CaseArtifact(
        workload=outcome.workload,
        expected_classification=expected.value,
        comparison_mode=artifact.comparison_mode,
        fault=artifact.fault,
        provenance=artifact.provenance,
        minimization={**outcome.stats.__dict__, "original_sha256": artifact.workload.digest()},
    )
    output = save_case(args.output, minimized)
    _emit({"case": str(output), "stats": minimized.minimization})
    return 0


def command_reproduce(args: argparse.Namespace) -> int:
    artifact = _load(args.case)
    environment = None
    if args.environment_evidence:
        try:
            environment = load_environment(args.environment_evidence)
        except ArtifactError as exc:
            raise SystemExit(f"invalid environment evidence: {exc}") from exc
    comparison = run_comparison(artifact.workload, artifact.comparison_mode, artifact.fault)
    try:
        record = build_reproduction_evidence(artifact, comparison, environment)
    except ReadinessEvidenceError as exc:
        raise SystemExit(f"cannot create reproduction evidence: {exc}") from exc
    if args.output:
        save_json(args.output, record)
    _emit(record)
    return 0 if record["verdict"] == "reproduced" else 1


def command_report(args: argparse.Namespace) -> int:
    artifact = _load(args.case)
    comparison = run_comparison(artifact.workload, artifact.comparison_mode, artifact.fault)
    json_path, markdown_path = write_report(args.output, artifact, comparison, args.case)
    _emit(
        {
            "json": str(json_path),
            "markdown": str(markdown_path),
            "html": str(Path(args.output) / "report.html"),
            "classification": comparison.classification.value,
        }
    )
    return 0


def command_benchmark(args: argparse.Namespace) -> int:
    artifact = _load(args.case)
    if args.backend == "jax-jit":
        record: dict[str, Any] = benchmark_jax(artifact.workload, args.measurements)
    else:
        warmup = run_backend(artifact.workload, args.backend)
        if warmup.status.value != "ok":
            _emit(warmup.summary())
            return 2
        timings: list[float] = []
        for _ in range(args.measurements):
            started = perf_counter()
            result = run_backend(artifact.workload, args.backend)
            if result.status.value != "ok":
                _emit(result.summary())
                return 2
            timings.append((perf_counter() - started) * 1000)
        record = {
            "backend": args.backend,
            "warmup_ms": warmup.duration_ms,
            "measurements": args.measurements,
            "median_ms": median(timings),
            "min_ms": min(timings),
            "max_ms": max(timings),
        }
    record["performance_version"] = "1.0"
    record["workload_sha256"] = artifact.workload.digest()
    if args.output:
        save_json(args.output, record)
    if args.baseline:
        try:
            baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
            if not isinstance(baseline, dict):
                raise PerformanceArtifactError("baseline must be a JSON object")
            assessment = compare_benchmarks(baseline, record, args.max_relative_regression)
        except (OSError, json.JSONDecodeError, PerformanceArtifactError) as exc:
            raise SystemExit(f"invalid performance baseline: {exc}") from exc
        _emit({"benchmark": record, "baseline_assessment": assessment})
        return (
            1 if assessment["classification"] == Classification.PERFORMANCE_REGRESSION.value else 0
        )
    _emit(record)
    return 0


def command_cache(args: argparse.Namespace) -> int:
    """Compare bounded cold/warm compilation records without overclaiming cache internals."""
    try:
        cold = json.loads(Path(args.cold).read_text(encoding="utf-8"))
        warm = json.loads(Path(args.warm).read_text(encoding="utf-8"))
        if not isinstance(cold, dict) or not isinstance(warm, dict):
            raise PerformanceArtifactError("cache records must be JSON objects")
        result = compare_compilation_cache(cold, warm, args.max_relative_warm_compile)
    except (OSError, json.JSONDecodeError, PerformanceArtifactError) as exc:
        raise SystemExit(f"invalid cache evidence: {exc}") from exc
    if args.output:
        save_json(args.output, result)
    _emit(result)
    return 0 if result["classification"] == Classification.PASS.value else 1


def command_stability(args: argparse.Namespace) -> int:
    artifact = _load(args.case)
    try:
        record = check_stability(artifact.workload, args.backend, args.runs)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.output:
        save_json(args.output, record)
    _emit(record)
    return 0 if record["classification"] == Classification.PASS.value else 1


def command_readiness(args: argparse.Namespace) -> int:
    if getattr(args, "preflight", False):
        report = run_readiness_preflight(args.case, getattr(args, "markdown", None))
        if args.output:
            save_json(args.output, report)
        _emit(report)
        return 0 if report["preflight_passed"] else 1
    artifact = _load(args.case)
    try:
        reproductions = tuple(
            load_reproduction_evidence(path) for path in args.reproduction_evidence or ()
        )
        environments = tuple(load_environment(path) for path in args.environment_evidence or ())
        assessment = assess_upstream_readiness(artifact, reproductions, environments)
    except (ArtifactError, ReadinessEvidenceError) as exc:
        raise SystemExit(f"invalid readiness evidence: {exc}") from exc
    if args.output:
        save_json(args.output, assessment)
    _emit(assessment)
    return 0 if assessment["ready"] or not args.strict else 1


def command_hlo(args: argparse.Namespace) -> int:
    artifact = _load(args.case)
    if getattr(args, "verify", False):
        from .stablehlo import verify_stablehlo_roundtrip

        audit = verify_stablehlo_roundtrip(artifact.workload)
        if args.output:
            save_json(args.output, audit)
        _emit(audit)
        return 0 if audit["verified"] else 1

    mlir = export_stablehlo(artifact.workload)
    if args.output:
        Path(args.output).write_text(mlir, encoding="utf-8")
    else:
        print(mlir)
    return 0


def command_efficiency(args: argparse.Namespace) -> int:
    artifact = _load(args.case)
    if getattr(args, "empirical", False):
        from .efficiency import profile_efficiency_empirical

        result = profile_efficiency_empirical(artifact.workload, hardware_target=args.hardware)
    else:
        profile = profile_efficiency(artifact.workload, hardware_target=args.hardware)
        result = profile.to_dict()
    if args.output:
        save_json(args.output, result)
    _emit(result)
    return 0


def command_historical(_: argparse.Namespace) -> int:
    observation = replay_jax_40634()
    _emit(observation.to_dict())
    return (
        0
        if observation.classification
        in {"resolved_historical_regression", "known_historical_regression_reproduced"}
        else 1
    )


def command_historical_study(args: argparse.Namespace) -> int:
    study = hyperbolic_gradient_study()
    if args.output:
        save_json(args.output, study)
    _emit(study)
    return 0


def command_historical_matrix(args: argparse.Namespace) -> int:
    _emit(run_hyperbolic_matrix(args.version, args.output))
    return 0


def command_gradient(args: argparse.Namespace) -> int:
    case = generate_gradient_case(args.seed)
    if getattr(args, "audit_invariants", False):
        from .gradients import audit_higher_order_invariants

        result = audit_higher_order_invariants(case)
    elif getattr(args, "higher_order", False):
        result = run_higher_order_gradient_case(case)
    else:
        result = run_gradient_case(case)
    if getattr(args, "output", None):
        save_json(args.output, result)
    _emit(result)
    return 0 if result["classification"] == "pass" else 1


def command_gradient_campaign(args: argparse.Namespace) -> int:
    _ensure_gpu_runtime()
    try:
        result = run_gradient_campaign(args.cases, args.seed)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.output:
        save_json(args.output, result)
    _emit(result)
    return 0 if not result["candidate_anomalies"] else 1


def command_gradient_compare(args: argparse.Namespace) -> int:
    try:
        result = compare_gradient_campaigns(
            load_gradient_campaign(args.baseline), load_gradient_campaign(args.comparison)
        )
    except GradientArtifactError as exc:
        raise SystemExit(f"invalid gradient campaign artifact: {exc}") from exc
    if args.output:
        save_json(args.output, result)
    _emit(result)
    return 0


def command_campaign(args: argparse.Namespace) -> int:
    try:
        record = run_cpu_campaign(
            configure_campaign(
                args.profile,
                cases=args.cases,
                seed=args.seed,
                max_duration_s=args.max_duration_s,
                isolate=args.isolate,
                case_timeout_s=args.case_timeout_s,
                case_memory_mb=args.case_memory_mb,
            )
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if args.output:
        save_json(args.output, record)
    _emit(record)
    return 0 if not record["candidate_anomalies"] else 1


def command_property_list(_: argparse.Namespace) -> int:
    _emit(
        {
            "corpus_version": "1.0",
            "kind": "metamorphic-property-catalog",
            "properties": [
                {
                    "identifier": property_definition.identifier,
                    "title": property_definition.title,
                    "description": property_definition.description,
                    "relation": property_definition.relation,
                }
                for property_definition in curated_properties()
            ],
        }
    )
    return 0


def _property_policy(args: argparse.Namespace) -> ComparisonPolicy | None:
    if args.rtol is None and args.atol is None:
        return None
    default = ComparisonPolicy()
    policy = ComparisonPolicy(
        identifier="property-cli-override-v1",
        rtol=default.rtol if args.rtol is None else args.rtol,
        atol=default.atol if args.atol is None else args.atol,
    )
    policy.validate()
    return policy


def command_property_run(args: argparse.Namespace) -> int:
    if args.backend.startswith("jax-gpu"):
        _ensure_gpu_runtime()
    try:
        result = run_curated_properties(
            seed=args.seed,
            backend=args.backend,
            identifiers=tuple(args.property) if args.property else None,
            policy=_property_policy(args),
        )
    except ValueError as exc:
        raise SystemExit(f"invalid curated property corpus: {exc}") from exc
    if args.output:
        save_json(args.output, result)
    _emit(result)
    return 0 if result["counts"][Classification.PASS.value] == len(result["properties"]) else 1


def command_property_campaign(args: argparse.Namespace) -> int:
    if args.backend.startswith("jax-gpu"):
        _ensure_gpu_runtime()
    try:
        result = run_property_campaign(
            cases=args.cases,
            seed=args.seed,
            backend=args.backend,
            identifiers=tuple(args.property) if args.property else None,
            policy=_property_policy(args),
        )
    except ValueError as exc:
        raise SystemExit(f"invalid property campaign: {exc}") from exc
    if args.output:
        save_json(args.output, result)
    _emit(result)
    return 0 if not result["candidate_observations"] else 1


def command_property_compare(args: argparse.Namespace) -> int:
    """Compare identical curated-property workloads across two backends."""
    try:
        result = compare_property_evidence(
            load_property_evidence(args.baseline), load_property_evidence(args.comparison)
        )
    except MetamorphicEvidenceError as exc:
        raise SystemExit(f"invalid property evidence comparison: {exc}") from exc
    if args.output:
        save_json(args.output, result)
    _emit(result)
    return 0


def command_property_coverage(args: argparse.Namespace) -> int:
    try:
        result = property_coverage(args.seed)
    except MetamorphicPropertyError as exc:
        raise SystemExit(f"invalid curated property corpus: {exc}") from exc
    if args.output:
        save_json(args.output, result)
    _emit(result)
    return 0


def command_property_sharpness(args: argparse.Namespace) -> int:
    try:
        report = evaluate_property_sharpness(args.property, args.seed, args.backend)
    except ValueError as exc:
        raise SystemExit(f"cannot evaluate property sharpness: {exc}") from exc
    record = report.to_dict()
    if args.output:
        save_json(args.output, record)
    _emit(record)
    return 0


def command_attest_sign(args: argparse.Namespace) -> int:
    try:
        record = sign_attestation(args.subject, args.private_key)
        path = save_attestation(args.output, record)
    except ArtifactError as exc:
        raise SystemExit(f"cannot sign attestation: {exc}") from exc
    _emit({"attestation": str(path), "subject_sha256": record["subject_sha256"]})
    return 0


def command_attest_verify(args: argparse.Namespace) -> int:
    try:
        valid = verify_subject_attestation(
            load_attestation(args.attestation), args.subject, args.public_key
        )
    except ArtifactError as exc:
        raise SystemExit(f"cannot verify attestation: {exc}") from exc
    _emit({"attestation": args.attestation, "verified": valid})
    return 0 if valid else 1


def command_environment_capture(args: argparse.Namespace) -> int:
    evidence = capture_environment(args.label)
    path = save_environment(args.output, evidence)
    _emit({"environment": str(path), "sha256": evidence["sha256"]})
    return 0


def command_environment_compare(args: argparse.Namespace) -> int:
    try:
        result = compare_environments(
            load_environment(args.primary), load_environment(args.secondary)
        )
    except ArtifactError as exc:
        raise SystemExit(f"invalid environment evidence: {exc}") from exc
    if args.output:
        save_json(args.output, result)
    _emit(result)
    return 0 if result["independent"] else 1


def command_runtime_list(_: argparse.Namespace) -> int:
    _emit(
        {
            "profiles": [
                {
                    "identifier": profile.identifier,
                    "environment": profile.environment,
                    "description": profile.description,
                }
                for profile in RUNTIME_PROFILES.values()
            ],
            "note": (
                "Profiles are applied only to a fresh child process and never modify this shell."
            ),
        }
    )
    return 0


def command_runtime_compare(args: argparse.Namespace) -> int:
    """Run a comparison in a clean process under an explicit, non-persistent profile."""
    try:
        profile = runtime_profile(args.profile)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    environment = os.environ.copy()
    environment.update(profile.environment)
    command = [sys.executable, "-m", "xlaxiom", "compare", "--case", args.case]
    if args.mode:
        command.extend(("--mode", args.mode))
    completed = subprocess.run(
        command, capture_output=True, text=True, env=environment, check=False
    )
    try:
        child = json.loads(completed.stdout)
    except json.JSONDecodeError:
        child = {"raw_stdout": completed.stdout[-2000:], "raw_stderr": completed.stderr[-2000:]}
    record = {
        "runtime_profile_version": "1.0",
        "profile": profile.identifier,
        "environment": profile.environment,
        "child_exit_code": completed.returncode,
        "child": child,
    }
    if args.output:
        save_json(args.output, record)
    _emit(record)
    return completed.returncode


def _reexec_x64_if_requested(args: argparse.Namespace, argv: list[str] | None) -> int | None:
    """Start a clean interpreter with JAX x64 enabled before it imports JAX."""
    if not getattr(args, "x64", False) or os.environ.get("XLAXIOM_X64_REEXEC") == "1":
        return None
    environment = os.environ.copy()
    environment["JAX_ENABLE_X64"] = "1"
    environment["XLAXIOM_X64_REEXEC"] = "1"
    command_args = sys.argv[1:] if argv is None else argv
    completed = subprocess.run(
        [sys.executable, "-m", "xlaxiom", *command_args], env=environment, check=False
    )
    return completed.returncode


def command_relation_create(args: argparse.Namespace) -> int:
    try:
        artifact = build_property_artifact(args.property, args.seed, args.backend)
    except MetamorphicPropertyError as exc:
        raise SystemExit(f"invalid curated property: {exc}") from exc
    path = save_relational_case(args.output, artifact)
    _emit(
        {
            "case": str(path),
            "sha256": artifact.to_dict()["sha256"],
            "identifier": artifact.identifier,
        }
    )
    return 0


def command_relation_run(args: argparse.Namespace) -> int:
    artifact = _load_relation(args.case)
    comparison = run_relational_comparison(artifact)
    record = comparison.to_dict()
    if args.output:
        save_json(args.output, record)
    _emit(record)
    return 0 if comparison.classification == Classification.PASS else 1


def command_relation_minimize(args: argparse.Namespace) -> int:
    artifact = _load_relation(args.case)
    try:
        outcome = minimize_relational(artifact, args.max_evaluations)
    except ArtifactError as exc:
        raise SystemExit(f"cannot minimize relational artifact: {exc}") from exc
    path = save_relational_case(args.output, outcome.artifact)
    _emit(
        {
            "case": str(path),
            "left": asdict(outcome.left),
            "right": asdict(outcome.right),
            "duration_ms": outcome.duration_ms,
        }
    )
    return 0


def command_relation_reproduce(args: argparse.Namespace) -> int:
    artifact = _load_relation(args.case)
    try:
        result = reproduce_relational_isolated(artifact, args.attempts, args.timeout_s)
    except ArtifactError as exc:
        raise SystemExit(f"cannot reproduce relational artifact: {exc}") from exc
    _emit(result)
    expected = artifact.expected_classification
    return 0 if result["reproduced"] and result["classification"] == expected else 1


def command_relation_report(args: argparse.Namespace) -> int:
    artifact = _load_relation(args.case)
    comparison = run_relational_comparison(artifact)
    json_path, markdown_path = write_relational_report(args.output, artifact, comparison)
    _emit(
        {
            "json": str(json_path),
            "markdown": str(markdown_path),
            "classification": comparison.classification.value,
        }
    )
    return 0


def command_matrix_run(args: argparse.Namespace) -> int:
    _emit(run_matrix(args.config, args.case, args.output))
    return 0


def command_matrix_relation(args: argparse.Namespace) -> int:
    _emit(run_relation_matrix(args.config, args.case, args.output))
    return 0


def command_matrix_doctor(_: argparse.Namespace) -> int:
    _emit({"cuda": cuda_capability(), "format": "JSON matrix config only in v0.3"})
    return 0


def command_gpu_doctor(_: argparse.Namespace) -> int:
    """Report real hardware capability without executing anything on a GPU."""
    devices = enumerate_physical_gpus()
    _emit(
        {
            "driver": driver_capability(),
            "runtime": cuda_capability(),
            "recommended_variant": recommended_variant(),
            "environment_risks": {
                "ld_library_path": library_path_risk(),
                "ordinal_ordering": ordinal_ordering_risk(devices),
            },
        }
    )
    return 0


def command_gpu_validate(args: argparse.Namespace) -> int:
    """Validate every visible GPU: capability gate, idleness gate, then bounded probe."""
    devices = enumerate_physical_gpus()
    report = validate_all(devices, allow_busy=args.allow_busy)
    if args.output:
        save_json(args.output, report)
    _emit(report)
    if args.report:
        path = write_gpu_report(args.report, report)
        _emit({"markdown": str(path)})
    return 0 if report["summary"]["unsupported"] == 0 else 2


def command_gpu_epyc(args: argparse.Namespace) -> int:
    """Show the EPYC routing decision for a task/model and print the env to apply."""
    if select_device_for_task is None or env_for_route is None:
        raise SystemExit(
            "xlaxiom_adapter is not installed; install the EPYC adapter to use this command"
        )
    route = select_device_for_task(
        task=args.task,
        model=args.model,
        context=args.context,
        parallel=args.parallel,
    )
    env = env_for_route(route)
    _emit(
        {
            "route": {
                "task": route.task,
                "cuda_ordinal": route.cuda_ordinal,
                "gpu_name": route.gpu_name,
                "reason": route.reason,
            },
            "env": env,
            "apply": " ".join(f"{k}={v}" for k, v in env.items()),
        }
    )
    return 0


def _epyc_preferred_ordinal() -> int | None:
    """If EPYC routing is requested via env vars, return the preferred CUDA ordinal.

    Returns ``None`` when the adapter is unavailable or no routing env vars are set.
    """
    if select_device_for_task is None or env_for_route is None:
        return None
    task = os.environ.get("XLAXIOM_EPYC_TASK", "")
    model = os.environ.get("XLAXIOM_EPYC_MODEL", "")
    if not task and not model:
        return None
    try:
        route = select_device_for_task(
            task=task or "default",
            model=model or "",
        )
        return route.cuda_ordinal
    except Exception:
        return None


def _gpu_interpreter() -> tuple[str, int] | None:
    """Find the isolated interpreter that owns a CUDA-enabled jaxlib for a visible GPU.

    Returns the interpreter path and the CUDA ordinal to expose to it, or ``None`` when
    no usable isolated environment exists.
    """
    try:
        devices = enumerate_physical_gpus()
    except Exception:
        return None
    if not devices:
        return None

    epyc_ordinal = _epyc_preferred_ordinal()
    if epyc_ordinal is not None:
        for device in devices:
            if device.ordinal != epyc_ordinal:
                continue
            variant, _ = select_variant(device)
            if variant is None:
                continue
            interpreter = variant_python(variant)
            if not os.path.isfile(interpreter):
                continue
            if _interpreter_has_gpu(interpreter):
                return interpreter, device.ordinal
        # EPYC ordinal requested but not found/usable; fall through to normal scan.

    for device in devices:
        variant, _ = select_variant(device)
        if variant is None:
            continue
        interpreter = variant_python(variant)
        if not os.path.isfile(interpreter):
            continue
        if _interpreter_has_gpu(interpreter):
            return interpreter, device.ordinal
    return None


def _interpreter_has_gpu(interpreter: str) -> bool:
    """True when that interpreter can really initialize a JAX GPU device."""
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    environment[JAX_GPU_PREALLOCATE] = "false"
    try:
        completed = subprocess.run(
            [
                interpreter,
                "-c",
                "import sys,jax;sys.exit(0 if jax.devices('gpu') else 1)",
            ],
            capture_output=True,
            text=True,
            timeout=120,
            env=environment,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


def _active_jax_gpu_runtime() -> bool:
    """True only when this interpreter can initialize a JAX GPU device."""
    # This command may be invoked directly from the isolated interpreter. Set the
    # bounded-memory policy before its first JAX import, not only for re-exec children.
    os.environ[JAX_GPU_PREALLOCATE] = "false"
    try:
        import jax

        return bool(jax.devices("gpu"))
    except Exception:
        return False


def _ensure_gpu_runtime() -> None:
    """Re-execute a GPU command inside the isolated interpreter owning the CUDA jaxlib.

    The repository's primary environment is deliberately CPU-only, so a GPU campaign or
    historical study would otherwise honestly report ``unsupported_backend``. When an
    isolated CUDA environment exists, the command re-executes itself there with the
    shadowing host library path removed for that process only. The host driver, system
    CUDA, and every other service are never touched.
    """
    if _active_jax_gpu_runtime():
        return
    target = _gpu_interpreter()
    if target is None:
        return
    interpreter, ordinal = target
    interpreter_path = os.path.abspath(interpreter)
    if os.environ.get("XLAXIOM_GPU_REEXEC") == interpreter_path:
        raise SystemExit(
            "the isolated CUDA interpreter did not initialize a GPU device; "
            "stopping to avoid a re-execution loop"
        )
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    environment[JAX_GPU_PREALLOCATE] = "false"
    # The marker is an exact interpreter path, not a generic boolean. A manually
    # inherited legacy value such as ``1`` must never suppress a required re-exec.
    environment["XLAXIOM_GPU_REEXEC"] = interpreter_path
    environment["CUDA_VISIBLE_DEVICES"] = str(ordinal)
    result = subprocess.run(
        [interpreter, "-m", "xlaxiom", *sys.argv[1:]],
        env=environment,
        check=False,
    )
    raise SystemExit(result.returncode)


def command_gpu_campaign(args: argparse.Namespace) -> int:
    """Run the bounded real-GPU campaign only for devices that passed every probe."""
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("shard index must be non-negative and less than shard count")
    if args.resume and not args.ledger:
        raise SystemExit("--resume requires --ledger")
    _ensure_gpu_runtime()
    devices = enumerate_physical_gpus()
    report = validate_all(devices, allow_busy=args.allow_busy)
    passed = [
        (position, device)
        for position, (device, result) in enumerate(zip(devices, report["results"], strict=True))
        if result["state"] == DeviceState.PASS.value
    ]
    if not passed:
        _emit(
            {
                "campaign": "skipped",
                "reason": "no GPU passed every bounded probe; no campaign was run",
                "validation_summary": report["summary"],
            }
        )
        return 2
    if args.device is not None and not 0 <= args.device < len(passed):
        _emit(
            {
                "campaign": "skipped",
                "reason": (
                    f"device index {args.device} is out of range; {len(passed)} device(s) "
                    "passed every bounded probe in this process"
                ),
                "available": [
                    {
                        "index": index,
                        "name": device.name,
                        "ordinal": device.ordinal,
                        "nvidia_smi_index": device.smi_index,
                    }
                    for index, (_, device) in enumerate(passed)
                ],
                "hint": (
                    "A GPU re-exec pins CUDA_VISIBLE_DEVICES to one ordinal, so only that "
                    "device is visible. Re-run with CUDA_VISIBLE_DEVICES set to the "
                    "ordinal you want, or omit --device to use the visible device."
                ),
            }
        )
        return 2
    position, device = passed[args.device] if args.device is not None else passed[0]
    variant = report["results"][position]["variant"]
    # Record which device this run actually targeted. Under CUDA_VISIBLE_DEVICES the
    # runtime remaps the selected GPU to ordinal 0, so the campaign must state the
    # device it was asked to validate rather than inferring it from the visible set.
    shard_seed = args.seed + args.shard_index * args.cases
    shard = {
        "index": args.shard_index,
        "count": args.shard_count,
        "seed": shard_seed,
        "cases": args.cases,
    }
    run_identity = {
        "device_uuid_redacted": device.uuid_redacted,
        "variant": variant,
        "measurements": args.measurements,
    }
    campaign: dict[str, Any] | None = None
    if args.resume and args.ledger:
        try:
            campaign = completed_shard(load_ledger(args.ledger), run_identity, shard)
        except ArtifactError as exc:
            raise SystemExit(f"invalid campaign ledger: {exc}") from exc
    if campaign is None:
        campaign = run_gpu_campaign(
            device, variant or "cuda12", CampaignBudget(args.cases, shard_seed, args.measurements)
        )
        if args.ledger:
            try:
                save_shard(args.ledger, run_identity, shard, campaign)
            except ArtifactError as exc:
                raise SystemExit(f"cannot update campaign ledger: {exc}") from exc
        campaign["resumed"] = False
    else:
        campaign = {**campaign, "resumed": True}
    campaign["shard"] = shard
    campaign["requested_device"] = {
        "name": device.name,
        "ordinal": device.ordinal,
        "nvidia_smi_index": device.smi_index,
        "compute_capability": device.compute_capability,
        "uuid_redacted": device.uuid_redacted,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if args.output:
        save_json(args.output, campaign)
    _emit(campaign)
    return 0


def command_gpu_historical(args: argparse.Namespace) -> int:
    """Replay the documented JAX #40634 large-float32 gradient study on the GPU."""
    _ensure_gpu_runtime()
    report = validate_all(enumerate_physical_gpus(), allow_busy=args.allow_busy)
    if report["summary"]["pass"] == 0:
        _emit(
            {
                "study": "skipped",
                "reason": "no GPU passed every bounded probe; the study was not run",
                "validation_summary": report["summary"],
            }
        )
        return 2
    study = replay_jax_40634_on_gpu()
    if args.output:
        save_json(args.output, study)
    _emit(study)
    return 0


def write_gpu_report(path: str, report: dict[str, Any]) -> Path:
    """Write the portable Markdown hardware validation report."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# XLAxiom CUDA hardware validation report",
        "",
        f"- Platform: `{report['host']['platform']}`",
        f"- Python: `{report['host']['python']}`",
        f"- Driver: `{report['environment'].get('nvidia_driver')}`",
        f"- CUDA: `{report['environment'].get('cuda_version')}`",
        "",
        "## Summary",
        "",
        f"- PASS: {report['summary']['pass']}",
        f"- UNSUPPORTED: {report['summary']['unsupported']}",
        f"- BLOCKED: {report['summary']['blocked']}",
        f"- INCONCLUSIVE: {report['summary']['inconclusive']}",
        "",
        "## Devices",
        "",
        "| CUDA ordinal | nvidia-smi index | Device | SM | Variant | State | Reason |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for result in report["results"]:
        device = result["device"]
        lines.append(
            f"| {device['ordinal']} | {device['smi_index']} | {device['name']} | "
            f"{device['compute_capability']} | {result['variant']} | {result['state']} | "
            f"{result['reason']} |"
        )
    lines.extend(["", "## Reproduction (Linux)", "", "```console", "uv sync --extra dev"])
    for result in report["results"]:
        if result["state"] != DeviceState.PASS.value:
            continue
        environment = result.get("environment", {})
        lines.append(
            f"env -u LD_LIBRARY_PATH "
            f"CUDA_VISIBLE_DEVICES={environment.get('ordinal')} "
            f"uv run xlaxiom gpu validate"
        )
    lines.extend(
        [
            "```",
            "",
            "## Notes",
            "",
            *[f"- {note}" for note in report["notes"]],
            "",
            "No secrets, absolute personal paths, SSH keys, or raw GPU UUIDs are recorded.",
            "",
        ]
    )
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


def _platform_string() -> str:
    """The host platform string, recorded for portable corpus evidence."""
    import platform as platform_module

    return platform_module.platform()


def command_corpus_build(args: argparse.Namespace) -> int:
    """Build the curated corpus from reproduced findings and metamorphic properties."""
    from .corpus import (
        CorpusEntry,
        build_entry,
        minimize_finding_for_admission,
        reproduce_isolated,
        save_corpus,
    )
    from .generation import GenerationConfig, generate

    entries: list[dict[str, Any]] = []

    # Known historical behavior is admitted as known-historical, never as a new finding.
    known = _load_known_historical()
    if known is not None:
        entries.append(known)

    if args.backend.startswith("jax-gpu"):
        _ensure_gpu_runtime()

    # Use the same complete reviewed registry as ``property run``. Execution or
    # environment failures remain evidence but are not admitted as property results.
    suite = run_curated_properties(seed=args.seed, backend=args.backend)
    for result in suite["properties"]:
        if result["triage"] == "execution_or_environment_failure":
            continue
        definition = result["property"]
        entries.append(
            build_entry(
                CorpusEntry(
                    identifier=f"metamorphic-{definition['identifier']}",
                    category="metamorphic-property",
                    title=definition["title"],
                    summary=definition["description"],
                    classification=result["comparison"]["classification"],
                    reproductions=1,
                    property_check=result,
                    environment={"platform": _platform_string(), "backend": args.backend},
                    caveats=(
                        "A violation is an observation about the relation, not a "
                        "root-cause claim about any single backend.",
                    ),
                )
            )
        )

    # Reproduced findings require independent reproduction in fresh processes. Without
    # that evidence nothing is admitted, so a short run may yield no findings at all.
    for seed in range(args.cases):
        workload = generate(GenerationConfig(seed=args.seed + seed, max_dim=6))
        from .pipeline import run_comparison

        observation = run_comparison(workload, "jax-jit")
        if observation.classification == Classification.PASS:
            continue
        minimization = minimize_finding_for_admission(
            workload,
            observation.classification,
            max_evaluations=args.minimize_evaluations,
        )
        reduced = minimization.workload
        reproduction = reproduce_isolated(reduced, attempts=args.reproductions)
        if (
            not reproduction["reproduced"]
            or reproduction["classification"] != observation.classification.value
        ):
            continue
        entries.append(
            build_entry(
                CorpusEntry(
                    identifier=f"finding-{reduced.identifier}",
                    category="reproduced-finding",
                    title=f"Reproduced {observation.classification.value}",
                    summary=observation.explanation,
                    workload=reduced.canonical_dict(),
                    workload_sha256=reduced.digest(),
                    classification=observation.classification.value,
                    policy=reduced.policy.identifier,
                    reproductions=reproduction["attempts"],
                    minimization={
                        "original_workload_sha256": workload.digest(),
                        "reduced_workload_sha256": reduced.digest(),
                        "stats": asdict(minimization.stats),
                        "reproduction": reproduction,
                    },
                    environment={"platform": _platform_string()},
                    caveats=(
                        "Differential evidence only; requires independent "
                        "reproduction before any root-cause claim.",
                    ),
                )
            )
        )

    path = save_corpus(args.output, entries)
    _emit({"corpus": str(path), "entry_count": len(entries)})
    return 0


def command_corpus_validate(args: argparse.Namespace) -> int:
    """Validate a corpus document and report its composition."""
    from .corpus import load_corpus

    document = load_corpus(args.corpus)
    _emit(
        {
            "corpus": str(args.corpus),
            "entry_count": document["entry_count"],
            "categories": document["categories"],
        }
    )
    return 0


def command_corpus_metamorphic(args: argparse.Namespace) -> int:
    """Check every reviewed declarative property on the selected backend."""
    if args.backend.startswith("jax-gpu"):
        _ensure_gpu_runtime()
    suite = run_curated_properties(seed=args.seed, backend=args.backend)
    if args.output:
        save_json(args.output, suite)
    _emit(suite)
    return 0 if suite["counts"][Classification.PASS.value] == len(suite["properties"]) else 1


def _load_known_historical() -> dict[str, Any] | None:
    """Admit a documented historical regression as known-historical."""
    from .corpus import CorpusEntry, build_entry

    source = "package:xlaxiom/corpus/historical/jax-40634.json"
    try:
        payload = json.loads(
            files("xlaxiom")
            .joinpath("corpus", "historical", "jax-40634.json")
            .read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return None
    return build_entry(
        CorpusEntry(
            identifier=str(payload.get("identifier", "jax-40634")),
            category="known-historical",
            title="JAX issue #40634 large-float32 gradient",
            summary=(
                "Documented upstream behavior. Reproduced locally and explicitly not "
                "reported as a new XLAxiom finding."
            ),
            references=(str(payload.get("issue", "")),),
            reproductions=0,
            environment={"recorded_from": source},
            caveats=("Known upstream behavior; never represented as a new defect.",),
        )
    )


def command_bundle_create(args: argparse.Namespace) -> int:
    try:
        _emit(create_bundle(args.case, args.output))
    except ArtifactError as exc:
        raise SystemExit(f"cannot create bundle: {exc}") from exc
    return 0


def command_bundle_validate(args: argparse.Namespace) -> int:
    try:
        _emit(validate_bundle(args.bundle))
    except ArtifactError as exc:
        raise SystemExit(f"invalid bundle: {exc}") from exc
    return 0


def command_bundle_run(args: argparse.Namespace) -> int:
    try:
        _emit(run_bundle(args.bundle, args.output))
    except ArtifactError as exc:
        raise SystemExit(f"invalid bundle: {exc}") from exc
    return 0


def command_trace(args: argparse.Namespace) -> int:
    try:
        shapes = [tuple(int(d) for d in s.split(",")) for s in args.shapes.split(";") if s.strip()]
        dtypes = [d.strip() for d in args.dtypes.split(",")] if args.dtypes else None
        workload = load_and_trace_target(args.target, shapes, dtypes)
        save_json(args.output, workload.canonical_dict())
    except Exception as exc:
        raise SystemExit(f"tracing failed: {exc}") from exc
    _emit(
        {
            "status": "ok",
            "workload": workload.identifier,
            "output": args.output,
            "nodes": len(workload.nodes),
        }
    )
    return 0


def command_bisect(args: argparse.Namespace) -> int:
    try:
        versions = [v.strip() for v in args.versions.split(",") if v.strip()]
        result = bisect_versions(args.case, versions, timeout_s=args.timeout_s)
        data = result.to_dict()
        if args.output:
            save_json(args.output, data)
        _emit(data)
    except Exception as exc:
        raise SystemExit(f"bisection failed: {exc}") from exc
    return 0


def command_triage(args: argparse.Namespace) -> int:
    try:
        markdown = format_triage_issue(args.case, target_tracker=args.target)
        if args.output:
            Path(args.output).write_text(markdown, encoding="utf-8")
            _emit({"status": "ok", "target": args.target, "output": args.output})
        else:
            print(markdown)
    except Exception as exc:
        raise SystemExit(f"triage generation failed: {exc}") from exc
    return 0


def command_colab(args: argparse.Namespace) -> int:
    from .colab import generate_colab_notebook, save_colab_notebook

    case = _load(args.case)
    notebook = generate_colab_notebook(case, accelerator=args.accelerator)
    if args.output:
        out = save_colab_notebook(notebook, args.output)
        _emit({"status": "ok", "notebook_path": str(out), "accelerator": args.accelerator})
    else:
        _emit(notebook)
    return 0


def command_cloud_tpu_run(args: argparse.Namespace) -> int:
    from .cloud.tpu import CloudTPUManager

    mgr = CloudTPUManager(
        project_id=args.project,
        zone=args.zone,
        accelerator_type=args.accelerator,
    )
    result = mgr.run_evidence_suite(cases=args.cases, dry_run=args.dry_run)
    if args.output:
        save_json(args.output, result.to_dict())
    _emit(result.to_dict())
    return 0 if result.passed else 1


def command_cloud_tpu_status(args: argparse.Namespace) -> int:
    from .cloud.tpu import CloudTPUManager

    mgr = CloudTPUManager(
        project_id=args.project,
        zone=args.zone,
        accelerator_type=args.accelerator,
    )
    spec = mgr.get_spec()
    _emit(spec.to_dict())
    return 0


def command_cloud_vertex_spec(args: argparse.Namespace) -> int:
    from .cloud.vertex import create_vertex_job_spec

    spec = create_vertex_job_spec(
        display_name=args.display_name,
        accelerator=args.accelerator,
    )
    if args.output:
        save_json(args.output, spec.to_dict())
    _emit(spec.to_dict())
    return 0


def command_cloud_xpk_spec(args: argparse.Namespace) -> int:
    from .cloud.xpk import generate_xpk_workload_spec

    spec = generate_xpk_workload_spec(
        workload_name=args.workload,
        cluster_name=args.cluster,
        device_type=args.device_type,
    )
    _emit({"cli_command": spec.to_cli_command(), "spec": spec.to_dict()})
    return 0


def command_xla_pass_isolate(args: argparse.Namespace) -> int:
    from .xla_passes import isolate_xla_compiler_pass

    case = _load(args.case)
    res = isolate_xla_compiler_pass(case.workload)
    if args.output:
        save_json(args.output, res.to_dict())
    _emit(res.to_dict())
    return 0


def command_bigquery_schema(args: argparse.Namespace) -> int:
    from .bigquery import CAMPAIGN_TABLE_SCHEMA, PROPERTY_TABLE_SCHEMA, ROOFLINE_TABLE_SCHEMA

    table = getattr(args, "table", "campaign").lower()
    if table == "property":
        _emit(PROPERTY_TABLE_SCHEMA)
    elif table == "roofline":
        _emit(ROOFLINE_TABLE_SCHEMA)
    else:
        _emit(CAMPAIGN_TABLE_SCHEMA)
    return 0


def command_bigquery_export(args: argparse.Namespace) -> int:
    from .bigquery import export_to_bigquery, format_campaign_rows

    with open(args.data, encoding="utf-8") as f:
        data = json.load(f)
    rows = format_campaign_rows(data)
    count = export_to_bigquery(rows, table_id=args.table)
    _emit({"exported_rows": count, "table": args.table})
    return 0


def command_kms_sign(args: argparse.Namespace) -> int:
    from .kms import generate_slsa_provenance, sign_kms_attestation

    att = sign_kms_attestation(args.subject, args.key, mock_mode=args.mock)
    if args.slsa:
        digest = att.get("subject_sha256", "")
        att["slsa_provenance"] = generate_slsa_provenance(Path(args.subject).name, digest)
    if args.output:
        save_json(args.output, att)
    _emit(att)
    return 0


def command_kms_verify(args: argparse.Namespace) -> int:
    from .kms import verify_kms_attestation

    with open(args.attestation, encoding="utf-8") as f:
        att = json.load(f)
    valid = verify_kms_attestation(att, args.key)
    _emit({"verified": valid, "key": args.key})
    return 0 if valid else 1


def _parse_hmac_key_hex(raw_hex: str | None) -> bytes | None:
    if raw_hex is None:
        return None
    if not raw_hex or any(ch.isspace() for ch in raw_hex):
        raise ValueError("HMAC key hex must be a non-empty hexadecimal string without whitespace")
    key = bytes.fromhex(raw_hex)
    if not key:
        raise ValueError("HMAC key hex must not be empty")
    return key


def command_receipt_verify(args: argparse.Namespace) -> int:
    try:
        hmac_key = _parse_hmac_key_hex(args.hmac_key_hex)
    except ValueError as exc:
        _emit(
            {
                "status": "rejected",
                "error_code": "invalid_hmac_key_hex",
                "error": str(exc),
            }
        )
        return 2

    try:
        raw = Path(args.receipt).read_bytes()
    except OSError as exc:
        _emit(
            {
                "status": "rejected",
                "error_code": "io_error",
                "error": str(exc),
            }
        )
        return 2

    try:
        receipt = verify_receipt_json(
            raw,
            strict_canonical=not args.non_strict,
            hmac_key=hmac_key,
            require_hmac=(hmac_key is not None),
        )
    except ReceiptVerificationError as exc:
        _emit(
            {
                "status": "rejected",
                "error_code": exc.code,
                "error": str(exc),
            }
        )
        return 2

    _emit(
        {
            "status": "verified",
            "schema_version": receipt.schema_version,
            "pass_count": receipt.pass_count,
            "receipt_sha256": receipt.receipt_sha256,
            "merkle_root": receipt.merkle_root,
            "source_ir_sha256": receipt.source_ir_sha256,
            "target_ir_sha256": receipt.target_ir_sha256,
        }
    )
    return 0


def _parse_kv_params(items: list[str] | None) -> dict[str, str]:
    params: dict[str, str] = {}
    for raw in items or []:
        if "=" not in raw:
            raise ValueError(f"parameter {raw!r} must be formatted as KEY=VALUE")
        key, value = raw.split("=", 1)
        if not key:
            raise ValueError(f"parameter {raw!r} must have a non-empty key")
        params[key] = value
    return params


def _detect_rustc_version() -> str:
    proc = subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(
            "unable to auto-detect rustc version; pass --toolchain-version explicitly"
        )
    return proc.stdout.strip()


def _detect_git_commit_sha() -> str:
    proc = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    sha = proc.stdout.strip().lower()
    if proc.returncode != 0 or len(sha) not in (40, 64):
        raise RuntimeError("unable to auto-detect git commit SHA; pass --git-commit-sha explicitly")
    return sha


def _load_receipt_from_file(path: Path, *, strict_canonical: bool) -> CompilationReceipt:
    raw = path.read_bytes()
    parsed = parse_canonical_json(raw) if strict_canonical else parse_json_strict(raw)
    if isinstance(parsed, dict) and "receipt" in parsed and "schema_version" in parsed:
        nested = parsed["receipt"]
        receipt = verify_receipt_json(to_canonical_json(nested), strict_canonical=True)
        return receipt
    return verify_receipt_json(raw, strict_canonical=strict_canonical)


def command_receipt_bind(args: argparse.Namespace) -> int:
    import hashlib  # noqa: PLC0415

    try:
        hmac_key = _parse_hmac_key_hex(args.hmac_key_hex)
    except ValueError as exc:
        _emit({"status": "rejected", "error_code": "invalid_hmac_key_hex", "error": str(exc)})
        return 2

    try:
        params = _parse_kv_params(args.param)
    except ValueError as exc:
        _emit({"status": "rejected", "error_code": "invalid_parameter", "error": str(exc)})
        return 2

    artifact_path = Path(args.artifact)
    receipt_path = Path(args.receipt)
    try:
        artifact_sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    except OSError as exc:
        _emit({"status": "rejected", "error_code": "io_error", "error": str(exc)})
        return 2

    try:
        receipt = _load_receipt_from_file(
            receipt_path, strict_canonical=not args.non_strict_receipt
        )
    except (OSError, ReceiptVerificationError) as exc:
        code = exc.code if isinstance(exc, ReceiptVerificationError) else "io_error"
        _emit({"status": "rejected", "error_code": code, "error": str(exc)})
        return 2

    try:
        toolchain_version = args.toolchain_version or _detect_rustc_version()
        git_commit_sha = (args.git_commit_sha or _detect_git_commit_sha()).lower()
        manifest = ArtifactBindingManifest.build(
            artifact_name=args.artifact_name or artifact_path.name,
            artifact_sha256=artifact_sha256,
            receipt=receipt,
            toolchain_version=toolchain_version,
            git_commit_sha=git_commit_sha,
            parameters=params,
            hmac_key=hmac_key,
        )
        if args.ed25519_private_key:
            manifest = manifest.sign_ed25519(args.ed25519_private_key)
    except (RuntimeError, ReceiptVerificationError) as exc:
        code = exc.code if isinstance(exc, ReceiptVerificationError) else "binding_metadata_error"
        _emit({"status": "rejected", "error_code": code, "error": str(exc)})
        return 2

    canonical = manifest.to_canonical_json()
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(canonical, encoding="utf-8")

    _emit(
        {
            "status": "bound",
            "schema_version": manifest.schema_version,
            "artifact_name": manifest.artifact_name,
            "artifact_sha256": manifest.artifact_sha256,
            "receipt_sha256": manifest.receipt_sha256,
            "merkle_root": manifest.merkle_root,
            "toolchain_version": manifest.toolchain_version,
            "git_commit_sha": manifest.git_commit_sha,
            "binding_sha256": manifest.binding_sha256,
            "has_hmac": manifest.hmac_sha256_tag is not None,
            "has_ed25519": manifest.ed25519_signature_hex is not None,
            "output": str(args.output) if args.output else None,
        }
    )
    return 0


def command_receipt_verify_binding(args: argparse.Namespace) -> int:
    try:
        hmac_key = _parse_hmac_key_hex(args.hmac_key_hex)
    except ValueError as exc:
        _emit({"status": "rejected", "error_code": "invalid_hmac_key_hex", "error": str(exc)})
        return 2

    try:
        expected_params = _parse_kv_params(args.param) if args.param is not None else None
    except ValueError as exc:
        _emit({"status": "rejected", "error_code": "invalid_parameter", "error": str(exc)})
        return 2

    try:
        raw = Path(args.binding).read_bytes()
    except OSError as exc:
        _emit({"status": "rejected", "error_code": "io_error", "error": str(exc)})
        return 2

    expected_receipt: CompilationReceipt | None = None
    if args.receipt is not None:
        try:
            expected_receipt = _load_receipt_from_file(
                Path(args.receipt), strict_canonical=not args.non_strict
            )
        except (OSError, ReceiptVerificationError) as exc:
            code = exc.code if isinstance(exc, ReceiptVerificationError) else "io_error"
            _emit({"status": "rejected", "error_code": code, "error": str(exc)})
            return 2

    try:
        manifest = verify_artifact_binding_json(
            raw,
            strict_canonical=not args.non_strict,
            expected_artifact_path=args.artifact,
            expected_receipt=expected_receipt,
            expected_toolchain_version=args.toolchain_version,
            expected_git_commit_sha=args.git_commit_sha,
            expected_parameters=expected_params,
            hmac_key=hmac_key,
            require_hmac=(hmac_key is not None),
            expected_ed25519_public_key_hex=args.ed25519_public_key_hex,
            require_ed25519=bool(args.require_ed25519),
        )
    except (OSError, ReceiptVerificationError) as exc:
        code = exc.code if isinstance(exc, ReceiptVerificationError) else "io_error"
        _emit({"status": "rejected", "error_code": code, "error": str(exc)})
        return 2

    _emit(
        {
            "status": "verified",
            "schema_version": manifest.schema_version,
            "artifact_name": manifest.artifact_name,
            "artifact_sha256": manifest.artifact_sha256,
            "receipt_sha256": manifest.receipt_sha256,
            "merkle_root": manifest.merkle_root,
            "toolchain_version": manifest.toolchain_version,
            "git_commit_sha": manifest.git_commit_sha,
            "binding_sha256": manifest.binding_sha256,
            "has_hmac": manifest.hmac_sha256_tag is not None,
            "has_ed25519": manifest.ed25519_signature_hex is not None,
        }
    )
    return 0


def command_compile(args: argparse.Namespace) -> int:
    artifact = _load(args.case)
    try:
        hmac_key = _parse_hmac_key_hex(args.hmac_key_hex)
    except ValueError as exc:
        raise SystemExit(f"invalid --hmac-key-hex: {exc}") from exc

    compiled = compile_workload_with_receipt(
        artifact.workload,
        cache_dir=args.cache_dir,
        hmac_key=hmac_key,
    )
    summary: dict[str, Any] = {
        "workload_sha256": compiled.workload_sha256,
        "cache_key": compiled.cache_key,
        "cache_hit": compiled.cache_hit,
        "engine": compiled.engine,
        "receipt_sha256": compiled.receipt.receipt_sha256,
        "cost_before": compiled.cost_before.to_json_value(),
        "cost_after": compiled.cost_after.to_json_value(),
    }
    if args.output:
        report: dict[str, Any] = {
            "schema_version": COMPILE_SCHEMA_VERSION,
            **summary,
            "source_mlir": compiled.source_mlir,
            "optimized_mlir": compiled.optimized_mlir,
            "receipt": compiled.receipt.to_json_value(),
        }
        save_json(args.output, report)
    _emit(summary)
    return 0


def command_hw_profile(args: argparse.Namespace) -> int:
    from .hardware_profiler import (  # noqa: PLC0415
        HardwareProfileError,
        auto_profile_hardware,
        profile_from_spec_file,
    )

    try:
        if args.spec:
            snapshot = profile_from_spec_file(args.spec, output_path=args.output)
        else:
            snapshot = auto_profile_hardware(
                backend=args.backend,
                device_class=args.device_class,
                epistemic_tier=args.epistemic_tier,
                output_path=args.output,
            )
    except HardwareProfileError as exc:
        _emit({"status": "rejected", "error_code": exc.code, "error": str(exc)})
        return 2
    _emit(snapshot.to_dict())
    return 0


def command_provenance_verify(args: argparse.Namespace) -> int:
    from .provenance_receipt import run_verifier_cli  # noqa: PLC0415

    forwarded: list[str] = ["--receipt", args.receipt]
    if args.hardware_profile:
        forwarded.extend(["--hardware-profile", args.hardware_profile])
    if args.input_ir:
        forwarded.extend(["--input-ir", args.input_ir])
    if args.expected_pubkey_fingerprint:
        forwarded.extend(["--expected-pubkey-fingerprint", args.expected_pubkey_fingerprint])
    if args.expected_tier:
        forwarded.extend(["--expected-tier", args.expected_tier])
    if args.non_strict:
        forwarded.append("--non-strict")
    return run_verifier_cli(forwarded)


def command_rollback_gate(args: argparse.Namespace) -> int:
    from .rollback_gate import run_rollback_gate_cli  # noqa: PLC0415

    forwarded: list[str] = [
        "--baseline",
        args.baseline,
        "--candidate",
        args.candidate,
        "--max-latency-pct",
        str(args.max_latency_pct),
        "--max-memory-pct",
        str(args.max_memory_pct),
        "--max-compile-pct",
        str(args.max_compile_pct),
        "--max-abs-error-delta",
        str(args.max_abs_error_delta),
        "--max-ulp-increase",
        str(args.max_ulp_increase),
    ]
    if args.allow_different_ir:
        forwarded.append("--allow-different-ir")
    if args.require_matching_hardware:
        forwarded.append("--require-matching-hardware")
    if args.expected_pubkey_fingerprint:
        forwarded.extend(["--expected-pubkey-fingerprint", args.expected_pubkey_fingerprint])
    if args.non_strict:
        forwarded.append("--non-strict")
    if args.output_json:
        forwarded.extend(["--output-json", args.output_json])
    if args.output_md:
        forwarded.extend(["--output-md", args.output_md])
    return run_rollback_gate_cli(forwarded)


def command_verdict_review(args: argparse.Namespace) -> int:
    from .verdict_reviewer import run_verdict_cli  # noqa: PLC0415

    forwarded: list[str] = ["--reviewer-model", args.reviewer_model]
    if args.hardware_profile:
        forwarded.extend(["--hardware-profile", args.hardware_profile])
    if args.candidate_receipt:
        forwarded.extend(["--candidate-receipt", args.candidate_receipt])
    if args.rollback_gate:
        forwarded.extend(["--rollback-gate", args.rollback_gate])
    for src in args.source_file or []:
        forwarded.extend(["--source-file", src])
    if args.author_model:
        forwarded.extend(["--author-model", args.author_model])
    if args.fail_on_warn:
        forwarded.append("--fail-on-warn")
    if args.output:
        forwarded.extend(["--output", args.output])
    return run_verdict_cli(forwarded)


def _tiered_epilog(
    root: argparse.ArgumentParser,
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    tiers: tuple[tuple[str, tuple[str, ...]], ...],
) -> str:
    """Render the top-level command list grouped into Core / Advanced / Cloud tiers."""
    helps = {action.dest: action.help or "" for action in commands._choices_actions}
    width = max(len(name) for _, names in tiers for name in names) + 2
    sections = []
    for title, names in tiers:
        rows = [f"  {name.ljust(width)}{helps.get(name, '')}" for name in names]
        sections.append(f"{title} commands:\n" + "\n".join(rows))
    # The tiered epilog replaces argparse's flat, unordered subcommand listing.
    commands._choices_actions = []
    commands.help = "one of the commands listed below"
    return "\n\n".join(sections) + f"\n\nRun '{root.prog} <command> --help' for command options."


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="xlaxiom",
        description=(
            "Universal numerical verification, model diffing, and differential testing "
            "for AI systems."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    root.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = root.add_subparsers(
        dest="command", required=True, metavar="<command>", title="commands"
    )
    from .commands import advanced, cloud, core  # noqa: PLC0415

    core.register(commands)
    advanced.register(commands)
    cloud.register(commands)
    root.epilog = _tiered_epilog(
        root,
        commands,
        (
            ("Core", core.COMMANDS),
            ("Advanced", advanced.COMMANDS),
            ("Cloud & Hardware", cloud.COMMANDS),
        ),
    )
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    x64_exit_code = _reexec_x64_if_requested(args, argv)
    if x64_exit_code is not None:
        return x64_exit_code
    return int(args.func(args))


if __name__ == "__main__":
    # ``python -m xlaxiom.cli`` must behave exactly like ``python -m xlaxiom``. Without
    # this guard the module imports and exits 0 without doing anything, which looks like
    # success and silently produces no evidence.
    raise SystemExit(main())
