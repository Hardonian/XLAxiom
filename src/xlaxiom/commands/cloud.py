# SPDX-License-Identifier: Apache-2.0
"""Cloud & hardware commands: GPU, Colab, Cloud TPU/Vertex, OpenXLA, BigQuery, KMS.

Parser registration only; handlers live in :mod:`xlaxiom.cli` so that
``xlaxiom.cli.<name>`` remains the single patchable location.
"""

from __future__ import annotations

import argparse

COMMANDS: tuple[str, ...] = ("gpu", "colab", "cloud", "xla", "bigquery", "kms")


def register(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # Resolved at call time (inside parser()) to avoid an import cycle and to keep
    # the original late-binding semantics for patched handlers.
    from ..cli import (  # noqa: PLC0415
        command_bigquery_export,
        command_bigquery_schema,
        command_cloud_tpu_run,
        command_cloud_tpu_status,
        command_cloud_vertex_spec,
        command_cloud_xpk_spec,
        command_colab,
        command_gpu_campaign,
        command_gpu_doctor,
        command_gpu_epyc,
        command_gpu_historical,
        command_gpu_validate,
        command_kms_sign,
        command_kms_verify,
        command_xla_pass_isolate,
    )

    gpu_parser = commands.add_parser(
        "gpu", help="real CUDA hardware validation and bounded GPU campaigns"
    )
    gpu_commands = gpu_parser.add_subparsers(dest="gpu_command", required=True)
    gpu_doctor_parser = gpu_commands.add_parser(
        "doctor", help="report driver and runtime CUDA capability"
    )
    gpu_doctor_parser.set_defaults(func=command_gpu_doctor)
    gpu_validate_parser = gpu_commands.add_parser(
        "validate", help="run bounded probes on every visible GPU"
    )
    gpu_validate_parser.add_argument("--output", help="JSON evidence path")
    gpu_validate_parser.add_argument("--report", help="Markdown report path")
    gpu_validate_parser.add_argument(
        "--allow-busy",
        action="store_true",
        help=(
            "explicit operator override: probe a device that holds an external "
            "workload, only when ample free VRAM and idle utilization are present"
        ),
    )
    gpu_validate_parser.set_defaults(func=command_gpu_validate)
    gpu_campaign_parser = gpu_commands.add_parser(
        "campaign", help="run a small bounded CPU-versus-GPU campaign"
    )
    gpu_campaign_parser.add_argument("--cases", type=int, default=4)
    gpu_campaign_parser.add_argument("--seed", type=int, default=0)
    gpu_campaign_parser.add_argument("--measurements", type=int, default=5)
    gpu_campaign_parser.add_argument(
        "--device", type=int, default=None, help="index into the devices that passed"
    )
    gpu_campaign_parser.add_argument("--output", help="JSON evidence path")
    gpu_campaign_parser.add_argument("--allow-busy", action="store_true")
    gpu_campaign_parser.add_argument("--shard-index", type=int, default=0)
    gpu_campaign_parser.add_argument("--shard-count", type=int, default=1)
    gpu_campaign_parser.add_argument("--ledger", help="checksummed resumable GPU shard ledger")
    gpu_campaign_parser.add_argument(
        "--resume", action="store_true", help="reuse an exact completed ledger shard"
    )
    gpu_campaign_parser.set_defaults(func=command_gpu_campaign)
    gpu_historical_parser = gpu_commands.add_parser(
        "historical", help="replay JAX #40634 large-float32 gradients on the GPU"
    )
    gpu_historical_parser.add_argument("--output", help="JSON evidence path")
    gpu_historical_parser.add_argument("--allow-busy", action="store_true")
    gpu_historical_parser.set_defaults(func=command_gpu_historical)

    gpu_epyc_parser = gpu_commands.add_parser(
        "epyc", help="show EPYC routing decision for a task/model"
    )
    gpu_epyc_parser.add_argument(
        "--task",
        default="default",
        choices=("interactive", "batch", "vision", "tensorrt", "comfyui", "default"),
        help="task category for routing",
    )
    gpu_epyc_parser.add_argument("--model", default="", help="model name for routing")
    gpu_epyc_parser.add_argument("--context", type=int, default=4096, help="context length")
    gpu_epyc_parser.add_argument("--parallel", type=int, default=1, help="parallel requests")
    gpu_epyc_parser.set_defaults(func=command_gpu_epyc)

    colab_parser = commands.add_parser(
        "colab", help="generate interactive Google Colab reproduction notebook"
    )
    colab_parser.add_argument("--case", required=True, help="case artifact path")
    colab_parser.add_argument("--output", help="output notebook .ipynb path")
    colab_parser.add_argument(
        "--accelerator", default="TPU", choices=["TPU", "GPU", "CPU"], help="target accelerator"
    )
    colab_parser.set_defaults(func=command_colab)

    cloud_parser = commands.add_parser(
        "cloud", help="Google Cloud Platform (GCP) and accelerator orchestration"
    )
    cloud_commands = cloud_parser.add_subparsers(dest="cloud_command", required=True)

    tpu_run = cloud_commands.add_parser("tpu-run", help="run evidence campaign on Cloud TPU")
    tpu_run.add_argument("--project", default="xlaxiom-eval", help="GCP project ID")
    tpu_run.add_argument("--zone", default="us-south1-a", help="GCP zone")
    tpu_run.add_argument(
        "--accelerator", default="v5litepod-4", help="TPU accelerator type (v4, v5e, v5p, v6e)"
    )
    tpu_run.add_argument("--cases", type=int, default=50, help="number of campaign cases")
    tpu_run.add_argument(
        "--dry-run", action="store_true", help="perform dry run without allocating cloud resources"
    )
    tpu_run.add_argument("--output", help="output manifest path")
    tpu_run.set_defaults(func=command_cloud_tpu_run)

    tpu_status = cloud_commands.add_parser(
        "tpu-status", help="show TPU generation specifications and mesh topology"
    )
    tpu_status.add_argument("--project", default="xlaxiom-eval", help="GCP project ID")
    tpu_status.add_argument("--zone", default="us-south1-a", help="GCP zone")
    tpu_status.add_argument("--accelerator", default="v5litepod-4", help="TPU accelerator type")
    tpu_status.set_defaults(func=command_cloud_tpu_status)

    vertex_spec = cloud_commands.add_parser(
        "vertex-spec", help="generate Vertex AI Custom Job specification"
    )
    vertex_spec.add_argument(
        "--display-name", default="xlaxiom-compiler-audit", help="Vertex job display name"
    )
    vertex_spec.add_argument("--accelerator", default="TPU_V5E", help="Vertex accelerator type")
    vertex_spec.add_argument("--output", help="output spec JSON path")
    vertex_spec.set_defaults(func=command_cloud_vertex_spec)

    xpk_spec = cloud_commands.add_parser(
        "xpk-spec", help="generate GKE Accelerated Processing Kit (xpk) workload command"
    )
    xpk_spec.add_argument("--workload", default="xlaxiom-tpu-eval", help="workload name")
    xpk_spec.add_argument("--cluster", default="tpu-cluster-v5e", help="GKE cluster name")
    xpk_spec.add_argument("--device-type", default="v5litepod-4", help="device type")
    xpk_spec.set_defaults(func=command_cloud_xpk_spec)

    xla_parser = commands.add_parser("xla", help="OpenXLA compiler pass isolation and analysis")
    xla_commands = xla_parser.add_subparsers(dest="xla_command", required=True)

    xla_isolate = xla_commands.add_parser(
        "pass-isolate", help="isolate divergent XLA compiler optimization pass"
    )
    xla_isolate.add_argument("--case", required=True, help="case artifact path")
    xla_isolate.add_argument("--output", help="output result JSON path")
    xla_isolate.set_defaults(func=command_xla_pass_isolate)

    bigquery_parser = commands.add_parser(
        "bigquery", help="Google BigQuery schema and telemetry export"
    )
    bigquery_commands = bigquery_parser.add_subparsers(dest="bigquery_command", required=True)

    bq_schema = bigquery_commands.add_parser("schema", help="emit BigQuery table schema")
    bq_schema.add_argument(
        "--table",
        default="campaign",
        choices=["campaign", "property", "roofline"],
        help="table type",
    )
    bq_schema.set_defaults(func=command_bigquery_schema)

    bq_export = bigquery_commands.add_parser(
        "export", help="export campaign ledger to BigQuery format"
    )
    bq_export.add_argument("--data", required=True, help="campaign ledger JSON path")
    bq_export.add_argument(
        "--table", default="project.dataset.xlaxiom_campaigns", help="BigQuery table ID"
    )
    bq_export.set_defaults(func=command_bigquery_export)

    kms_parser = commands.add_parser(
        "kms", help="Google Cloud KMS asymmetric attestation and SLSA provenance"
    )
    kms_commands = kms_parser.add_subparsers(dest="kms_command", required=True)

    kms_sign = kms_commands.add_parser("sign", help="sign evidence artifact using Google Cloud KMS")
    kms_sign.add_argument("--subject", required=True, help="subject file to sign")
    kms_sign.add_argument("--key", required=True, help="KMS crypto key resource name")
    kms_sign.add_argument(
        "--slsa", action="store_true", help="attach in-toto SLSA v1.0 provenance statement"
    )
    kms_sign.add_argument(
        "--mock", action="store_true", help="use deterministic simulation for testing"
    )
    kms_sign.add_argument("--output", help="output attestation JSON path")
    kms_sign.set_defaults(func=command_kms_sign)

    kms_verify = kms_commands.add_parser("verify", help="verify Google Cloud KMS attestation")
    kms_verify.add_argument("--attestation", required=True, help="attestation JSON file path")
    kms_verify.add_argument("--key", required=True, help="expected KMS crypto key name")
    kms_verify.set_defaults(func=command_kms_verify)
