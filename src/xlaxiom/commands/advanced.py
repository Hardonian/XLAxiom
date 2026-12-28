# SPDX-License-Identifier: Apache-2.0
"""Advanced commands: metamorphic, property, corpus, matrix and research tooling.

Parser registration only; handlers live in :mod:`xlaxiom.cli` so that
``xlaxiom.cli.<name>`` remains the single patchable location.
"""

from __future__ import annotations

import argparse

COMMANDS: tuple[str, ...] = (
    "bisect",
    "attest",
    "environment",
    "runtime",
    "cache",
    "stability",
    "readiness",
    "efficiency",
    "historical",
    "historical-study",
    "historical-matrix",
    "gradient",
    "gradient-campaign",
    "gradient-compare",
    "campaign",
    "property",
    "relation",
    "matrix",
    "bundle",
    "corpus",
    "receipt",
    "compile",
    "hw-profile",
    "provenance-verify",
    "rollback-gate",
    "verdict-review",
)


def register(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    # Resolved at call time (inside parser()) to avoid an import cycle and to keep
    # the original late-binding semantics for patched handlers.
    from ..cli import (  # noqa: PLC0415
        CAMPAIGN_PROFILES,
        PROPERTY_BACKENDS,
        RUNTIME_PROFILES,
        command_attest_sign,
        command_attest_verify,
        command_bisect,
        command_bundle_create,
        command_bundle_run,
        command_bundle_validate,
        command_cache,
        command_campaign,
        command_compile,
        command_corpus_build,
        command_corpus_metamorphic,
        command_corpus_validate,
        command_efficiency,
        command_environment_capture,
        command_environment_compare,
        command_gradient,
        command_gradient_campaign,
        command_gradient_compare,
        command_historical,
        command_historical_matrix,
        command_historical_study,
        command_hw_profile,
        command_matrix_doctor,
        command_matrix_relation,
        command_matrix_run,
        command_property_campaign,
        command_property_compare,
        command_property_coverage,
        command_property_list,
        command_property_run,
        command_property_sharpness,
        command_provenance_verify,
        command_readiness,
        command_receipt_bind,
        command_receipt_verify,
        command_receipt_verify_binding,
        command_relation_create,
        command_relation_minimize,
        command_relation_report,
        command_relation_reproduce,
        command_relation_run,
        command_rollback_gate,
        command_runtime_compare,
        command_runtime_list,
        command_stability,
        command_verdict_review,
        curated_properties,
    )

    bisect_parser = commands.add_parser(
        "bisect", help="pinpoint compiler regression version via binary search"
    )
    bisect_parser.add_argument("--case", required=True, help="path to failing case JSON")
    bisect_parser.add_argument(
        "--versions", required=True, help="comma-separated list of versions to search"
    )
    bisect_parser.add_argument(
        "--timeout-s", type=float, default=90.0, help="per-version timeout in seconds"
    )
    bisect_parser.add_argument("--output", help="optional output path for bisect results JSON")
    bisect_parser.set_defaults(func=command_bisect)

    attest_parser = commands.add_parser(
        "attest", help="create detached signatures with a maintainer-supplied private key"
    )
    attest_commands = attest_parser.add_subparsers(dest="attest_command", required=True)
    attest_sign = attest_commands.add_parser("sign", help="sign a release evidence file")
    attest_sign.add_argument("--subject", required=True)
    attest_sign.add_argument("--private-key", required=True)
    attest_sign.add_argument("--output", required=True)
    attest_sign.set_defaults(func=command_attest_sign)
    attest_verify = attest_commands.add_parser("verify", help="verify a detached release signature")
    attest_verify.add_argument("--attestation", required=True)
    attest_verify.add_argument("--subject", required=True)
    attest_verify.add_argument("--public-key", required=True)
    attest_verify.set_defaults(func=command_attest_verify)
    environment_parser = commands.add_parser(
        "environment", help="capture or compare redacted independent-host evidence"
    )
    environment_commands = environment_parser.add_subparsers(
        dest="environment_command", required=True
    )
    environment_capture = environment_commands.add_parser("capture", help="capture this host")
    environment_capture.add_argument(
        "--label", required=True, help="operator-supplied non-secret label"
    )
    environment_capture.add_argument("--output", required=True)
    environment_capture.set_defaults(func=command_environment_capture)
    environment_compare = environment_commands.add_parser(
        "compare", help="assess whether two records establish independent hosts"
    )
    environment_compare.add_argument("--primary", required=True)
    environment_compare.add_argument("--secondary", required=True)
    environment_compare.add_argument("--output")
    environment_compare.set_defaults(func=command_environment_compare)
    runtime_parser = commands.add_parser(
        "runtime", help="run isolated CPU thread/runtime profile comparisons"
    )
    runtime_commands = runtime_parser.add_subparsers(dest="runtime_command", required=True)
    runtime_list = runtime_commands.add_parser("list", help="list reviewed runtime profiles")
    runtime_list.set_defaults(func=command_runtime_list)
    runtime_compare = runtime_commands.add_parser(
        "compare", help="run a fresh child comparison under one profile"
    )
    runtime_compare.add_argument("--case", required=True)
    runtime_compare.add_argument("--profile", choices=tuple(RUNTIME_PROFILES), required=True)
    runtime_compare.add_argument("--mode", choices=("jax-eager", "jax-jit", "jax-eager-vs-jit"))
    runtime_compare.add_argument("--output")
    runtime_compare.set_defaults(func=command_runtime_compare)
    cache_parser = commands.add_parser(
        "cache", help="assess bounded cold/warm compilation evidence conservatively"
    )
    cache_parser.add_argument("--cold", required=True, help="first compilation JSON record")
    cache_parser.add_argument("--warm", required=True, help="second compilation JSON record")
    cache_parser.add_argument("--max-relative-warm-compile", type=float, default=0.1)
    cache_parser.add_argument("--output")
    cache_parser.set_defaults(func=command_cache)

    stability_parser = commands.add_parser(
        "stability", help="repeat one backend and detect output nondeterminism"
    )
    stability_parser.add_argument("--case", required=True)
    stability_parser.add_argument(
        "--backend", choices=("numpy", "jax-eager", "jax-jit"), default="jax-jit"
    )
    stability_parser.add_argument("--runs", type=int, default=3)
    stability_parser.add_argument("--output")
    stability_parser.set_defaults(func=command_stability)
    readiness_parser = commands.add_parser(
        "readiness", help="assess evidence needed before a human files an upstream issue"
    )
    readiness_parser.add_argument("--case", required=True)
    readiness_parser.add_argument(
        "--reproduction-evidence",
        action="append",
        help="checksummed JSON from `xlaxiom reproduce --output`; repeat for each host",
    )
    readiness_parser.add_argument(
        "--environment-evidence",
        action="append",
        help="validated host-environment JSON bound by a reproduction record; repeat as needed",
    )
    readiness_parser.add_argument(
        "--strict",
        action="store_true",
        help="exit nonzero until every readiness check passes",
    )
    readiness_parser.add_argument(
        "--preflight",
        action="store_true",
        help="run automated pre-flight audit",
    )
    readiness_parser.add_argument("--markdown", help="optional issue markdown draft path")
    readiness_parser.add_argument("--output", help="output JSON path")
    readiness_parser.set_defaults(func=command_readiness)

    efficiency_parser = commands.add_parser(
        "efficiency", help="analyze FLOPs, memory traffic, and roofline intensity"
    )
    efficiency_parser.add_argument("--case", required=True, help="case artifact JSON path")
    efficiency_parser.add_argument(
        "--hardware",
        default="nvidia-v100",
        help=(
            "hardware target profile (nvidia-v100, nvidia-a100, nvidia-h100, "
            "google-tpu-v5e, cpu-avx512)"
        ),
    )

    efficiency_parser.add_argument(
        "--empirical",
        action="store_true",
        help="measure live execution latency and calculate achieved empirical roofline metrics",
    )
    efficiency_parser.add_argument("--output", help="output JSON path")
    efficiency_parser.set_defaults(func=command_efficiency)

    historical_parser = commands.add_parser(
        "historical", help="replay trusted adapters for documented historical regressions"
    )
    historical_parser.set_defaults(func=command_historical)
    historical_study = commands.add_parser(
        "historical-study", help="run per-operation #40634 study"
    )
    historical_study.add_argument("--output")
    historical_study.set_defaults(func=command_historical_study)
    historical_matrix = commands.add_parser(
        "historical-matrix", help="run #40634 study in isolated versions"
    )
    historical_matrix.add_argument("--version", action="append", required=True)
    historical_matrix.add_argument("--output", required=True)
    historical_matrix.set_defaults(func=command_historical_matrix)
    gradient_parser = commands.add_parser(
        "gradient", help="run a bounded declarative analytic-gradient case"
    )
    gradient_parser.add_argument("--seed", type=int, default=0)
    gradient_parser.add_argument(
        "--higher-order",
        action="store_true",
        help="evaluate higher-order autodiff (HVP) against analytic Hessian",
    )
    gradient_parser.add_argument(
        "--audit-invariants",
        action="store_true",
        help="audit Clairaut symmetry, linearity, and Taylor consistency of higher-order autodiff",
    )
    gradient_parser.add_argument("--output", help="output JSON path")
    gradient_parser.set_defaults(func=command_gradient)

    gradient_campaign = commands.add_parser(
        "gradient-campaign", help="run bounded analytic-gradient research cases"
    )
    gradient_campaign.add_argument("--cases", type=int, default=20)
    gradient_campaign.add_argument("--seed", type=int, default=0)
    gradient_campaign.add_argument("--output")
    gradient_campaign.set_defaults(func=command_gradient_campaign)
    gradient_compare = commands.add_parser(
        "gradient-compare", help="compare two gradient-campaign evidence artifacts"
    )
    gradient_compare.add_argument("--baseline", required=True)
    gradient_compare.add_argument("--comparison", required=True)
    gradient_compare.add_argument("--output")
    gradient_compare.set_defaults(func=command_gradient_compare)
    campaign_parser = commands.add_parser(
        "campaign", help="run a bounded trusted CPU NumPy/JAX differential campaign"
    )
    campaign_parser.add_argument("--profile", choices=tuple(CAMPAIGN_PROFILES), default="standard")
    campaign_parser.add_argument("--cases", type=int)
    campaign_parser.add_argument("--seed", type=int)
    campaign_parser.add_argument("--max-duration-s", type=float)
    campaign_parser.add_argument("--output")
    campaign_parser.add_argument(
        "--isolate",
        action="store_true",
        help=(
            "run each case in a spawned child under a hard timeout, so a hung kernel or "
            "an out-of-memory failure contains one case instead of the whole campaign"
        ),
    )
    campaign_parser.add_argument(
        "--case-timeout-s", type=float, help="per-case timeout with --isolate"
    )
    campaign_parser.add_argument(
        "--case-memory-mb",
        type=int,
        help="per-case resident-memory limit with --isolate (16–65536 MiB)",
    )
    campaign_parser.set_defaults(func=command_campaign)
    property_parser = commands.add_parser(
        "property", help="inspect or run reviewed declarative metamorphic properties"
    )
    property_commands = property_parser.add_subparsers(dest="property_command", required=True)
    property_list = property_commands.add_parser("list", help="list the curated property corpus")
    property_list.set_defaults(func=command_property_list)
    property_run = property_commands.add_parser(
        "run", help="run all or selected curated metamorphic properties"
    )
    property_run.add_argument(
        "--property",
        action="append",
        choices=tuple(
            property_definition.identifier for property_definition in curated_properties()
        ),
        help="property identifier; repeat to select more than one (default: all)",
    )
    property_run.add_argument("--seed", type=int, default=0)
    property_run.add_argument("--backend", choices=PROPERTY_BACKENDS, default="jax-jit")
    property_run.add_argument("--rtol", type=float, help="explicit property relative tolerance")
    property_run.add_argument("--atol", type=float, help="explicit property absolute tolerance")
    property_run.add_argument("--x64", action="store_true", help="run in a clean JAX x64 process")
    property_run.add_argument("--output", help="JSON evidence path")
    property_run.set_defaults(func=command_property_run)
    property_campaign = property_commands.add_parser(
        "campaign", help="run deterministic property shards across a bounded seed range"
    )
    property_campaign.add_argument("--cases", type=int, default=20)
    property_campaign.add_argument("--seed", type=int, default=0)
    property_campaign.add_argument(
        "--property",
        action="append",
        choices=tuple(
            property_definition.identifier for property_definition in curated_properties()
        ),
        help="property identifier; repeat to select more than one (default: all)",
    )
    property_campaign.add_argument(
        "--x64", action="store_true", help="run in a clean JAX x64 process"
    )
    property_campaign.add_argument("--backend", choices=PROPERTY_BACKENDS, default="jax-jit")
    property_campaign.add_argument(
        "--rtol", type=float, help="explicit property relative tolerance"
    )
    property_campaign.add_argument(
        "--atol", type=float, help="explicit property absolute tolerance"
    )
    property_campaign.add_argument("--output", help="JSON evidence path")
    property_campaign.set_defaults(func=command_property_campaign)
    property_compare = property_commands.add_parser(
        "compare", help="compare identical property workloads across two backends"
    )
    property_compare.add_argument("--baseline", required=True)
    property_compare.add_argument("--comparison", required=True)
    property_compare.add_argument("--output", help="JSON comparison evidence path")
    property_compare.set_defaults(func=command_property_compare)
    property_coverage_parser = property_commands.add_parser(
        "coverage", help="report reviewed operations, dtypes, ranks, and edge-value coverage"
    )
    property_coverage_parser.add_argument("--seed", type=int, default=0)
    property_coverage_parser.add_argument("--output", help="JSON evidence path")
    property_coverage_parser.set_defaults(func=command_property_coverage)
    property_sharpness_parser = property_commands.add_parser(
        "sharpness", help="evaluate mutant kill rate and fault-detection power of a property"
    )
    property_sharpness_parser.add_argument(
        "--property",
        required=True,
        choices=tuple(
            property_definition.identifier for property_definition in curated_properties()
        ),
    )
    property_sharpness_parser.add_argument("--seed", type=int, default=42)
    property_sharpness_parser.add_argument("--backend", default="numpy")
    property_sharpness_parser.add_argument("--output", help="JSON evidence path")
    property_sharpness_parser.set_defaults(func=command_property_sharpness)
    relation_parser = commands.add_parser(
        "relation", help="create, minimize, reproduce, and report relational case artifacts"
    )
    relation_commands = relation_parser.add_subparsers(dest="relation_command", required=True)
    relation_create = relation_commands.add_parser(
        "create", help="materialize a curated property as a portable relational artifact"
    )
    relation_create.add_argument(
        "--property",
        required=True,
        choices=tuple(
            property_definition.identifier for property_definition in curated_properties()
        ),
    )
    relation_create.add_argument("--seed", type=int, default=0)
    relation_create.add_argument(
        "--backend", choices=("numpy", "jax-eager", "jax-jit"), default="jax-jit"
    )
    relation_create.add_argument("--output", required=True)
    relation_create.set_defaults(func=command_relation_create)
    relation_run = relation_commands.add_parser("run", help="execute a relational artifact")
    relation_run.add_argument("--case", required=True)
    relation_run.add_argument("--output")
    relation_run.set_defaults(func=command_relation_run)
    relation_minimize = relation_commands.add_parser(
        "minimize", help="failure-preserving minimization of both relation sides"
    )
    relation_minimize.add_argument("--case", required=True)
    relation_minimize.add_argument("--output", required=True)
    relation_minimize.add_argument("--max-evaluations", type=int, default=64)
    relation_minimize.set_defaults(func=command_relation_minimize)
    relation_reproduce = relation_commands.add_parser(
        "reproduce", help="reexecute a relational artifact in fresh processes"
    )
    relation_reproduce.add_argument("--case", required=True)
    relation_reproduce.add_argument("--attempts", type=int, default=2)
    relation_reproduce.add_argument("--timeout-s", type=float, default=60.0)
    relation_reproduce.set_defaults(func=command_relation_reproduce)
    relation_report = relation_commands.add_parser(
        "report", help="write JSON and Markdown evidence for a relational artifact"
    )
    relation_report.add_argument("--case", required=True)
    relation_report.add_argument("--output", required=True)
    relation_report.set_defaults(func=command_relation_report)
    matrix_parser = commands.add_parser("matrix", help="run isolated JAX version matrices")
    matrix_commands = matrix_parser.add_subparsers(dest="matrix_command", required=True)
    matrix_run = matrix_commands.add_parser("run")
    matrix_run.add_argument("--config", required=True)
    matrix_run.add_argument("--case", required=True)
    matrix_run.add_argument("--output", required=True)
    matrix_run.set_defaults(func=command_matrix_run)

    matrix_relation = matrix_commands.add_parser("relation")
    matrix_relation.add_argument("--config", required=True)
    matrix_relation.add_argument("--case", required=True)
    matrix_relation.add_argument("--output", required=True)
    matrix_relation.set_defaults(func=command_matrix_relation)
    matrix_doctor = matrix_commands.add_parser("doctor")
    matrix_doctor.set_defaults(func=command_matrix_doctor)
    bundle_parser = commands.add_parser("bundle", help="create and validate portable case bundles")
    bundle_commands = bundle_parser.add_subparsers(dest="bundle_command", required=True)
    bundle_create = bundle_commands.add_parser("create")
    bundle_create.add_argument("--case", action="append", required=True)
    bundle_create.add_argument("--output", required=True)
    bundle_create.set_defaults(func=command_bundle_create)
    bundle_validate = bundle_commands.add_parser("validate")
    bundle_validate.add_argument("--bundle", required=True)
    bundle_validate.set_defaults(func=command_bundle_validate)
    bundle_run = bundle_commands.add_parser("run")
    bundle_run.add_argument("--bundle", required=True)
    bundle_run.add_argument("--output", required=True)
    bundle_run.set_defaults(func=command_bundle_run)
    corpus_parser = commands.add_parser(
        "corpus", help="build and validate the curated reproducible corpus"
    )
    corpus_commands = corpus_parser.add_subparsers(dest="corpus_command", required=True)
    corpus_build = corpus_commands.add_parser("build", help="build the curated corpus")
    corpus_build.add_argument("--cases", type=int, default=8)
    corpus_build.add_argument("--seed", type=int, default=0)
    corpus_build.add_argument("--reproductions", type=int, default=2)
    corpus_build.add_argument("--minimize-evaluations", type=int, default=64)
    corpus_build.add_argument("--backend", choices=PROPERTY_BACKENDS, default="jax-jit")
    corpus_build.add_argument("--x64", action="store_true", help="enable JAX x64 before execution")
    corpus_build.add_argument("--output", default="corpus/findings.json")
    corpus_build.set_defaults(func=command_corpus_build)
    corpus_validate = corpus_commands.add_parser("validate", help="validate a corpus document")
    corpus_validate.add_argument("--corpus", required=True)
    corpus_validate.set_defaults(func=command_corpus_validate)
    corpus_metamorphic = corpus_commands.add_parser(
        "metamorphic", help="check every registered metamorphic property"
    )
    corpus_metamorphic.add_argument("--seed", type=int, default=0)
    corpus_metamorphic.add_argument("--backend", choices=PROPERTY_BACKENDS, default="jax-jit")
    corpus_metamorphic.add_argument(
        "--x64", action="store_true", help="enable JAX x64 before execution"
    )
    corpus_metamorphic.add_argument("--output")
    corpus_metamorphic.set_defaults(func=command_corpus_metamorphic)

    receipt_parser = commands.add_parser(
        "receipt",
        help="verify compilation receipts and bind/verify artifact-binding manifests",
    )
    receipt_commands = receipt_parser.add_subparsers(dest="receipt_command", required=True)
    receipt_verify = receipt_commands.add_parser(
        "verify", help="cryptographically verify a serialized compilation receipt"
    )
    receipt_verify.add_argument("--receipt", required=True, help="path to receipt JSON file")
    receipt_verify.add_argument(
        "--hmac-key-hex",
        default=None,
        help="optional hex-encoded HMAC-SHA256 key; requires and verifies hmac_sha256_tag",
    )
    receipt_verify.add_argument(
        "--non-strict",
        action="store_true",
        help="allow non-canonical JSON whitespace or key order while keeping strict checks",
    )
    receipt_verify.set_defaults(func=command_receipt_verify)

    receipt_bind = receipt_commands.add_parser(
        "bind",
        help="emit a deterministic xlaxiom.artifact-binding.v1 manifest for a built artifact",
    )
    receipt_bind.add_argument("--artifact", required=True, help="path to built artifact file")
    receipt_bind.add_argument(
        "--artifact-name",
        default=None,
        help="logical artifact name (defaults to artifact basename)",
    )
    receipt_bind.add_argument(
        "--receipt",
        required=True,
        help="path to xlaxiom.receipt.v1 JSON file (or compile report JSON containing 'receipt')",
    )
    receipt_bind.add_argument(
        "--non-strict-receipt",
        action="store_true",
        help="allow non-canonical whitespace when reading the input receipt file",
    )
    receipt_bind.add_argument(
        "--toolchain-version",
        default=None,
        help="exact rustc/toolchain version string (defaults to `rustc --version`)",
    )
    receipt_bind.add_argument(
        "--git-commit-sha",
        default=None,
        help="lowercase 40/64-hex git commit SHA (defaults to `git rev-parse HEAD`)",
    )
    receipt_bind.add_argument(
        "--param",
        action="append",
        default=[],
        help="canonicalized build/verification parameter as KEY=VALUE (repeatable)",
    )
    receipt_bind.add_argument(
        "--hmac-key-hex",
        default=None,
        help="optional hex-encoded HMAC-SHA256 key to seal hmac_sha256_tag",
    )
    receipt_bind.add_argument(
        "--ed25519-private-key",
        default=None,
        help="optional PEM private key path for OpenSSL detached Ed25519 signing",
    )
    receipt_bind.add_argument(
        "--output",
        default=None,
        help="optional output path for canonical xlaxiom.artifact-binding.v1 JSON",
    )
    receipt_bind.set_defaults(func=command_receipt_bind)

    receipt_verify_binding = receipt_commands.add_parser(
        "verify-binding",
        help="fail-closed verify an xlaxiom.artifact-binding.v1 manifest",
    )
    receipt_verify_binding.add_argument(
        "--binding", required=True, help="path to artifact-binding manifest JSON file"
    )
    receipt_verify_binding.add_argument(
        "--artifact",
        default=None,
        help="optional built artifact path whose SHA-256 must match artifact_sha256",
    )
    receipt_verify_binding.add_argument(
        "--receipt",
        default=None,
        help="optional compilation receipt JSON path to verify and cross-check",
    )
    receipt_verify_binding.add_argument(
        "--toolchain-version",
        default=None,
        help="optional expected exact toolchain_version string",
    )
    receipt_verify_binding.add_argument(
        "--git-commit-sha",
        default=None,
        help="optional expected exact lowercase git_commit_sha",
    )
    receipt_verify_binding.add_argument(
        "--param",
        action="append",
        default=None,
        help="expected canonicalized KEY=VALUE parameter (repeatable; checks exact map equality)",
    )
    receipt_verify_binding.add_argument(
        "--hmac-key-hex",
        default=None,
        help="optional hex-encoded HMAC-SHA256 key; requires and verifies hmac_sha256_tag",
    )
    receipt_verify_binding.add_argument(
        "--ed25519-public-key-hex",
        default=None,
        help="optional expected 64-hex raw Ed25519 public key",
    )
    receipt_verify_binding.add_argument(
        "--require-ed25519",
        action="store_true",
        help="require a valid Ed25519 signature over the binding digest",
    )
    receipt_verify_binding.add_argument(
        "--non-strict",
        action="store_true",
        help="allow non-canonical JSON whitespace or key order while keeping strict checks",
    )
    receipt_verify_binding.set_defaults(func=command_receipt_verify_binding)

    compile_parser = commands.add_parser(
        "compile", help="compile a declarative case with proof-carrying receipt and cache"
    )
    compile_parser.add_argument("--case", required=True, help="case artifact JSON path")
    compile_parser.add_argument(
        "--cache-dir", default=None, help="optional incremental receipt cache directory"
    )
    compile_parser.add_argument(
        "--hmac-key-hex",
        default=None,
        help="optional hex-encoded HMAC-SHA256 key to seal and verify the receipt",
    )
    compile_parser.add_argument(
        "--output", default=None, help="optional JSON compilation report path"
    )
    compile_parser.set_defaults(func=command_compile)

    hw_profile_parser = commands.add_parser(
        "hw-profile",
        help="emit a deterministic, fail-closed hardware-ceiling auto-profiler snapshot",
    )
    hw_profile_parser.add_argument(
        "--spec", default=None, help="JSON hardware capability specification file"
    )
    hw_profile_parser.add_argument("--backend", default=None, help="target backend identifier")
    hw_profile_parser.add_argument(
        "--device-class", default=None, help="sanitized device architecture class"
    )
    hw_profile_parser.add_argument(
        "--epistemic-tier",
        choices=("T1_HOST_MOCK", "T2_SIMULATOR", "T3_MEASURED_SILICON"),
        default=None,
        help="explicit epistemic tier (never guessed)",
    )
    hw_profile_parser.add_argument("--output", default=None, help="output canonical snapshot JSON")
    hw_profile_parser.set_defaults(func=command_hw_profile)

    prov_verify_parser = commands.add_parser(
        "provenance-verify",
        help="fail-closed verifier for Ed25519-signed xlaxiom.provenance-receipt.v1 receipts",
    )
    prov_verify_parser.add_argument("--receipt", required=True, help="provenance receipt JSON path")
    prov_verify_parser.add_argument(
        "--hardware-profile", default=None, help="hardware profile snapshot JSON to cross-check"
    )
    prov_verify_parser.add_argument(
        "--input-ir", default=None, help="input IR file whose SHA-256 must match input_ir_sha256"
    )
    prov_verify_parser.add_argument(
        "--expected-pubkey-fingerprint",
        default=None,
        help="pinned 64-hex Ed25519 public key SHA-256 fingerprint",
    )
    prov_verify_parser.add_argument(
        "--expected-tier",
        choices=("T1_HOST_MOCK", "T2_SIMULATOR", "T3_MEASURED_SILICON"),
        default=None,
        help="required epistemic tier",
    )
    prov_verify_parser.add_argument(
        "--non-strict",
        action="store_true",
        help="allow non-canonical whitespace while keeping strict schema/hash/signature checks",
    )
    prov_verify_parser.set_defaults(func=command_provenance_verify)

    rollback_parser = commands.add_parser(
        "rollback-gate",
        help="fail-closed CI/CD rollback gate comparing candidate vs. golden provenance receipts",
    )
    rollback_parser.add_argument(
        "--baseline", required=True, help="pinned golden baseline provenance receipt JSON"
    )
    rollback_parser.add_argument(
        "--candidate", required=True, help="candidate provenance receipt JSON"
    )
    rollback_parser.add_argument("--max-latency-pct", type=float, default=5.0)
    rollback_parser.add_argument("--max-memory-pct", type=float, default=5.0)
    rollback_parser.add_argument("--max-compile-pct", type=float, default=10.0)
    rollback_parser.add_argument("--max-abs-error-delta", type=float, default=1e-6)
    rollback_parser.add_argument("--max-ulp-increase", type=int, default=0)
    rollback_parser.add_argument("--allow-different-ir", action="store_true")
    rollback_parser.add_argument("--require-matching-hardware", action="store_true")
    rollback_parser.add_argument("--expected-pubkey-fingerprint", default=None)
    rollback_parser.add_argument("--non-strict", action="store_true")
    rollback_parser.add_argument("--output-json", default=None)
    rollback_parser.add_argument("--output-md", default=None)
    rollback_parser.set_defaults(func=command_rollback_gate)

    verdict_parser = commands.add_parser(
        "verdict-review",
        help="run the cross-model read-only Verdict reviewer gate",
    )
    verdict_parser.add_argument("--hardware-profile", default=None)
    verdict_parser.add_argument("--candidate-receipt", default=None)
    verdict_parser.add_argument("--rollback-gate", default=None)
    verdict_parser.add_argument("--source-file", action="append", default=[])
    verdict_parser.add_argument("--reviewer-model", default="xlaxiom-static-verifier-v1")
    verdict_parser.add_argument("--author-model", default=None)
    verdict_parser.add_argument("--fail-on-warn", action="store_true")
    verdict_parser.add_argument("--output", default=None)
    verdict_parser.set_defaults(func=command_verdict_review)
