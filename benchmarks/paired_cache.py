# SPDX-License-Identifier: Apache-2.0
"""uv run python benchmarks/paired_cache.py <trusted-base-sha> > cache.json

Compare interop.py and receipts.py with the same current Rust compiler.
Each sample is mean microseconds per verified lookup in one batch.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import timeit
import tomllib
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Protocol, TypedDict, cast

from xlaxiom import interop
from xlaxiom.model import InputSpec, Node, Workload

ROUNDS = 21
BATCH = 100
MAX_CV = 0.20
MAX_P50_RATIO = 1.10
MAX_P95_RATIO = 1.20
KEY = b"public-benchmark-fixture"


class Measurements(TypedDict):
    p50: float
    p95: float
    cv: float
    samples: list[float]


class Cache(Protocol):
    def get(
        self, cache_key: str, expected_source_ir_sha256: str, hmac_key: bytes
    ) -> object | None: ...


class Implementation(Protocol):
    def IncrementalReceiptCache(self, cache_dir: Path) -> Cache: ...

    def compile_workload_with_receipt(
        self, workload: Workload, *, cache_dir: Path, hmac_key: bytes, allow_python_fallback: bool
    ) -> interop.CompiledWorkloadArtifact: ...


def baseline(sha: str) -> Implementation:
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("provide the full SHA of a trusted local commit")
    # Keep the two receipt types isolated, sharing the current workload model.
    package = ModuleType("_paired_base")
    package.__path__ = []
    sys.modules[package.__name__] = package
    for name in ("model", "stablehlo", "storage"):
        sys.modules[f"_paired_base.{name}"] = sys.modules[f"xlaxiom.{name}"]

    def load(name: str) -> ModuleType:
        path = f"{sha}:src/xlaxiom/{name}.py"
        source = subprocess.check_output(["git", "show", path])
        module = ModuleType(f"_paired_base.{name}")
        module.__package__ = package.__name__
        module.__file__ = interop.__file__
        sys.modules[module.__name__] = module
        exec(compile(source, path, "exec"), module.__dict__)
        return module

    load("receipts")
    return cast(Implementation, load("interop"))


def summarize(samples: list[float]) -> Measurements:
    return Measurements(
        p50=statistics.median(samples),
        p95=sorted(samples)[math.ceil(len(samples) * 0.95) - 1],
        cv=statistics.stdev(samples) / statistics.mean(samples),
        samples=samples,
    )


def passes(base: Measurements, final: Measurements) -> bool:
    return (
        max(base["cv"], final["cv"]) <= MAX_CV
        and final["p50"] <= base["p50"] * MAX_P50_RATIO
        and final["p95"] <= base["p95"] * MAX_P95_RATIO
    )


def measure(caches: list[Cache], key: str, source: str, hit: bool) -> list[Measurements]:
    def lookup(cache: Cache) -> None:
        if (cache.get(key, source, KEY) is not None) != hit:
            raise RuntimeError("unexpected cache result")

    samples: list[list[float]] = [[], []]
    for cache in caches:
        lookup(cache)
    for i in range(ROUNDS):
        for j in (i % 2, 1 - i % 2):
            elapsed = timeit.timeit(partial(lookup, caches[j]), number=BATCH)
            samples[j].append(elapsed * 1_000_000 / BATCH)
    return [summarize(series) for series in samples]


def run(sha: str, root: Path) -> bool:
    subprocess.run(
        ["cargo", "build", "--locked", "--release", "--bin", "xlaxiom-compile"], check=True
    )
    binary = Path("target/release/xlaxiom-compile" + (".exe" if os.name == "nt" else ""))
    os.environ["XLAXIOM_COMPILE_BIN"] = str(binary.resolve(strict=True))
    manifest = tomllib.loads(Path("Cargo.toml").read_text(encoding="utf-8"))
    version: object = manifest["workspace"]["package"]["version"]
    if not isinstance(version, str):
        raise ValueError("missing workspace compiler version")
    workload = Workload(
        identifier="interop-cse-dce",
        seed=42,
        inputs=(InputSpec("x", (8, 8), dtype="float32"), InputSpec("y", (8, 8), dtype="float32")),
        nodes=(
            Node("add", ("x", "y"), "sum_a"),
            Node("add", ("x", "y"), "sum_b"),
            Node("mul", ("sum_a", "sum_b"), "prod"),
            Node("neg", ("prod",), "dead_neg"),
            Node("abs", ("dead_neg",), "dead_abs"),
        ),
        outputs=("prod",),
    )
    caches: list[Cache] = []
    artifacts: list[interop.CompiledWorkloadArtifact] = []
    prev_insecure = os.environ.get("XLAXIOM_ALLOW_INSECURE_HMAC_KEY_ARG")
    try:
        for name, impl in (("baseline", baseline(sha)), ("final", cast(Implementation, interop))):
            path = root / name
            if name == "baseline":
                os.environ["XLAXIOM_ALLOW_INSECURE_HMAC_KEY_ARG"] = "1"
            else:
                os.environ.pop("XLAXIOM_ALLOW_INSECURE_HMAC_KEY_ARG", None)
            artifacts.append(
                impl.compile_workload_with_receipt(
                    workload, cache_dir=path, hmac_key=KEY, allow_python_fallback=False
                )
            )
            caches.append(impl.IncrementalReceiptCache(path))
    finally:
        if prev_insecure is None:
            os.environ.pop("XLAXIOM_ALLOW_INSECURE_HMAC_KEY_ARG", None)
        else:
            os.environ["XLAXIOM_ALLOW_INSECURE_HMAC_KEY_ARG"] = prev_insecure
    old, new = artifacts
    if (
        old.cache_key != new.cache_key
        or old.receipt.to_canonical_json() != new.receipt.to_canonical_json()
    ):
        raise RuntimeError("baseline and final must verify identical artifacts")
    latencies: dict[str, object] = {}
    ok = True
    for mode, key in (("hit", new.cache_key), ("miss", "0" * 64)):
        base, final = measure(caches, key, new.receipt.source_ir_sha256, mode == "hit")
        accepted = passes(base, final)
        latencies[mode] = {"baseline": base, "final": final, "passed": accepted}
        ok &= accepted
    digest = new.receipt.target_ir_sha256
    statement = {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [{"name": "optimized.mlir", "digest": {"sha256": digest}}],
        "predicateType": "https://github.com/Hardonian/XLAxiom/paired-cache/v1",
        "predicate": {
            "schema_version": "xlaxiom.paired-cache.v1",
            "git_base_sha": sha,
            "artifact_sha256": digest,
            "receipt_sha256": new.receipt.receipt_sha256,
            "compiler_version": version,
            "stablehlo_version": interop.STABLEHLO_VERSION,
            "batch": BATCH,
            "rounds": ROUNDS,
            "limits": {"cv": MAX_CV, "p50_ratio": MAX_P50_RATIO, "p95_ratio": MAX_P95_RATIO},
            "latency_us": latencies,
            "passed": ok,
        },
    }
    print(json.dumps(statement, allow_nan=False, sort_keys=True, separators=(",", ":")))
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sha")
    with tempfile.TemporaryDirectory() as directory:
        sys.exit(0 if run(parser.parse_args().sha, Path(directory)) else 1)
