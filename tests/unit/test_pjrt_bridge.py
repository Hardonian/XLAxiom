# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the in-process Rust `xlaxiom-capi` C-ABI and Python `ctypes` bridge."""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from xlaxiom import pjrt_bridge
from xlaxiom.interop import (
    compile_workload_with_receipt,
    fast_max_ulp_f32,
    fast_sram_unary_f32,
)
from xlaxiom.model import InputSpec, Node, Workload
from xlaxiom.ulp import max_ulp_error


def _sample_workload() -> Workload:
    return Workload(
        identifier="capi-bridge-cse-dce",
        seed=11,
        inputs=(
            InputSpec("x", (8, 8), dtype="float32"),
            InputSpec("y", (8, 8), dtype="float32"),
        ),
        nodes=(
            Node("add", ("x", "y"), "sum_a"),
            Node("add", ("x", "y"), "sum_b"),
            Node("mul", ("sum_a", "sum_b"), "prod"),
            Node("neg", ("prod",), "dead_neg"),
        ),
        outputs=("prod",),
    )


def test_capi_library_loads_reports_version_and_uses_temp_copy_on_windows() -> None:
    lib_path = pjrt_bridge.find_capi_library()
    assert lib_path is not None and lib_path.is_file()

    bridge = pjrt_bridge.load_capi_bridge()
    assert bridge is not None
    ver = bridge.version()
    assert ver.abi_version == 1
    assert ver.major >= 3
    assert bridge.pjrt_api_pointer() != 0

    if os.name == "nt":
        assert bridge.loaded_path != bridge.source_path
        assert bridge.loaded_path.is_file()


def test_capi_max_ulp_f32_bit_exact_parity_with_python_ulp_across_edges() -> None:
    bridge = pjrt_bridge.load_capi_bridge()
    assert bridge is not None

    # Exhaustive pairwise grid covering +/-0.0, subnormals, normals, +/-max, +/-inf, qNaN, sNaN.
    edge_bits = np.array(
        [
            0x0000_0000,  # +0.0
            0x8000_0000,  # -0.0
            0x0000_0001,  # +min subnormal
            0x8000_0001,  # -min subnormal
            0x007F_FFFF,  # +max subnormal
            0x807F_FFFF,  # -max subnormal
            0x0080_0000,  # +min normal
            0x8080_0000,  # -min normal
            0x3F80_0000,  # +1.0
            0x3F80_0001,  # 1.0 + eps
            0xBF80_0000,  # -1.0
            0x7F7F_FFFF,  # +f32 MAX
            0xFF7F_FFFF,  # -f32 MAX
            0x7F80_0000,  # +Inf
            0xFF80_0000,  # -Inf
            0x7FC0_0000,  # +qNaN
            0x7FC0_1234,  # +payload qNaN
            0x7F80_0001,  # +sNaN
            0xFF80_0001,  # -sNaN
        ],
        dtype=np.uint32,
    )
    edge_f32 = edge_bits.view(np.float32)

    for i in range(len(edge_f32)):
        for j in range(len(edge_f32)):
            a = np.array([edge_f32[i]], dtype=np.float32)
            b = np.array([edge_f32[j]], dtype=np.float32)
            rust_ulp = bridge.max_ulp_f32(a, b)
            py_ulp = max_ulp_error(a, b)
            if math.isinf(py_ulp):
                assert math.isinf(rust_ulp)
            else:
                assert rust_ulp == py_ulp, (
                    f"ULP mismatch for bits 0x{edge_bits[i]:08x} vs 0x{edge_bits[j]:08x}"
                )

    # Vector comparison + empty input + interop fast path.
    rng = np.random.default_rng(2026)
    va = rng.standard_normal(512).astype(np.float32)
    vb = va + rng.normal(0.0, 1e-6, size=512).astype(np.float32)
    assert fast_max_ulp_f32(va, vb, allow_python_fallback=False) == max_ulp_error(va, vb)
    assert fast_max_ulp_f32(np.array([], dtype=np.float32), np.array([], dtype=np.float32)) == 0.0


def test_capi_sram_execute_unary_f32_parity_and_oom() -> None:
    vals = np.array(
        [-0.0, 0.0, -3.5, 4.0, np.uint32(0x8000_0001).view(np.float32), -np.inf, np.inf],
        dtype=np.float32,
    )
    out_neg, peak = fast_sram_unary_f32("neg", vals, allow_python_fallback=False)
    assert peak >= vals.nbytes
    assert np.array_equal(out_neg.view(np.uint32), (-vals).view(np.uint32))

    out_abs, peak_abs = fast_sram_unary_f32("abs", vals, allow_python_fallback=False)
    assert peak_abs >= vals.nbytes
    assert np.array_equal(out_abs.view(np.uint32), np.abs(vals).view(np.uint32))

    with pytest.raises(MemoryError):
        fast_sram_unary_f32("abs", vals, sram_bytes=8, allow_python_fallback=False)


def test_capi_in_process_compile_parity_with_subprocess_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workload = _sample_workload()
    hmac_key = b"capi-in-process-hmac-key"

    sub_art = compile_workload_with_receipt(
        workload, hmac_key=hmac_key, allow_python_fallback=False, prefer_in_process=False
    )
    assert sub_art.engine == "xlaxiom-compile-rust"

    def forbid_subprocess(*args: object, **kwargs: object) -> object:
        raise AssertionError("subprocess.run must not be called on in-process C-ABI fast path")

    monkeypatch.setattr(subprocess, "run", forbid_subprocess)

    capi_art = compile_workload_with_receipt(
        workload,
        cache_dir=tmp_path,
        hmac_key=hmac_key,
        allow_python_fallback=False,
        prefer_in_process=True,
    )
    assert capi_art.engine == "xlaxiom-capi-rust"
    assert capi_art.cache_hit is False
    assert capi_art.optimized_mlir == sub_art.optimized_mlir
    assert capi_art.cost_before == sub_art.cost_before
    assert capi_art.cost_after == sub_art.cost_after
    assert capi_art.receipt == sub_art.receipt

    cached = compile_workload_with_receipt(
        workload,
        cache_dir=tmp_path,
        hmac_key=hmac_key,
        allow_python_fallback=False,
        prefer_in_process=True,
    )
    assert cached.cache_hit is True
    assert cached.engine == "xlaxiom-capi-rust"
    assert cached.receipt == capi_art.receipt


def test_capi_fallback_when_native_library_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pjrt_bridge, "load_capi_bridge", lambda **_: None)

    a = np.array([1.0, -0.0, np.nan], dtype=np.float32)
    b = np.array([1.0, 0.0, np.nan], dtype=np.float32)
    assert pjrt_bridge.max_ulp_f32(a, b, allow_python_fallback=True) == 0.0
    with pytest.raises(FileNotFoundError):
        pjrt_bridge.max_ulp_f32(a, b, allow_python_fallback=False)

    out, peak = pjrt_bridge.sram_execute_unary_f32("neg", np.array([1.5, -2.5], dtype=np.float32))
    assert np.allclose(out, np.array([-1.5, 2.5], dtype=np.float32))
    assert peak == 8
    assert pjrt_bridge.compile_mlir_in_process("module @x {}") is None
