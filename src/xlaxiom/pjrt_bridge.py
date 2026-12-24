# SPDX-License-Identifier: Apache-2.0
"""In-process zero-copy Python `ctypes` bridge to the Rust `xlaxiom-capi` shared library.

Uses process-scoped temporary DLL copies on Windows so `cargo build` never encounters
native shared-library file locking, with automatic pure-NumPy/subprocess fallbacks when
the native library is absent.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .ulp import max_ulp_error

PJRT_ERROR_OK = 0
PJRT_ERROR_INVALID_ARGUMENT = 3
PJRT_ERROR_RESOURCE_EXHAUSTED = 8
_U64_MAX = (1 << 64) - 1

UNARY_OP_CODES: dict[str, int] = {
    "abs": 0,
    "neg": 1,
    "negate": 1,
    "sqrt": 2,
    "exp": 3,
    "log": 4,
    "sin": 5,
    "cos": 6,
    "tanh": 7,
}

_TEMP_DLL_DIRS: list[Path] = []
_BRIDGE_CACHE: dict[Path, PjrtCapiBridge] = {}


def _cleanup_temp_dll_dirs() -> None:
    for tmp_dir in _TEMP_DLL_DIRS:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    _TEMP_DLL_DIRS.clear()


atexit.register(_cleanup_temp_dll_dirs)


class _XlaxiomCapiVersion(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_uint32),
        ("minor", ctypes.c_uint32),
        ("patch", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class CapiVersion:
    """Semantic and ABI version descriptor reported by `xlaxiom_capi_version`."""

    major: int
    minor: int
    patch: int
    abi_version: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.major, self.minor, self.patch, self.abi_version)


def _shared_lib_names() -> tuple[str, ...]:
    if os.name == "nt":
        return ("xlaxiom_capi.dll",)
    if sys.platform == "darwin":
        return ("libxlaxiom_capi.dylib",)
    return ("libxlaxiom_capi.so",)


def find_capi_library() -> Path | None:
    """Locate the compiled `xlaxiom-capi` shared library (`cdylib`) if present."""
    env_override = os.environ.get("XLAXIOM_CAPI_LIB", "").strip()
    if env_override:
        candidate = Path(env_override)
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(
            f"XLAXIOM_CAPI_LIB does not point to an existing shared library: {env_override!r}"
        )

    pkg_dir = Path(__file__).resolve().parent
    repo_root = Path(__file__).resolve().parents[2]
    roots = [repo_root]
    cwd = Path.cwd()
    if cwd != repo_root:
        roots.append(cwd)

    names = _shared_lib_names()
    for name in names:
        bundled = pkg_dir / name
        if bundled.is_file():
            return bundled.resolve()

    for root in roots:
        for profile in ("release", "debug"):
            for name in names:
                candidate = root / "target" / profile / name
                if candidate.is_file():
                    return candidate.resolve()
    return None


def _load_cdll_unlocked(library_path: Path) -> tuple[ctypes.CDLL, Path]:
    """Load `library_path`, staging a process-scoped temp copy on Windows to avoid file locks."""
    resolved = library_path.resolve()
    if os.name == "nt":
        tmp_dir = Path(tempfile.mkdtemp(prefix="xlaxiom-capi-"))
        _TEMP_DLL_DIRS.append(tmp_dir)
        staged = tmp_dir / resolved.name
        shutil.copy2(resolved, staged)
        return ctypes.CDLL(str(staged)), staged
    return ctypes.CDLL(str(resolved)), resolved


class PjrtCapiBridge:
    """Typed `ctypes` wrapper over the in-process Rust `xlaxiom-capi` shared library."""

    def __init__(self, library_path: Path) -> None:
        self.source_path = library_path.resolve()
        self._lib, self.loaded_path = _load_cdll_unlocked(self.source_path)

        self._version_fn = self._lib.xlaxiom_capi_version
        self._version_fn.argtypes = []
        self._version_fn.restype = _XlaxiomCapiVersion

        self._get_pjrt_api_fn = self._lib.xlaxiom_capi_get_pjrt_api
        self._get_pjrt_api_fn.argtypes = []
        self._get_pjrt_api_fn.restype = ctypes.c_void_p

        self._max_ulp_f32_fn = self._lib.xlaxiom_capi_max_ulp_f32
        self._max_ulp_f32_fn.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        self._max_ulp_f32_fn.restype = ctypes.c_uint32

        self._compile_mlir_fn = self._lib.xlaxiom_capi_compile_mlir
        self._compile_mlir_fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._compile_mlir_fn.restype = ctypes.c_uint32

        self._sram_unary_fn = self._lib.xlaxiom_capi_sram_execute_unary_f32
        self._sram_unary_fn.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._sram_unary_fn.restype = ctypes.c_uint32

    def version(self) -> CapiVersion:
        raw = self._version_fn()
        return CapiVersion(
            major=int(raw.major),
            minor=int(raw.minor),
            patch=int(raw.patch),
            abi_version=int(raw.abi_version),
        )

    def pjrt_api_pointer(self) -> int:
        ptr = self._get_pjrt_api_fn()
        return int(ptr or 0)

    def max_ulp_f32(self, actual: np.ndarray[Any, Any], desired: np.ndarray[Any, Any]) -> float:
        a = np.ascontiguousarray(actual, dtype=np.float32)
        b = np.ascontiguousarray(desired, dtype=np.float32)
        if a.shape != b.shape:
            raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
        n = int(a.size)
        out_ulp = ctypes.c_uint64(0)
        a_ptr = a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if n > 0 else None
        b_ptr = b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if n > 0 else None
        rc = int(self._max_ulp_f32_fn(a_ptr, b_ptr, n, ctypes.byref(out_ulp)))
        if rc != PJRT_ERROR_OK:
            raise RuntimeError(f"xlaxiom_capi_max_ulp_f32 failed with PJRT_Error_Code={rc}")
        raw_val = int(out_ulp.value)
        return float("inf") if raw_val == _U64_MAX else float(raw_val)

    def compile_mlir(
        self,
        mlir_text: str,
        *,
        hmac_key: bytes | None = None,
        enable_egraph: bool = True,
    ) -> str:
        mlir_bytes = mlir_text.encode("utf-8")
        if not mlir_bytes:
            raise ValueError("mlir_text must not be empty")
        mlir_buf = (ctypes.c_uint8 * len(mlir_bytes)).from_buffer_copy(mlir_bytes)

        if hmac_key is not None:
            if len(hmac_key) == 0:
                raise ValueError("hmac_key must not be empty when provided")
            key_buf = (ctypes.c_uint8 * len(hmac_key)).from_buffer_copy(hmac_key)
            key_ptr = ctypes.cast(key_buf, ctypes.POINTER(ctypes.c_uint8))
            key_len = len(hmac_key)
        else:
            key_ptr = ctypes.POINTER(ctypes.c_uint8)()
            key_len = 0

        eg_flag = 1 if enable_egraph else 0
        out_len = ctypes.c_size_t(0)

        # Initial 64 KiB buffer avoids a second compile on ordinary modules; resizes once if needed.
        cap = 65536
        out_buf = (ctypes.c_uint8 * cap)()
        rc = int(
            self._compile_mlir_fn(
                mlir_buf,
                len(mlir_bytes),
                key_ptr,
                key_len,
                eg_flag,
                out_buf,
                cap,
                ctypes.byref(out_len),
            )
        )
        if rc == PJRT_ERROR_RESOURCE_EXHAUSTED and int(out_len.value) > cap:
            cap = int(out_len.value)
            out_buf = (ctypes.c_uint8 * cap)()
            rc = int(
                self._compile_mlir_fn(
                    mlir_buf,
                    len(mlir_bytes),
                    key_ptr,
                    key_len,
                    eg_flag,
                    out_buf,
                    cap,
                    ctypes.byref(out_len),
                )
            )
        if rc != PJRT_ERROR_OK:
            raise RuntimeError(f"xlaxiom_capi_compile_mlir failed with PJRT_Error_Code={rc}")
        return bytes(out_buf[: int(out_len.value)]).decode("utf-8")

    def sram_execute_unary_f32(
        self,
        op_name: str,
        values: np.ndarray[Any, Any],
        *,
        sram_bytes: int | None = None,
    ) -> tuple[np.ndarray[Any, Any], int]:
        key = op_name.lower()
        if key not in UNARY_OP_CODES:
            raise ValueError(
                f"Unsupported unary op {op_name!r}; expected one of {sorted(UNARY_OP_CODES)}"
            )
        arr = np.ascontiguousarray(values, dtype=np.float32)
        out = np.empty_like(arr)
        n = int(arr.size)
        # Alignment padding + element storage inside caller-owned SRAM arena.
        cap = (n * 4 + 64) if sram_bytes is None else int(sram_bytes)
        if cap < 0:
            raise ValueError("sram_bytes must be non-negative")
        sram_buf = (ctypes.c_uint8 * cap)() if cap > 0 else None
        sram_ptr = (
            ctypes.cast(sram_buf, ctypes.POINTER(ctypes.c_uint8))
            if sram_buf is not None
            else ctypes.POINTER(ctypes.c_uint8)()
        )
        peak = ctypes.c_size_t(0)
        in_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if n > 0 else None
        out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if n > 0 else None
        rc = int(
            self._sram_unary_fn(
                UNARY_OP_CODES[key],
                in_ptr,
                out_ptr,
                n,
                sram_ptr,
                cap,
                ctypes.byref(peak),
            )
        )
        if rc == PJRT_ERROR_RESOURCE_EXHAUSTED:
            raise MemoryError(
                f"Caller SRAM budget ({cap} bytes) exhausted for {n} float32 elements"
            )
        if rc != PJRT_ERROR_OK:
            raise RuntimeError(
                f"xlaxiom_capi_sram_execute_unary_f32 failed with PJRT_Error_Code={rc}"
            )
        return out, int(peak.value)


def load_capi_bridge(*, library_path: str | Path | None = None) -> PjrtCapiBridge | None:
    """Return a cached :class:`PjrtCapiBridge` if the native shared library is available."""
    target = Path(library_path).resolve() if library_path is not None else find_capi_library()
    if target is None:
        return None
    cached = _BRIDGE_CACHE.get(target)
    if cached is not None:
        return cached
    bridge = PjrtCapiBridge(target)
    _BRIDGE_CACHE[target] = bridge
    return bridge


def capi_version() -> CapiVersion | None:
    """Return the loaded native `xlaxiom-capi` version, or `None` when unavailable."""
    bridge = load_capi_bridge()
    return bridge.version() if bridge is not None else None


def max_ulp_f32(
    actual: Any,
    desired: Any,
    *,
    allow_python_fallback: bool = True,
) -> float:
    """Compute exact `float32` maximum ULP distance via in-process C-ABI with NumPy fallback."""
    a = np.ascontiguousarray(np.asarray(actual, dtype=np.float32))
    b = np.ascontiguousarray(np.asarray(desired, dtype=np.float32))
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    bridge = load_capi_bridge()
    if bridge is not None:
        return bridge.max_ulp_f32(a, b)
    if not allow_python_fallback:
        raise FileNotFoundError("xlaxiom-capi shared library not found and fallback disabled")
    return max_ulp_error(a, b)


def compile_mlir_in_process(
    mlir_text: str,
    *,
    hmac_key: bytes | None = None,
    enable_egraph: bool = True,
) -> str | None:
    """Compile StableHLO/Shardy MLIR in-process via `xlaxiom-capi`, or `None` if unavailable."""
    bridge = load_capi_bridge()
    if bridge is None:
        return None
    return bridge.compile_mlir(mlir_text, hmac_key=hmac_key, enable_egraph=enable_egraph)


def _numpy_unary_f32(op_name: str, arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    key = op_name.lower()
    with np.errstate(all="ignore"):
        if key == "abs":
            return np.asarray(np.abs(arr), dtype=np.float32)
        if key in {"neg", "negate"}:
            return np.asarray(-arr, dtype=np.float32)
        if key == "sqrt":
            return np.asarray(np.sqrt(arr), dtype=np.float32)
        if key == "exp":
            return np.asarray(np.exp(arr), dtype=np.float32)
        if key == "log":
            return np.asarray(np.log(arr), dtype=np.float32)
        if key == "sin":
            return np.asarray(np.sin(arr), dtype=np.float32)
        if key == "cos":
            return np.asarray(np.cos(arr), dtype=np.float32)
        if key == "tanh":
            return np.asarray(np.tanh(arr), dtype=np.float32)
    raise ValueError(f"Unsupported unary op {op_name!r}; expected one of {sorted(UNARY_OP_CODES)}")


def sram_execute_unary_f32(
    op_name: str,
    values: Any,
    *,
    sram_bytes: int | None = None,
    allow_python_fallback: bool = True,
) -> tuple[np.ndarray[Any, Any], int]:
    """Execute a unary `float32` op in caller SRAM via `xlaxiom-capi`, or NumPy fallback."""
    arr = np.ascontiguousarray(np.asarray(values, dtype=np.float32))
    bridge = load_capi_bridge()
    if bridge is not None:
        return bridge.sram_execute_unary_f32(op_name, arr, sram_bytes=sram_bytes)
    if not allow_python_fallback:
        raise FileNotFoundError("xlaxiom-capi shared library not found and fallback disabled")
    out = _numpy_unary_f32(op_name, arr)
    if sram_bytes is not None and sram_bytes < out.nbytes:
        raise MemoryError(
            f"Caller SRAM budget ({sram_bytes} bytes) exhausted for {out.size} float32 elements"
        )
    return out, int(out.nbytes)
