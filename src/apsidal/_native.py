"""Ahead-of-time compiled C++20 ctypes accelerator loader for APSIDAL."""
from __future__ import annotations

import ctypes
import glob
import os
import threading
from pathlib import Path

_V = ctypes.c_void_p
_N = ctypes.c_int
_C = ctypes.c_double
_D = ctypes.POINTER(_C)
_I = ctypes.POINTER(_N)
_F = ctypes.POINTER(ctypes.c_float)
_B = ctypes.POINTER(ctypes.c_byte)
_L = ctypes.POINTER(ctypes.c_int64)


class _Input(ctypes.Structure):
    _fields_ = [
        ("R", _V),
        ("R2", _V),
        ("z", _D),
        ("own", _D),
        ("link", _D),
        ("parent", _I),
        ("visit", _I),
        ("kind", _B),
        ("om2", _C),
        ("r2bar", _C),
        ("vary", _N),
        ("know", _D),
    ]


class _Grids(ctypes.Structure):
    _fields_ = [
        ("a", _D),
        ("phi", _D),
        ("nug", _D),
        ("lap", _D),
        ("ln", _D),
        ("nA", _N),
        ("nP", _N),
        ("nN", _N),
    ]


class _Model(ctypes.Structure):
    _fields_ = [("s2", _C), ("pu", _C), ("v", _C), ("eps", _C), ("states", _N)]


_LIB: ctypes.CDLL | None = None
_TRIED = False
_LOAD_LOCK = threading.Lock()


def _find_library() -> str | None:
    here = Path(__file__).resolve().parent
    patterns = [
        str(here / "_core*.so"),
        str(here / "_core*.dylib"),
        str(here / "_core*.pyd"),
        str(here / "libapsidal_core.so"),
        str(here / "libapsidal_core.dylib"),
        str(here / "libapsidal_core.pyd"),
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None


def _bind_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.causal_block_run.restype = lib.causal_block_open.restype = lib.causal_block_chain.restype = _V
    lib.causal_block_open.argtypes = [_N, _D, _L, _I, _D, _D, _D, _N, _I, _I, _D, _N]
    lib.causal_block_close.argtypes = lib.causal_block_chain_close.argtypes = [_V]
    lib.causal_block_scan.argtypes = [_N, _D, _L, _I, _D, _D, _D, _D]
    lib.causal_block_tree.argtypes = [_V, _N, _I, _I, _D]
    lib.causal_block_tree_w.argtypes = [_V, _N, _D, _I, _I, _D]
    lib.causal_block_match.argtypes = [_N, _N, _D, _I, _I]
    _U64 = ctypes.POINTER(ctypes.c_uint64)
    lib.causal_block_tree_factored_exact.argtypes = [_N, _N, _D, _D, _N, _N, _N, _I, _I, _D, _U64]
    lib.causal_block_tree_factored_exact.restype = _N
    lib.causal_block_closest.argtypes = [_N, _N, _I, _D, _B, _I]
    lib.causal_block_closest.restype = _N
    lib.causal_block_chain.argtypes = [
        ctypes.POINTER(_Input),
        ctypes.POINTER(_Grids),
        _N,
        ctypes.POINTER(_Model),
        _D,
        _C,
        _N,
        ctypes.c_uint64,
    ]
    lib.causal_block_start.argtypes = [ctypes.POINTER(_V), _N, _N, _N, _N]
    lib.causal_block_start.restype = None
    lib.causal_block_run.argtypes = [_V, _N, _N] + [_D] * 8
    lib.causal_block_support.argtypes = [ctypes.POINTER(_V), _N] + [_D] * 3 + [_N] + [_D] * 3 + [_N]
    lib.causal_block_evidence.argtypes = [_V, _N, _D, _D, _D, _I, _N, _D]
    lib.causal_block_state.argtypes = [_V, _N, _I, _I, _B]
    lib.causal_block_state.restype = _C
    lib.causal_block_size.argtypes = [_V, _I]
    lib.causal_block_take.argtypes = [_V, _I, _I, _I, _F]
    lib.causal_block_probe.argtypes = [
        ctypes.POINTER(_Input),
        ctypes.POINTER(_Grids),
        ctypes.POINTER(_Model),
        _I,
        _N,
        _B,
        _N,
        _N,
        _N,
        _D,
        _D,
    ]
    if hasattr(lib, "apsidal_has_openmp"):
        lib.apsidal_has_openmp.argtypes = []
        lib.apsidal_has_openmp.restype = ctypes.c_int32
    if hasattr(lib, "insample_run"):
        lib.insample_run.restype = _V
        lib.insample_run.argtypes = [
            _N, _N, _F, _D, _D, _C, _D, _N, _D, _N, _D, _N, _D,
            _N, _N, _N, _C, _N, _N, ctypes.c_uint64, _C, _C, _C, _N, _N, _C, _N,
            _D, _D, _D, _D, _D,
        ]
        lib.insample_size.argtypes = [_V, _L]
        lib.insample_take.argtypes = [_V, _I, _I, _I, _I, _I, _F, _D, _D, _D]
        lib.insample_free.argtypes = [_V]
    return lib


def _load_library() -> ctypes.CDLL | None:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    with _LOAD_LOCK:
        if _TRIED:
            return _LIB
        if os.environ.get("APSIDAL_DISABLE_NATIVE", "") == "1":
            _TRIED = True
            return None
        path = _find_library()
        if path is None:
            _TRIED = True
            return None
        try:
            _LIB = _bind_library(ctypes.CDLL(path))
        except OSError:
            _LIB = None
        _TRIED = True
        return _LIB


def get_library() -> ctypes.CDLL:
    lib = _load_library()
    if lib is None:
        raise RuntimeError(
            "APSIDAL C++20 native accelerator library (libapsidal_core) is not available. "
            "Build the extension with `pip install .` (or unset APSIDAL_DISABLE_NATIVE)."
        )
    return lib


def native_available() -> bool:
    return _load_library() is not None


def has_openmp() -> bool:
    lib = _load_library()
    if lib is None or not hasattr(lib, "apsidal_has_openmp"):
        return False
    return bool(lib.apsidal_has_openmp())
