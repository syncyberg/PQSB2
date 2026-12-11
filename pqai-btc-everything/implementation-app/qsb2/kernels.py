"""The search kernels of solver/ that Python calls in its own process: shared libraries, built by solver/build.sh
beside the solver (lib<name>.so, or .dylib on macOS).

They use the SHA-256 instructions of 64-bit ARM where the compiler is told of them, and plain C++ elsewhere. With
QSB_PLAIN_SHA=1 in the environment the build without the instructions is loaded (lib<name>_plain), so that the code
every other CPU gets can be tested on a CPU that has them.
"""
import ctypes
import os
import sys

from .solver import SOLVER_DIR


def path(name):
    plain = '_plain' if os.environ.get('QSB_PLAIN_SHA') == '1' else ''
    return os.path.join(SOLVER_DIR, f"lib{name}{plain}.{'dylib' if sys.platform == 'darwin' else 'so'}")


def built(name):
    return os.path.exists(path(name))


def library(name, abi=None):
    """The kernel `name` (solver/<name>.cpp), loaded."""
    if not built(name): raise SystemExit(f'{path(name)} is not built: run solver/build.sh --cpu-only')
    try:
        lib = ctypes.CDLL(path(name))
    except OSError as error:
        raise SystemExit(f'cannot load {path(name)}: {error}; run solver/build.sh --cpu-only') from error
    if abi:
        symbol, expected = abi
        version = getattr(lib, symbol, None)
        if version is not None:
            version.restype = ctypes.c_uint32
            version.argtypes = []
        if version is None or version() != expected:
            raise SystemExit(f'{path(name)} has an incompatible ABI: run solver/build.sh --cpu-only')
    return lib


def uint32(value, name, minimum=0):
    """Reject values ctypes would otherwise silently wrap at the native boundary."""
    if not isinstance(value, int) or not minimum <= value < 1 << 32:
        raise ValueError(f'{name} must be an integer in [{minimum}, 2^32)')
