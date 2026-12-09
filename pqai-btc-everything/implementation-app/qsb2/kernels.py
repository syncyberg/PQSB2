"""The search kernels of solver/ that Python calls in its own process: shared libraries, built by solver/build.sh
beside the solver (lib<name>.so, or .dylib on macOS).

They use the SHA-256 instructions of 64-bit ARM or of x86-64 where the compiler is told of them, and plain C++
elsewhere. With QSB_PLAIN_SHA=1 in the environment the build without the instructions is loaded (lib<name>_plain), so
that the code every other CPU gets can be tested on a CPU that has them. With QSB_SHA_NI_EMULATED=1, on x86-64, the
build of the code for the SHA extensions with those instructions in plain C++ (lib<name>_emulated): slow, for tests.
"""
import ctypes
import os
import sys

from .solver import SOLVER_DIR


def path(name):
    build = '_plain' if os.environ.get('QSB_PLAIN_SHA') == '1' else '_emulated' if os.environ.get('QSB_SHA_NI_EMULATED') == '1' else ''
    return os.path.join(SOLVER_DIR, f"lib{name}{build}.{'dylib' if sys.platform == 'darwin' else 'so'}")


def built(name):
    return os.path.exists(path(name))


def library(name):
    """The kernel `name` (solver/<name>.cpp), loaded."""
    if not built(name): raise SystemExit(f'{path(name)} is not built: run solver/build.sh')
    return ctypes.CDLL(path(name))
