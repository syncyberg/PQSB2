"""The nonces of a spend of the legacy lock with four components from a kernel in this process (solver/nonce_kernel.cpp),
in the order of the search on the solver.

legacy_four_solver.search takes the sequence numbers that pass component 0 in ascending order at one locktime, then
goes on to the next locktime. The kernel reports every passing sequence number of a range, so taking its reports in
turn gives the same nonces. Full blocks before the sequence number and fixed block
schedules are computed once; four independent SHA chains process each batch.


`search` is the whole search with these nonces: the subsets of components 1, 2 and 3 still come from the solver, in
the steps of legacy_four_solver.search, so it returns what that search returns. Every report is checked in Python.
"""
import ctypes
import functools
import itertools
import struct
import time

from . import kernels, legacy, legacy_four_solver as on_solver
from .legacy import SEQ_END
from .solver import default_solver
from .tx import varint

FIRST_CALL = 1 << 16        # sequence numbers in the first call of the kernel at a locktime; each call after it
CALL = 1 << 22              # takes twice as many, up to this
MAX_HITS = 1 << 10


class _Hit(ctypes.Structure):
    _fields_ = [('sequence', ctypes.c_uint32), ('id', ctypes.c_uint32)]


@functools.lru_cache(maxsize=None)
def _library():
    lib = kernels.library('nonce_kernel', abi=('nk_abi_version', 2))
    u8, u32, u64, ptr = ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p
    lib.nk_create.restype = ptr
    lib.nk_create.argtypes = [u8, u32, u8, u32, u8, u32, u8, ctypes.POINTER(u32), u32, u8, u8, u32]
    lib.nk_search.restype = u64
    lib.nk_search.argtypes = [ptr, u64, u64, ctypes.POINTER(_Hit), u64]
    lib.nk_destroy.restype = None
    lib.nk_destroy.argtypes = [ptr]
    return lib


def _be(x):
    return x.to_bytes(32, 'big')


class Kernel:
    """The search over the four bytes of a sequence number between two fixed parts of two preimages.

    whole, after: the preimages of z1 and z0 up to the sequence number. rest: what follows it in both.
    keys, meta: a sorted table of scalars and the (j, e) of each, as Lock.table gives them. a, L: the bounds."""

    def __init__(self, whole, after, rest, keys, meta, a, L, threads=0):
        kernels.uint32(threads, 'threads')
        self.lib = _library()
        ids = (ctypes.c_uint32 * len(keys))(*[2 * j + (e == -1) for j, e in meta])
        self.kernel = self.lib.nk_create(whole, len(whole), after, len(after), rest, len(rest),
                                         b''.join(map(_be, keys)), ids, len(keys), _be(a), _be(L), threads)
        if not self.kernel: raise MemoryError('cannot create the nonce kernel')
        try:
            self.hits = (_Hit * MAX_HITS)()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.kernel:
            self.lib.nk_destroy(self.kernel)
            self.kernel = None

    def __enter__(self):
        if not self.kernel: raise RuntimeError('nonce kernel is closed')
        return self

    def __exit__(self, *_):
        self.close()

    def scan(self, start, count):
        """[(sequence, j, e)] that pass among start .. start + count - 1, ascending, and the count scanned: fewer
        than asked for when the hits would not fit."""
        if not self.kernel: raise RuntimeError('nonce kernel is closed')
        if not (0 <= start <= 1 << 32 and 0 <= count <= (1 << 32) - start):
            raise ValueError('nonce range is outside uint32')
        while True:
            found = self.lib.nk_search(self.kernel, start, count, self.hits, MAX_HITS)
            if found <= MAX_HITS:
                return [(h.sequence, h.id >> 1, -1 if h.id & 1 else 1) for h in self.hits[:found]], count
            count = max(1, count // 2)


def at_locktime(lock, pre, locktime, threads=0):
    """The kernel of a lock's component 0 at one transaction and locktime. threads: every core when 0."""
    kernels.uint32(locktime, 'locktime')
    whole, after = on_solver._codes(lock)
    keys, meta = lock.table(0)
    a, L = on_solver.pr.bounds(lock.D[0])
    return Kernel(pre.head + varint(len(whole)) + whole, pre.head + varint(len(after)) + after,
                  pre.outs + struct.pack('<II', locktime, 1), keys, meta, a, L, threads)


def nonces(lock, pre, locktime, fig, threads=0):
    """(sequence, locktime, j0) of the nonces that pass component 0, in the order of the search on the solver; each
    is checked in Python. fig: nonce_tries and nonce_seconds are added to."""
    while locktime < 1 << 32:
        kernel = at_locktime(lock, pre, locktime, threads=threads)
        try:
            sequence, count = 0, FIRST_CALL
            while sequence < SEQ_END:
                start = time.perf_counter()
                found, scanned = kernel.scan(sequence, min(count, SEQ_END - sequence))
                fig['nonce_seconds'] += time.perf_counter() - start
                fig['nonce_tries'] += scanned
                for passing, j, e in found:
                    if on_solver.nonce_hit(lock, pre, passing, locktime) != (j, e):
                        raise RuntimeError(f'the kernel reported sequence {passing}, which does not pass')
                    yield passing, locktime, j
                sequence += scanned
                count = min(2 * count, CALL)
        finally:
            kernel.close()
        locktime += 1


def search(lock, outpoint, outputs, solver=None, log=print, locktime=500_000_000, threads=0):
    """(sequence, locktime, sol, figures), as legacy_four_solver.search returns them and with the same sol: the nonces
    from the kernel, the subsets of each component from the solver, in the steps of that search. As there, component
    1 takes the nonces a batch at a time in one run of the solver, which changes how often the solver starts and not
    the result. solver: the solver's path; the one built in solver/ by default."""
    solver = solver or default_solver()
    if not solver: raise SystemExit('no solver for the subset components: run solver/build.sh')
    start = time.perf_counter()
    pre = legacy._Pre(outpoint, outputs)
    batch = on_solver.nonce_batch(lock)
    fig = dict(nonce_tries=0, nonce_seconds=0.0, subset_tries=[0, 0, 0], nonces=0, seconds=0.0,
               solver_seconds=[0.0, 0.0, 0.0, 0.0], solver=solver, batch=batch, runs=0)
    found = nonces(lock, pre, locktime, fig, threads=threads)
    pending = []
    try:
        while True:
            pending = pending or list(itertools.islice(found, batch))
            if not pending: raise RuntimeError('the nonce space is exhausted')
            comps = [on_solver.Component(lock, 1, pre, pre.tail(sequence, at)) for sequence, at, _ in pending]
            got = on_solver._first_subset(comps, solver, fig, log)
            fig['runs'] += 1
            if got is None:
                fig['nonces'] += len(pending)
                pending = []
                continue
            k, positions, j1 = got
            fig['nonces'] += k + 1
            (sequence, at, j0), pending = pending[k], pending[k + 1:]
            picks, subs = [j0, j1], [comps[k].subset(positions)]
            taken = set(subs[0])
            for i in (2, 3):
                comp = on_solver.Component(lock, i, pre, comps[k].tail, taken)
                got = on_solver._first_subset([comp], solver, fig, log)
                fig['runs'] += 1
                if got is None: break
                subs.append(comp.subset(got[1]))
                picks.append(got[2])
                taken |= set(subs[-1])
            if len(subs) == 3:
                fig['seconds'] = time.perf_counter() - start
                fig['solver_seconds'][0] = fig['nonce_seconds']      # the kernel's time, where the solver's stood
                return sequence, at, dict(pick=picks, subs=subs), fig
            if log: log(f'  component {len(subs) + 1} has no passing subset at this nonce: the next one')
    finally:
        found.close()
