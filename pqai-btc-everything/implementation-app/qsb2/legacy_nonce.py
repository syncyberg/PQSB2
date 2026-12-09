"""The nonces of a spend of the legacy lock with four components from a kernel in this process (solver/nonce_kernel.cpp),
in one of two orders.

A nonce is a sequence number and a locktime. The kernel reports every passing value of a range of one of the two
with the other fixed, so taking its reports in turn gives the nonces in order, and none is searched for that the
spend does not come to need. A try costs fewer blocks than the solver's mode 7: the rounds over the words in front
of the number searched over are done once, and most tries are dropped from the leading 64 bits of the two digests.

'sequence' is the order of legacy_four_solver.search: the sequence numbers that pass component 0 in ascending order
at one locktime, then the next locktime. The nonces, and so the spend, are that search's.

'locktime' turns the two around: the locktimes in ascending order at one sequence number, LOCKTIMES of them from the
first, then the next sequence number. The spend is as valid, with another nonce than the search on the solver
finds: what the signer publishes is not what it published before. It is cheaper to search: the locktime comes later
in the two preimages than the sequence number, at level 124 in the last 64-byte block of both, so a try hashes about
four blocks instead of six. Every locktime tried is a time before 2020, in the past as the solver's is.

`search` is the whole search with these nonces and the solver's subsets: components 1, 2 and 3 in the steps of
legacy_four_solver.search, so in the order 'sequence' it returns what that search returns. Every report is checked in
Python.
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

FIRST_CALL = 1 << 16        # values in the first call of a kernel; each call after it takes twice as many, up to
CALL = 1 << 22              # this
MAX_HITS = 1 << 10
ORDERS = ('sequence', 'locktime')
LOCKTIMES = 1 << 30         # locktimes searched at one sequence number: 34 years of seconds


class _Hit(ctypes.Structure):
    _fields_ = [('sequence', ctypes.c_uint32), ('id', ctypes.c_uint32)]


@functools.lru_cache(maxsize=None)
def _library():
    lib = kernels.library('nonce_kernel')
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
    """The search over four bytes, a number, between two fixed parts of two preimages.

    whole, after: the preimages of z1 and z0 up to the number. rest: what follows it in both.
    keys, meta: a sorted table of scalars and the (j, e) of each, as Lock.table gives them. a, L: the bounds."""

    def __init__(self, whole, after, rest, keys, meta, a, L, threads=0):
        self.lib = _library()
        ids = (ctypes.c_uint32 * len(keys))(*[2 * j + (e == -1) for j, e in meta])
        self.kernel = self.lib.nk_create(whole, len(whole), after, len(after), rest, len(rest),
                                         b''.join(map(_be, keys)), ids, len(keys), _be(a), _be(L), threads)
        self.hits = (_Hit * MAX_HITS)()

    def close(self):
        if self.kernel:
            self.lib.nk_destroy(self.kernel)
            self.kernel = None

    def scan(self, start, count):
        """[(number, j, e)] that pass among start .. start + count - 1, ascending, and the count scanned: fewer
        than asked for when the hits would not fit."""
        while True:
            found = self.lib.nk_search(self.kernel, start, count, self.hits, MAX_HITS)
            if found <= MAX_HITS:
                return [(h.sequence, h.id >> 1, -1 if h.id & 1 else 1) for h in self.hits[:found]], count
            count = max(1, count // 2)


def _kernel(lock, pre, before, rest, threads):
    """The kernel of a lock's component 0 at one transaction: `before` follows the script code in both preimages,
    then the number searched over, then `rest`. threads: every core when 0."""
    whole, after = on_solver._codes(lock)
    keys, meta = lock.table(0)
    a, L = on_solver.pr.bounds(lock.D[0])
    return Kernel(pre.head + varint(len(whole)) + whole + before, pre.head + varint(len(after)) + after + before,
                  rest, keys, meta, a, L, threads)


def at_locktime(lock, pre, locktime, threads=0):
    """The kernel over the sequence number, at one locktime."""
    return _kernel(lock, pre, b'', pre.outs + struct.pack('<II', locktime, 1), threads)


def at_sequence(lock, pre, sequence, threads=0):
    """The kernel over the locktime, at one sequence number."""
    return _kernel(lock, pre, struct.pack('<I', sequence) + pre.outs, struct.pack('<I', 1), threads)


def _passing(kernel, first, end, fig):
    """(number, j, e) of the kernel's reports among first .. end - 1, ascending."""
    at, count = first, FIRST_CALL
    while at < end:
        start = time.perf_counter()
        found, scanned = kernel.scan(at, min(count, end - at))
        fig['nonce_seconds'] += time.perf_counter() - start
        fig['nonce_tries'] += scanned
        yield from found
        at += scanned
        count = min(2 * count, CALL)


def nonces(lock, pre, locktime, fig, order='sequence'):
    """(sequence, locktime, j0) of the nonces that pass component 0, in the order named; each is checked in Python.
    locktime: the first one. fig: nonce_tries and nonce_seconds are added to."""
    if order not in ORDERS: raise ValueError(f'no such order of nonces: {order}')
    by_locktime, locktimes = order == 'locktime', LOCKTIMES
    if by_locktime and locktime + locktimes > 1 << 32: raise ValueError('the locktimes do not fit in four bytes')
    sequence = 0
    while True:
        kernel = at_sequence(lock, pre, sequence) if by_locktime else at_locktime(lock, pre, locktime)
        try:
            first, end = (locktime, locktime + locktimes) if by_locktime else (0, SEQ_END)
            for number, j, e in _passing(kernel, first, end, fig):
                nonce = (sequence, number) if by_locktime else (number, locktime)
                if on_solver.nonce_hit(lock, pre, *nonce) != (j, e):
                    raise RuntimeError(f'the kernel reported the nonce {nonce}, which does not pass')
                yield (*nonce, j)
        finally:
            kernel.close()
        if not by_locktime: locktime += 1
        elif sequence + 1 < SEQ_END: sequence += 1
        else: raise RuntimeError('no sequence number is left')


def search(lock, outpoint, outputs, solver=None, log=print, locktime=500_000_000, order='sequence'):
    """(sequence, locktime, sol, figures), as legacy_four_solver.search returns them and, in the order 'sequence',
    with the same sol: the nonces from the kernel, the subsets of each component from the solver, in the steps of
    that search. As there, component 1 takes the nonces a batch at a time in one run of the solver, which changes
    how often the solver starts and not the result. solver: the solver's path; the one built in solver/ by default."""
    solver = solver or default_solver()
    if not solver: raise SystemExit('no solver for the subset components: run solver/build.sh')
    start = time.time()
    pre = legacy._Pre(outpoint, outputs)
    batch = on_solver.nonce_batch(lock)
    fig = dict(nonce_tries=0, nonce_seconds=0.0, subset_tries=[0, 0, 0], nonces=0, seconds=0.0,
               solver_seconds=[0.0, 0.0, 0.0, 0.0], solver=solver, batch=batch, runs=0)
    found = nonces(lock, pre, locktime, fig, order)
    pending = []
    try:
        while True:
            pending = pending or list(itertools.islice(found, batch))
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
                fig['seconds'] = time.time() - start
                fig['solver_seconds'][0] = fig['nonce_seconds']      # the kernel's time, where the solver's stood
                return sequence, at, dict(pick=picks, subs=subs), fig
            if log: log(f'  component {len(subs) + 1} has no passing subset at this nonce: the next one')
    finally:
        found.close()
