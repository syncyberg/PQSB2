"""The search of the legacy lock with four components with the subset hashes of components 1, 2 and 3 shared.

Same inputs and same result as legacy_four_solver.search. The nonces come from the kernel of legacy_nonce, one at a
time as the spend needs them (or, when a solver is named for them, from its mode 7, a batch a run as in
legacy_four_solver.search). The subset search is one pass over the subsets in rank order at each nonce, by a kernel
in this process (solver/fused_kernel.cpp): a subset is hashed once for the three components, and the part of the
hash that does not depend on the nonce is kept in memory for the next nonce.

The rule of legacy_four_solver.search is applied to the hits of that pass: component 1 takes its first passing
subset, component 2 its first one that shares no entry with component 1's, component 3 its first one that shares
none with either; a nonce at which one of them has none is dropped. Every hit used is checked in Python.

The kept part depends on the lock and the outpoint it is funded at, not on the outputs of the spend, so it can also
be computed ahead of the spend (prepare) and used by any number of searches at that outpoint.

The pass needs the three components to open the same number of entries, which every level but 140 does. Otherwise
each component has a kernel of its own, with its own kept states as far as the memory goes (Parts): no hash is
shared, but a later nonce still costs a component a few blocks a subset where its states are kept. A lock the kernel
cannot take at all is searched with the kernel's nonces and the solver's subsets (legacy_nonce.search).

split_search divides the search by phase between a GPU and this process: the nonces from a GPU build of the solver,
which is far faster at them and stays running for the whole search, the subsets from the kernels here, which finish
a kept hash state in a few blocks for the three components at once.
"""
import ctypes
import functools
import time

from . import kernels, legacy, legacy_four_solver as on_solver, legacy_nonce
from .solver import build_name, persistent_solver
from .legacy import SEQ_END

CACHE_BYTES = 4 << 30       # the most memory for kept hash states: 32 bytes a subset, 2.33 GB at level 124
PIECE = 1 << 13             # ranks a thread of the kernel takes at a time; hash states are kept by whole pieces
FIRST_CHUNK = 16            # pieces in the first call of the kernel for a component; each call after it takes twice
CHUNK = 512                 # as many, up to this: a component's search stops within about as many ranks as it needed
MAX_HITS = 1 << 12


class _Hit(ctypes.Structure):
    _fields_ = [('rank', ctypes.c_uint64), ('comp', ctypes.c_uint32), ('id', ctypes.c_uint32)]


@functools.lru_cache(maxsize=None)
def _library():
    lib = kernels.library('fused_kernel')
    u8, u32, u64, ptr = ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p
    lib.fk_create.restype = ptr
    lib.fk_create.argtypes = [u8, u32, ctypes.POINTER(u32), u32, u32, u64, u32, u32]
    lib.fk_set_table.restype = None
    lib.fk_set_table.argtypes = [ptr, u32, u8, ctypes.POINTER(u32), u32, u8, u8]
    lib.fk_search.restype = u64
    lib.fk_search.argtypes = [ptr, u8, u32, u8, u64, u64, ctypes.POINTER(_Hit), u64]
    lib.fk_fill.restype = None
    lib.fk_fill.argtypes = [ptr]
    lib.fk_cached.restype = u64
    lib.fk_cached.argtypes = [ptr]
    lib.fk_destroy.restype = None
    lib.fk_destroy.argtypes = [ptr]
    return lib


def _be(x):
    return x.to_bytes(32, 'big')


def fusable(lock):
    """Whether components 1, 2 and 3 hash the same message for the same deleted entries."""
    return len(set(lock.t)) == 1 and len({lock.seps[i][0] for i in (1, 2, 3)}) == 1


class Subsets:
    """The subset search of one lock at one outpoint, for any outputs: a kernel, its tables and its kept hash
    states. components: the ones the kernel serves, all three of a lock they can share a pass on, or one."""

    def __init__(self, lock, outpoint, cache_bytes=CACHE_BYTES, threads=0, piece=PIECE, components=(1, 2, 3)):
        assert len(components) == 1 or fusable(lock)
        self.lock, self.piece, self.components, self.sources = lock, piece, tuple(components), [self]
        self.head = legacy._Pre(outpoint, []).head          # the preimage before the script code
        layout = on_solver.Component(lock, components[0], legacy._Pre(outpoint, []), b'')
        self.n, self.t, self.count, self.entry = layout.n, layout.t, layout.subsets, layout.entry
        code = layout.prefix + layout.base
        pos = (ctypes.c_uint32 * self.n)(*[len(layout.prefix) + p for p in layout.pos])
        self.lib = _library()
        self.kernel = self.lib.fk_create(code, len(code), pos, self.n, self.t, cache_bytes // 32, piece, threads)
        if not self.kernel: raise ValueError('the script layout is not one the kernel handles')
        for c in components:
            keys, meta = lock.table(c)
            a, L = on_solver.pr.bounds(lock.D[c])
            ids = (ctypes.c_uint32 * len(keys))(*[2 * j + (e == -1) for j, e in meta])
            self.lib.fk_set_table(self.kernel, c - 1, b''.join(map(_be, keys)), ids, len(keys), _be(a), _be(L))
        self.hits = (_Hit * MAX_HITS)()
        self.finished = 0                                   # subset hashes finished, over all nonces

    def close(self):
        if self.kernel:
            self.lib.fk_destroy(self.kernel)
            self.kernel = None

    def fill(self):
        """Computes every hash state there is memory for. Returns the number kept."""
        self.lib.fk_fill(self.kernel)
        return self.cached()

    def cached(self):
        """The hash states kept."""
        return self.lib.fk_cached(self.kernel)

    def scan(self, comps, start, count):
        """[(rank, component 0 .. 2, id)] of the ranks start .. start + count - 1 at the nonce of comps, the lock's
        components 1, 2 and 3 there, in rank order; and the number of ranks scanned: fewer than asked for when the
        hits would not fit. Only the components the kernel serves have hits."""
        tail = comps[self.components[0] - 1].tail
        z0 = b''.join(_be(c.z0) if c.i in self.components else bytes(32) for c in comps)
        while True:
            found = self.lib.fk_search(self.kernel, tail, len(tail), z0, start, count, self.hits, MAX_HITS)
            self.finished += count
            if found <= MAX_HITS: return [(h.rank, h.comp, h.id) for h in self.hits[:found]], count
            if count == 1: raise RuntimeError('more hits at one rank than there are components')
            count = max(1, count // 2)

    def at(self, pre, sequence, locktime):
        """([j1, j2, j3], [X1, X2, X3]) at a nonce of the spend `pre`, as legacy_four_solver.search chooses them, or
        None."""
        return _choose(self.sources, pre, sequence, locktime)


class Parts:
    """The subset search of a lock whose components open different numbers of entries, in place of Subsets: a
    kernel for each component. The memory for hash states goes to the components in turn, each as far as it has
    subsets: at level 140 all of components 1 and 2 (64 MB and 3.6 GB) and the first ranks of component 3."""

    def __init__(self, lock, outpoint, cache_bytes=CACHE_BYTES, threads=0, piece=PIECE):
        self.sources = []
        try:
            for c in (1, 2, 3):
                source = Subsets(lock, outpoint, cache_bytes, threads, piece, components=(c,))
                self.sources.append(source)
                cache_bytes -= 32 * min(cache_bytes // 32 // piece * piece, source.count)
        except ValueError:
            self.close()
            raise

    finished = property(lambda self: sum(source.finished for source in self.sources))

    def close(self):
        for source in self.sources: source.close()

    def fill(self):
        return sum(source.fill() for source in self.sources)

    def cached(self):
        return sum(source.cached() for source in self.sources)

    def at(self, pre, sequence, locktime):
        return _choose(self.sources, pre, sequence, locktime)


def _choose(sources, pre, sequence, locktime):
    """The rule of legacy_four_solver.search at a nonce of the spend `pre`, on the hits of the kernels `sources`,
    which between them serve the three components: ([j1, j2, j3], [X1, X2, X3]), or None when a component has no
    subset."""
    lock = sources[0].lock
    assert pre.head == sources[0].head, 'a spend of another outpoint'
    tail = pre.tail(sequence, locktime)
    comps = [on_solver.Component(lock, i, pre, tail) for i in (1, 2, 3)]
    of = {c: source for source in sources for c in source.components}
    done, chunk = {id(source): 0 for source in sources}, FIRST_CHUNK
    hits, chosen, taken = [[], [], []], [], set()           # taken: the entries of the subsets chosen
    while True:
        while len(chosen) < 3:                              # hits[c]: every hit of component c + 1 that it could
            c = len(chosen)                                 # still take, among the ranks its kernel is done with
            first = next((h for h in hits[c] if taken.isdisjoint(h[0])), None)
            if first is None: break
            entries, positions, j, e = first
            if comps[c].hit(positions) != (j, e):
                raise RuntimeError(f'component {c + 1}: the kernel reported a subset that does not pass')
            chosen.append((j, entries))
            taken |= set(entries)
            chunk = FIRST_CHUNK
        if len(chosen) == 3: return [j for j, _ in chosen], [subset for _, subset in chosen]
        # The kernel of the component to choose next. That component, and any after it, cannot take a subset with
        # a taken entry: on to the piece of the next rank without one. In rank order these are long runs: the
        # first 1.4 million ranks of level 124 all hold the first entry.
        source = of[len(chosen) + 1]
        at = done[id(source)]
        held = {k for k, entry in enumerate(source.entry) if entry in taken}
        free = _next_free(on_solver.unrank(at, source.n, source.t), source.n, held) if at < source.count else None
        if free is None: return None
        at = max(at, on_solver.rank(free, source.n) // source.piece * source.piece)
        found, scanned = source.scan(comps, at, min(chunk * source.piece, source.count - at))
        for rank, c, ident in found:
            positions = on_solver.unrank(rank, source.n, source.t)
            hits[c].append((comps[c].subset(positions), positions, ident >> 1, -1 if ident & 1 else 1))
        done[id(source)] = at + scanned
        chunk = min(2 * chunk, CHUNK)


def _next_free(positions, n, taken):
    """The first subset in rank order, from `positions` on, with no position in `taken`; None when there is none."""
    t = len(positions)
    i = next((i for i, x in enumerate(positions) if x in taken), None)
    if i is None: return list(positions)
    while i >= 0:                                           # raise position i, the least that works after it
        out, x = list(positions[:i]), positions[i]
        for _ in range(i, t):
            x += 1
            while x in taken: x += 1
            out.append(x)
        if out[-1] < n: return out
        i -= 1
    return None


def solver_nonces(lock, pre, locktime, solver, fig, log=None):
    """(sequence, locktime, j0) of the nonces that pass component 0, from the solver's mode 7 in the order and the
    batches of legacy_four_solver.search; each is checked in Python. fig: nonce_tries, nonce_seconds and runs are
    added to."""
    batch = on_solver.nonce_batch(lock)
    launch = on_solver._launch(solver, batch / lock.chances()[0])
    sequence = 0
    while True:
        hits, (_, seconds) = on_solver.run_nonce(lock, pre, locktime, sequence, SEQ_END - sequence, solver, batch,
                                                 cpu_batch=launch, batch=launch)
        fig['nonce_seconds'] += seconds
        fig['runs'] += 1
        fig['nonce_tries'] += (hits[-1][0] + 1 if hits else SEQ_END) - sequence
        sequence, at = hits[-1][0] + 1 if hits else SEQ_END, locktime
        if sequence >= SEQ_END: sequence, locktime = 0, locktime + 1
        for passing, j, e in hits:
            if on_solver.nonce_hit(lock, pre, passing, at) == (j, e): yield passing, at, j
            elif log: log(f'  a report at sequence {passing} that does not pass in Python: skipped')


def subsets_of(lock, outpoint, cache_bytes=CACHE_BYTES, piece=PIECE):
    """The subset search of a lock funded at `outpoint`: Subsets where the components share a pass, Parts where
    not. ValueError for a lock the kernel does not handle."""
    return (Subsets if fusable(lock) else Parts)(lock, outpoint, cache_bytes, piece=piece)


def prepare(lock, outpoint, cache_bytes=CACHE_BYTES):
    """The subset search of a lock funded at `outpoint`, with its hash states computed as far as the memory goes:
    for search(subsets=...), before the outputs of the spend are known. The states take 32 bytes a subset, 2.33 GB
    at level 124; close() frees them. ValueError for a lock the kernel does not handle."""
    subsets = subsets_of(lock, outpoint, cache_bytes)
    subsets.fill()
    return subsets


def search(lock, outpoint, outputs, solver=None, log=print, locktime=500_000_000, cache_bytes=CACHE_BYTES,
           piece=PIECE, subsets=None, nonce_solver=None):
    """(sequence, locktime, sol, figures), sol as legacy_four_solver.search returns it. solver: the solver's path,
    used only for the subsets of a lock the kernel does not handle; the one built in solver/ by default. subsets:
    what prepare returned for this lock and outpoint; it is left open. nonce_solver: a solver whose mode 7 finds the
    nonces, in place of the kernel in this process."""
    start = time.time()
    own = subsets is None
    if own:
        try:
            subsets = subsets_of(lock, outpoint, cache_bytes, piece)
        except ValueError:
            if nonce_solver: return on_solver.search(lock, outpoint, outputs, nonce_solver, log, locktime)
            return legacy_nonce.search(lock, outpoint, outputs, solver, log, locktime)
    before = subsets.finished
    pre = legacy._Pre(outpoint, outputs)
    fig = dict(nonce_tries=0, nonce_seconds=0.0, nonces=0, subset_hashes=0, cached=0, seconds=0.0, solver=nonce_solver, runs=0)
    if nonce_solver: nonces = solver_nonces(lock, pre, locktime, nonce_solver, fig, log)
    else: nonces = legacy_nonce.nonces(lock, pre, locktime, fig)
    try:
        for sequence, at, j0 in nonces:
            fig['nonces'] += 1
            found = subsets.at(pre, sequence, at)
            if found:
                picks, subs = found
                fig.update(subset_hashes=subsets.finished - before, cached=subsets.cached(), seconds=time.time() - start)
                return sequence, at, dict(pick=[j0] + picks, subs=subs), fig
            if log: log('  a component has no passing subset at this nonce: the next one')
    finally:
        nonces.close()
        if own: subsets.close()


def split_search(lock, outpoint, outputs, nonce_solver, log=print, locktime=500_000_000, cache_bytes=CACHE_BYTES,
                 subsets=None, worker_timeout=120):
    """The search with its two phases on two devices: the nonces from `nonce_solver`, a GPU build of the solver
    (mode 7, in the batches of legacy_four_solver.search), the subsets from the kernels in this process. Same result
    as legacy_four_solver.search. The solver is one process for the whole search (solver.persistent_solver), so its
    CUDA context is made once; the Metal build cannot be kept and starts once a batch of nonces. subsets: what
    prepare returned for this lock and outpoint. A lock the subset kernel does not take is searched on the solver
    alone. Returns (sequence, locktime, sol, figures)."""
    if build_name(nonce_solver) == 'search_metal':
        return search(lock, outpoint, outputs, None, log, locktime, cache_bytes, subsets=subsets, nonce_solver=nonce_solver)
    start = time.monotonic()
    with persistent_solver(nonce_solver, worker_timeout) as worker:
        found = search(lock, outpoint, outputs, None, log, locktime, cache_bytes, subsets=subsets, nonce_solver=nonce_solver)
    found[3].update(seconds=time.monotonic() - start, process_starts=1, worker_requests=worker.requests,
                    worker_request_seconds=worker.request_seconds)
    return found
