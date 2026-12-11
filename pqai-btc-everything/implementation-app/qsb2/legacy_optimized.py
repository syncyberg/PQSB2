"""Legacy PQSB's default CPU search, with bounded hash-prefix reuse.

Nonces are consumed on demand in sequence order. Eligible subset components share
one digest; unequal layouts use one kernel per component. Each kernel reuses fixed
schedules and prefixes of adjacent subsets, without retaining per-subset states.
The reference solver's first-valid, disjoint-subset rule is preserved, and every
selected hit is independently checked in Python.
"""
import ctypes
import functools
import time

from . import kernels, legacy, legacy_four_solver as on_solver, legacy_nonce

PIECE = 1 << 13             # ranks assigned to a worker at a time
FIRST_CHUNK = 16            # pieces in the first call of the kernel for a component; each call after it takes twice
CHUNK = 512                 # as many, up to this: a component's search stops within about as many ranks as it needed
MAX_HITS = 1 << 12


class _Hit(ctypes.Structure):
    _fields_ = [('rank', ctypes.c_uint64), ('comp', ctypes.c_uint32), ('id', ctypes.c_uint32)]


@functools.lru_cache(maxsize=None)
def _library():
    lib = kernels.library('fused_kernel', abi=('fk_abi_version', 2))
    u8, u32, u64, ptr = ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_void_p
    lib.fk_create.restype = ptr
    lib.fk_create.argtypes = [u8, u32, ctypes.POINTER(u32), u32, u32, u32, u32]
    lib.fk_set_table.restype = None
    lib.fk_set_table.argtypes = [ptr, u32, u8, ctypes.POINTER(u32), u32, u8, u8]
    lib.fk_search.restype = u64
    lib.fk_search.argtypes = [ptr, u8, u32, u8, u64, u64, ctypes.POINTER(_Hit), u64]
    lib.fk_destroy.restype = None
    lib.fk_destroy.argtypes = [ptr]
    return lib


def _be(x):
    return x.to_bytes(32, 'big')


def fusable(lock):
    """Whether components 1, 2 and 3 hash the same message for the same deleted entries."""
    return len(set(lock.t)) == 1 and len({lock.seps[i][0] for i in (1, 2, 3)}) == 1


class UnsupportedLayout(ValueError):
    """The native subset kernel cannot represent this script layout."""


class Subsets:
    """A lock/outpoint's tables and fixed schedules. Close after use; not thread-safe.

    components is either (1, 2, 3) for compatible layouts, or a single component.
    """

    def __init__(self, lock, outpoint, threads=0, piece=PIECE, components=(1, 2, 3)):
        kernels.uint32(threads, 'threads')
        kernels.uint32(piece, 'piece', minimum=1)
        if tuple(components) not in ((1,), (2,), (3,), (1, 2, 3)):
            raise ValueError('components must be (1, 2, 3) or one of its members')
        if len(components) > 1 and not fusable(lock):
            raise UnsupportedLayout('components do not share a hash layout')
        self.lock, self.piece, self.components, self.sources = lock, piece, tuple(components), [self]
        self.head = legacy._Pre(outpoint, []).head          # the preimage before the script code
        layout = on_solver.Component(lock, components[0], legacy._Pre(outpoint, []), b'')
        self.n, self.t, self.count, self.entry = layout.n, layout.t, layout.subsets, layout.entry
        code = layout.prefix + layout.base
        pos = (ctypes.c_uint32 * self.n)(*[len(layout.prefix) + p for p in layout.pos])
        self.lib = _library()
        self.kernel = self.lib.fk_create(code, len(code), pos, self.n, self.t, piece, threads)
        if not self.kernel: raise UnsupportedLayout('the script layout is not one the kernel handles')
        try:
            for c in components:
                keys, meta = lock.table(c)
                a, L = on_solver.pr.bounds(lock.D[c])
                ids = (ctypes.c_uint32 * len(keys))(*[2 * j + (e == -1) for j, e in meta])
                self.lib.fk_set_table(self.kernel, c - 1, b''.join(map(_be, keys)), ids, len(keys), _be(a), _be(L))
            self.hits = (_Hit * MAX_HITS)()
            self.finished = 0                                   # subset hashes finished, over all nonces
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.kernel:
            self.lib.fk_destroy(self.kernel)
            self.kernel = None

    def __enter__(self):
        if not self.kernel: raise RuntimeError('subset kernel is closed')
        return self

    def __exit__(self, *_):
        self.close()

    def scan(self, comps, start, count):
        """[(rank, component 0 .. 2, id)] of the ranks start .. start + count - 1 at the nonce of comps, the lock's
        components 1, 2 and 3 there, in rank order; and the number of ranks scanned: fewer than asked for when the
        hits would not fit. Only the components the kernel serves have hits."""
        if not self.kernel: raise RuntimeError('subset kernel is closed')
        if not (0 <= start <= self.count and 0 <= count <= self.count - start):
            raise ValueError('subset range is outside this lock')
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
    """One kernel per component when their subset layouts differ."""

    def __init__(self, lock, outpoint, threads=0, piece=PIECE):
        self.sources = []
        try:
            for c in (1, 2, 3):
                source = Subsets(lock, outpoint, threads, piece, components=(c,))
                self.sources.append(source)
        except BaseException:
            self.close()
            raise

    finished = property(lambda self: sum(source.finished for source in self.sources))

    def close(self):
        for source in self.sources: source.close()

    def __enter__(self):
        for source in self.sources: source.__enter__()
        return self

    def __exit__(self, *_):
        self.close()

    def at(self, pre, sequence, locktime):
        return _choose(self.sources, pre, sequence, locktime)


def _choose(sources, pre, sequence, locktime):
    """The rule of legacy_four_solver.search at a nonce of the spend `pre`, on the hits of the kernels `sources`,
    which between them serve the three components: ([j1, j2, j3], [X1, X2, X3]), or None when a component has no
    subset."""
    lock = sources[0].lock
    if pre.head != sources[0].head: raise ValueError('a spend of another outpoint')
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
        # Continue in rank order. Disjointness is checked when a hit is selected.
        source = of[len(chosen) + 1]
        at = done[id(source)]
        if at >= source.count: return None
        found, scanned = source.scan(comps, at, min(chunk * source.piece, source.count - at))
        for rank, c, ident in found:
            positions = on_solver.unrank(rank, source.n, source.t)
            hits[c].append((comps[c].subset(positions), positions, ident >> 1, -1 if ident & 1 else 1))
        done[id(source)] = at + scanned
        chunk = min(2 * chunk, CHUNK)


def subsets_of(lock, outpoint, threads=0, piece=PIECE):
    """Create an owned subset context. Call close(), or use it as a context manager."""
    return (Subsets if fusable(lock) else Parts)(lock, outpoint, threads, piece)


def search(lock, outpoint, outputs, solver=None, log=print, locktime=500_000_000, threads=0):
    """Return (sequence, locktime, solution, figures), in reference solver order.

    Native resources are owned by this call and freed even on error or cancellation.
    threads=0 uses all CPU cores. solver is only a fallback for unsupported layouts.
    No output-dependent or per-subset state is retained between calls.
    """
    kernels.uint32(threads, 'threads')
    kernels.uint32(locktime, 'locktime')
    start = time.perf_counter()
    try:
        subsets = subsets_of(lock, outpoint, threads)
    except UnsupportedLayout:
        return legacy_nonce.search(lock, outpoint, outputs, solver, log, locktime, threads=threads)
    with subsets:
        pre = legacy._Pre(outpoint, outputs)
        fig = dict(nonce_tries=0, nonce_seconds=0.0, nonces=0, subset_hashes=0, seconds=0.0)
        nonces = legacy_nonce.nonces(lock, pre, locktime, fig, threads=threads)
        try:
            for sequence, at, j0 in nonces:
                fig['nonces'] += 1
                found = subsets.at(pre, sequence, at)
                if found:
                    picks, subs = found
                    fig['subset_hashes'] = subsets.finished
                    result = sequence, at, dict(pick=[j0] + picks, subs=subs), fig
                    break
                if log: log('  a component has no passing subset at this nonce: the next one')
            else:
                raise RuntimeError('the nonce space is exhausted')
        finally:
            nonces.close()
    fig['seconds'] = time.perf_counter() - start
    return result
