"""The search of the legacy lock with four components on a solver that keeps the subsets' hash states: mode 9
(solver/kept.h), on one solver process for the whole search (solver.persistent_solver).

Same inputs and same result as legacy_four_solver.search. The nonces come from the solver's mode 7, a batch a run as
there. The subset search is one pass over the subsets in rank order at each nonce: a subset is hashed once for
components 1, 2 and 3, and the hash state in front of the nonce's blocks stays in the solver's memory (the GPU's, in
the GPU build), so that at the next nonce a subset costs the few blocks that hold the nonce. The solver reports
every hit of the ranks it is asked for; the rule of legacy_four_solver.search is applied to them here: component 1
takes its first passing subset, component 2 its first one that shares no entry with component 1's, component 3 its
first one that shares none with either; a nonce at which one of them has none is dropped. Every hit used is checked
in Python.

The kept states depend on the lock and the outpoint it is funded at, not on the outputs of the spend: `prepared`
computes them ahead and holds the solver for any number of searches at that outpoint.

The pass needs the three components to open the same number of entries, which every level but 140 does. Otherwise
each component has a job of its own and its own kept states, as far as the memory goes: all of components 1 and 2
at level 140 (64 MB and 3.6 GB), and the first ranks of component 3.

Not measured on a GPU: the kernel is the CUDA source's, built and tested here as the CPU build of that source.
"""
from contextlib import contextmanager
import hashlib
import struct
import time

from . import legacy, legacy_four_solver as on_solver
from .legacy import PUSH, SEQ_END
from .solver import _limbs, _run, build_name, default_solver, is_cpu, persistent_solver

MODE_KEPT = 9
CACHE_BYTES = 4 << 30       # the most memory for kept hash states: 32 bytes a subset, 2.33 GB at level 124
PIECE = 1 << 14             # ranks: the solver keeps hash states by whole pieces
FIRST_CHUNK = 64            # pieces in the first request for a component at a nonce; each request after it takes
CHUNK = 1024                # twice as many, up to this: a component's search stops within about as many ranks as it needed
GPU_LAUNCH = 1 << 22        # the most ranks of a launch on a GPU: every thread of a launch does the same work
CPU_LAUNCH = 1 << 16


def fusable(lock):
    """Whether components 1, 2 and 3 hash the same message for the same deleted entries."""
    return len(set(lock.t)) == 1 and len({lock.seps[i][0] for i in (1, 2, 3)}) == 1


class Kept:
    """The subset search of one lock at one outpoint on the solver's mode 9, for any outputs. components: the ones
    one job serves, all three of a lock they can share a pass on, or one. keep: the hash states the solver may
    keep. The states live in the solver's process: the solver has to be the one of a persistent_solver session for
    them to last from one request to the next."""

    def __init__(self, lock, outpoint, solver, keep, components=(1, 2, 3), piece=PIECE):
        assert len(components) == 1 or fusable(lock)
        self.lock, self.solver, self.piece, self.components, self.sources = lock, solver, piece, tuple(components), [self]
        pre = legacy._Pre(outpoint, [])
        self.head = pre.head                                # the preimage before the script code
        self.layout = on_solver.Component(lock, components[0], pre, b'')
        self.n, self.t, self.count, self.entry = self.layout.n, self.layout.t, self.layout.subsets, self.layout.entry
        q, _ = on_solver._post(self.layout)
        nonce_at = len(self.layout.prefix) + len(self.layout.base) - PUSH * self.t      # where the script code ends
        if nonce_at < q: raise ValueError('the nonce lies in front of the blocks every subset shares')
        self.v_free = nonce_at // 64 - q // 64              # blocks from q on that hold script code only
        self.keep = min(keep, self.count)
        what = lock.script + self.layout.prefix + struct.pack('<IIII', components[0], self.t, self.v_free, piece) + bytes(self.entry)
        self.key = int.from_bytes(hashlib.sha256(what).digest()[:8], 'little')
        self.finished = 0                                   # subset hashes finished, over all nonces
        self.kept = 0                                       # hash states the solver keeps, as it last said
        self.requests, self.seconds = 0, 0.0

    def _job(self, comp, comps, start, count, fill=False):
        """A job of mode 9: the job of mode 8 for `comp`, then the key of the kept states, how many to keep and in
        what pieces, whether only to compute them, the blocks no nonce reaches, and for each of components 1, 2 and
        3 its number of scalars (0: not served) with its z0, bounds and scalars."""
        out = bytearray(on_solver.subset_job(comp, start, count))
        out[8:12] = struct.pack('<I', MODE_KEPT)
        out += struct.pack('<QQIII', self.key, self.keep, self.piece, int(fill), self.v_free)
        for c in comps:
            if c is None or c.i not in self.components:
                out += struct.pack('<I', 0)
                continue
            keys = on_solver._keys(self.lock, c.i)
            out += keys[:4] + _limbs(c.z0) + on_solver._bounds(c.D) + keys[4:]
        return bytes(out)

    def _request(self, job):
        args = ['--max-hits', 1 << 30] + ([] if is_cpu(self.solver) else ['--batch', GPU_LAUNCH])
        lines = _run(self.solver, [job], args, CPU_LAUNCH)
        done = next(dict(w.split('=') for w in line[1:]) for line in lines if line and line[0] == 'DONE')
        self.kept = int(done['kept'])
        self.requests += 1
        self.seconds += float(done['seconds'])
        return lines, int(done['searched'])

    def fill(self):
        """Has the solver compute every hash state it may keep. Returns the number kept."""
        ranks = self.count if self.keep >= self.count else self.keep // self.piece * self.piece
        if ranks: self._request(self._job(self.layout, [None, None, None], 0, ranks, fill=True))
        return self.kept

    def cached(self):
        """The hash states kept, as the solver last said."""
        return self.kept

    def close(self):
        pass                                                # the states end with the solver's process

    def scan(self, comps, start, count):
        """[(rank, component 0 .. 2, id)] of the ranks start .. start + count - 1 at the nonce of comps, the lock's
        components 1, 2 and 3 there, in rank order; and the number of ranks scanned. Only the components the job
        serves have hits."""
        lines, searched = self._request(self._job(comps[self.components[0] - 1], comps, start, count))
        if searched != count: raise RuntimeError('the solver ended before the last rank')
        self.finished += count
        hits = [dict(w.split('=') for w in line[1:]) for line in lines if line and line[0] == 'HIT']
        return sorted((int(h['r']), int(h['c']), 2 * int(h['j']) + (h['e'] == '-1')) for h in hits), count

    def at(self, pre, sequence, locktime):
        """([j1, j2, j3], [X1, X2, X3]) at a nonce of the spend `pre`, as legacy_four_solver.search chooses them, or
        None."""
        return _choose(self.sources, pre, sequence, locktime)


def sources_of(lock, outpoint, solver, cache_bytes=CACHE_BYTES, piece=PIECE):
    """[Kept] that between them serve the three components: one where the components share a pass, else one a
    component, the memory for hash states going to them in turn. ValueError for a lock mode 9 does not handle."""
    if fusable(lock): return [Kept(lock, outpoint, solver, cache_bytes // 32, piece=piece)]
    sources = []
    for c in (1, 2, 3):
        sources.append(Kept(lock, outpoint, solver, cache_bytes // 32, (c,), piece))
        cache_bytes -= 32 * min(cache_bytes // 32 // piece * piece, sources[-1].count)
    return sources


def _choose(sources, pre, sequence, locktime):
    """The rule of legacy_four_solver.search at a nonce of the spend `pre`, on the hits of `sources`, which between
    them serve the three components: ([j1, j2, j3], [X1, X2, X3]), or None when a component has no subset."""
    lock = sources[0].lock
    assert pre.head == sources[0].head, 'a spend of another outpoint'
    tail = pre.tail(sequence, locktime)
    comps = [on_solver.Component(lock, i, pre, tail) for i in (1, 2, 3)]
    of = {c: source for source in sources for c in source.components}
    done, chunk = {id(source): 0 for source in sources}, FIRST_CHUNK
    hits, chosen, taken = [[], [], []], [], set()           # taken: the entries of the subsets chosen
    while True:
        while len(chosen) < 3:                              # hits[c]: every hit of component c + 1 that it could
            c = len(chosen)                                 # still take, among the ranks its source is done with
            first = next((h for h in hits[c] if taken.isdisjoint(h[0])), None)
            if first is None: break
            entries, positions, j, e = first
            if comps[c].hit(positions) != (j, e):
                raise RuntimeError(f'component {c + 1}: the solver reported a subset that does not pass')
            chosen.append((j, entries))
            taken |= set(entries)
            chunk = FIRST_CHUNK
        if len(chosen) == 3: return [j for j, _ in chosen], [subset for _, subset in chosen]
        # The source of the component to choose next. That component, and any after it, cannot take a subset with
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


def _search(sources, lock, outpoint, outputs, solver, log, locktime):
    """The search on sources that a session of the solver holds. Returns (sequence, locktime, sol, figures)."""
    start = time.monotonic()
    pre = legacy._Pre(outpoint, outputs)
    before = [(s.finished, s.requests, s.seconds) for s in sources]
    fig = dict(nonce_tries=0, nonce_seconds=0.0, nonces=0, subset_hashes=0, cached=0, seconds=0.0, solver=solver, runs=0)
    nonces = solver_nonces(lock, pre, locktime, solver, fig, log)
    try:
        for sequence, at, j0 in nonces:
            fig['nonces'] += 1
            found = _choose(sources, pre, sequence, at)
            if found:
                picks, subs = found
                now = [(s.finished, s.requests, s.seconds) for s in sources]
                fig.update(subset_hashes=sum(n[0] - b[0] for n, b in zip(now, before)), cached=sum(s.cached() for s in sources),
                           subset_requests=sum(n[1] - b[1] for n, b in zip(now, before)),
                           subset_seconds=sum(n[2] - b[2] for n, b in zip(now, before)), seconds=time.monotonic() - start)
                return sequence, at, dict(pick=[j0] + picks, subs=subs), fig
            if log: log('  a component has no passing subset at this nonce: the next one')
    finally:
        nonces.close()


def _solver(solver):
    solver = solver or on_solver.default_legacy_solver() or default_solver()
    if not solver: raise SystemExit('no solver to search with: run solver/build.sh')
    if build_name(solver) == 'search_metal': raise ValueError('the Metal build has no mode 9, and cannot be kept running')
    return solver


def search(lock, outpoint, outputs, solver=None, log=print, locktime=500_000_000, cache_bytes=CACHE_BYTES, piece=PIECE,
           worker_timeout=120):
    """(sequence, locktime, sol, figures), sol as legacy_four_solver.search returns it, on one solver process: mode 7
    for the nonces, mode 9 for the subsets. solver: a CPU or CUDA build; the one built in solver/ by default.
    cache_bytes: the memory for kept hash states, the GPU's in the GPU build. A lock mode 9 does not handle is
    searched as legacy_four_solver.search does, on the same process."""
    solver = _solver(solver)
    start = time.monotonic()
    with persistent_solver(solver, worker_timeout) as worker:
        try:
            sources = sources_of(lock, outpoint, solver, cache_bytes, piece)
        except ValueError:
            found = on_solver.search(lock, outpoint, outputs, solver, log, locktime)
        else:
            found = _search(sources, lock, outpoint, outputs, solver, log, locktime)
    found[3].update(seconds=time.monotonic() - start, process_starts=1, worker_requests=worker.requests,
                    worker_request_seconds=worker.request_seconds)
    return found


class Prepared:
    """What `prepared` gives: searches of one lock at one outpoint, on a solver that holds its hash states."""

    def __init__(self, lock, outpoint, solver, sources, worker):
        self.lock, self.outpoint, self.solver, self.sources, self.worker = lock, outpoint, solver, sources, worker

    def cached(self):
        return sum(source.cached() for source in self.sources)

    def search(self, outputs, log=print, locktime=500_000_000):
        """(sequence, locktime, sol, figures) of a spend with these outputs."""
        found = _search(self.sources, self.lock, self.outpoint, outputs, self.solver, log, locktime)
        found[3].update(process_starts=0, worker_requests=self.worker.requests)
        return found


@contextmanager
def prepared(lock, outpoint, solver=None, cache_bytes=CACHE_BYTES, piece=PIECE, worker_timeout=120):
    """A solver process with the hash states of a lock funded at `outpoint` computed as far as the memory goes,
    before the outputs of the spend are known: `with prepared(lock, outpoint) as p: p.search(outputs)`, any number
    of times. The states take 32 bytes a subset, 2.33 GB at level 124, and end with the session. ValueError for a
    lock mode 9 does not handle."""
    solver = _solver(solver)
    sources = sources_of(lock, outpoint, solver, cache_bytes, piece)
    with persistent_solver(solver, worker_timeout) as worker:
        for source in sources: source.fill()
        yield Prepared(lock, outpoint, solver, sources, worker)
