"""The P2WSH lock's search on the solver in solver/ (GPU, or the CPU build of the same code).

A job holds the h + 1 BIP 143 preimages D_0 .. D_h of one transaction, cut so that the solver hashes only the block
with the locktime; the openings' scalars, sorted with their signs; and for each position its two digests and the
bounds of T's exact length. The solver varies the locktime and reports the locktimes at which every position has an
opening, each used once. The host checks every report again in Python. The job format is the solver's mode 4.
"""
import math
import os
import platform
import struct
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar

from . import check, predicate as pr
from .tx import SEQ_NO_RELATIVE

N = pr.N
MAGIC = b'QSBJOB3\0'
LOCKTIME_START, LOCKTIME_COUNT = 500_000_000, 1 << 29
FULL_LOAD_BATCH = 1 << 24          # the most tries of one launch on a GPU: an RTX 5090 stays near full load
CPU_FULL_BATCH = 1 << 20           # the most tries of one launch of a CPU build, for this lock's search
MIN_LAUNCH = 256                   # the fewest tries of a launch: the solver keeps at most 256 hits a launch
GPU_LAUNCH_WORTH = 1 << 16         # tries that the fixed cost of two launches is taken to be worth on a GPU [estimate]
CPU_LAUNCH_WORTH = 1 << 14         # the same for a CPU build: a launch starts its workers again, about 2.5 ms on 4 cores,
                                   # 4,000 tries of mode 8 and 14,000 of modes 4 and 7 [measured]
PICK_TRIES = 1 << 30               # a SegWit search expected to take fewer tries does not time two builds first (segwit_solver)
PICK_SECONDS = 0.5                 # about the time each of two builds is run for when they are compared
JOBS_A_RUN = 32                    # the most job files, one a sequence number, in one run on a GPU
HERE = os.path.dirname(os.path.abspath(__file__))
SOLVER_DIR = os.path.join(os.path.dirname(HERE), 'solver')

_K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]
_M = 0xffffffff


def _compress(s, block, rounds=64):
    """The working variables after `rounds` rounds of one block from the state s. The rotations are written out, and
    a term may keep bits above the 32nd until the sum is cut: a call for each rotation took a third of the time."""
    w = list(struct.unpack('>16I', block)) if rounds == 64 else list(struct.unpack(f'>{rounds}I', block[:4 * rounds]))
    for i in range(16, rounds):
        x, y = w[i - 15], w[i - 2]
        w.append((w[i - 16] + ((x >> 7 | x << 25) ^ (x >> 18 | x << 14) ^ (x >> 3)) + w[i - 7]
                  + ((y >> 17 | y << 15) ^ (y >> 19 | y << 13) ^ (y >> 10))) & _M)
    a, b, c, d, e, f, g, h = s
    for k, x in zip(_K, w):
        t1 = h + ((e >> 6 | e << 26) ^ (e >> 11 | e << 21) ^ (e >> 25 | e << 7)) + (g ^ (e & (f ^ g))) + k + x
        t2 = ((a >> 2 | a << 30) ^ (a >> 13 | a << 19) ^ (a >> 22 | a << 10)) + ((a & b) | (c & (a | b)))
        h, g, f, e, d, c, b, a = g, f, e, (d + t1) & _M, c, b, a, (t1 + t2) & _M
    return a, b, c, d, e, f, g, h


def sha256_midstate(data):
    """The SHA-256 state after `data`, whose length is a multiple of 64."""
    s = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
    for off in range(0, len(data), 64):
        s = [(x + y) & _M for x, y in zip(s, _compress(s, data[off:off + 64]))]
    return s


def _limbs(v):
    return struct.pack('<4Q', *[(v >> (64 * i)) & 0xffffffffffffffff for i in range(4)])


def _digest_block(pre):
    """One digest: the hash state in front of the block with the locktime, and the working variables after the rounds
    of that block that come before the locktime's word."""
    cut = (len(pre) - 8) // 64 * 64
    mid, at = sha256_midstate(pre[:cut]), len(pre) - 8 - cut
    return (struct.pack('<8I', *mid) + struct.pack('<QII', len(pre), len(pre) - cut, at)
            + struct.pack('<8I', *_compress(mid, pre[cut:], at // 4)) + pre[cut:])


def job(lock, tx, amount, start=LOCKTIME_START, count=LOCKTIME_COUNT):
    """Job bytes for one transaction (its sequence number fixed), over `count` locktimes from `start`."""
    order = sorted(range(lock.h), key=lambda i: lock.D[i])                  # the strict positions first
    out = MAGIC + struct.pack('<4I', 4, 1, 0, 1) + bytes(200) + struct.pack('<IIQ', lock.h, start, count)
    out += struct.pack('<II', lock.n, 1 | 4 | 8)                            # one scalar, digests shared, k = (q + 1) / 2
    out += b''.join(_limbs(x) for x in lock.s) + _limbs(pr.KINV)
    targets = sorted((v % N, j) for j, x in enumerate(lock.s) for v in (x, -x))
    out += struct.pack('<I', len(targets)) + b''.join(_limbs(v) + struct.pack('<I', j) for v, j in targets)
    out += struct.pack('<I', lock.h + 1)
    for i in order:
        a, L = pr.bounds(lock.D[i])
        out += _limbs(L) + _limbs(a - 1) + struct.pack('<II', i, i + 1)
    return out + b''.join(_digest_block(tx.bip143_preimage(0, lock.script[at:], amount)) for at in lock.codes)


def default_solver():
    """The GPU build if there is one (search_metal on an Apple silicon Mac, search with CUDA); else the CPU build with
    the SHA-256 instructions (search_armsha_cpu on 64-bit ARM, search_shani_cpu on x86-64 with the SHA extensions);
    else the CPU build."""
    for name in ('search_metal', 'search', 'search_armsha_cpu', 'search_shani_cpu', 'search_cpu'):
        path = check.binary_in(SOLVER_DIR, name)
        if path: return path
    return None


def segwit_solver(lock, log=None, always=False):
    """The solver a SegWit search uses when none is named: default_solver, except where a GPU build and a CPU build with
    the SHA-256 instructions are both built. Which of the two is faster depends on the machine: on a MacBook M3
    search_armsha_cpu makes 85 million tries a second on the lock with tags and search_metal 57 million
    (benchmarks/macbook-m3-hybrid.md), and a large GPU is far ahead of any CPU. So each is run on this lock for about
    PICK_SECONDS (rate) and the faster one is taken. A search expected to take under PICK_TRIES tries is over in
    seconds on either build and is not worth the two runs: it takes default_solver, unless `always`."""
    gpu, cpu = (next(filter(None, (check.binary_in(SOLVER_DIR, n) for n in names)), None)
                for names in (('search_metal', 'search'), ('search_armsha_cpu', 'search_shani_cpu')))
    if not (gpu and cpu) or not always and lock.owner_tries() < PICK_TRIES: return default_solver()
    got = {}
    for path in (gpu, cpu):
        tries, secs = rate(lock, path, PICK_SECONDS)
        got[path] = tries / secs if secs > 0 else 0.0
    best = max((gpu, cpu), key=got.get)                                 # level: the GPU build, as default_solver has it
    if log:
        log(f'  {os.path.basename(gpu)} {got[gpu]:,.0f} and {os.path.basename(cpu)} {got[cpu]:,.0f} tries a second on this '
            f'lock, each run for about {PICK_SECONDS} s: {os.path.basename(best)} searches')
    return best


def cpu_has_sha():
    """Whether this CPU has the SHA-256 instructions (x86-64's SHA extensions, ARMv8's sha2). Python's hashlib uses
    them where they are, so there the CPU build without them (search_cpu) hashes more slowly than Python."""
    if sys.platform == 'darwin':
        if platform.machine() == 'arm64': return True
        try:
            out = subprocess.run(['sysctl', '-n', 'machdep.cpu.leaf7_features'], capture_output=True, text=True).stdout
        except OSError:
            return False
        return 'SHA' in out.split()
    try:
        with open('/proc/cpuinfo') as f: words = set(f.read().split())
    except OSError:
        return False
    return 'sha_ni' in words or 'sha2' in words


def build_name(path):
    return os.path.basename(path).lower().removesuffix('.exe')


def is_cpu(solver):
    return build_name(solver).endswith('_cpu')


def launch_tries(expected, solver, most):
    """The tries of one launch (--batch) for a search expected to end after `expected` tries: a power of two from
    MIN_LAUNCH to `most`.

    A run stops only at the end of a launch, so about half a launch is tried past the hit; and each launch has a
    fixed cost, worth c tries. With launches of b tries a search of E tries loses about b / 2 + c E / b of them:
    least at b = sqrt(2 c E). 2 c is CPU_LAUNCH_WORTH or GPU_LAUNCH_WORTH. For a search that may end without a hit,
    E is the tries to a hit, 1 / p: without a hit nothing is tried past it. On a GPU a search of 2^32 tries or more
    keeps launches of `most`, and a search of 2^22 tries takes launches of 2^19. The first hit does not depend on
    the size: launches follow one another in order, and the solver sorts the hits of a launch."""
    worth = CPU_LAUNCH_WORTH if is_cpu(solver) else GPU_LAUNCH_WORTH
    return max(MIN_LAUNCH, min(most, 1 << round(math.log2(max(1.0, expected) * worth) / 2)))


_job_dir = ContextVar('signing_job_dir', default=None)


@contextmanager
def signing_jobs(lock_path):
    """Called under the per-lock signing reservation. Only clean files belonging to this lock."""
    directory = lock_path + '.jobs'
    os.makedirs(directory, mode=0o700, exist_ok=True)
    for entry in os.scandir(directory):
        if entry.name.endswith('.qsbjob') and entry.is_file(follow_symlinks=False):
            os.unlink(entry.path)
    token = _job_dir.set(directory)
    try:
        yield
    finally:
        _job_dir.reset(token)
        try: os.rmdir(directory)
        except OSError: pass  # interrupted writes are cleaned under the same reservation next time


def _exit_on_signal(*_):
    sys.exit(143)


@contextmanager
def _stop_as_exit():
    """While the solver runs, a stop asked of this process (SIGTERM, or the terminal closed) ends it as an exit does:
    subprocess.run then stops the solver, and the job files, which hold secrets, are removed. The handlers are set for
    this time only, and put back after. They must never be set while the Python search forks its worker processes: a
    worker that inherits a handler written in Python cannot always be stopped by its pool, and the search then hangs."""
    held = {}
    if os.name == 'posix' and threading.current_thread() is threading.main_thread():
        for name in ('SIGTERM', 'SIGHUP'):
            held[getattr(signal, name)] = signal.signal(getattr(signal, name), _exit_on_signal)
    try:
        yield
    finally:
        for sig, before in held.items(): signal.signal(sig, before)


_worker = ContextVar('legacy_solver_worker', default=None)


@contextmanager
def persistent_solver(solver, timeout=120):
    """One serial CPU/CUDA worker for a Legacy search; always reap it on exit."""
    from .worker import Worker
    if _worker.get() is not None:
        raise RuntimeError('Nested persistent solver sessions are not supported')
    if build_name(solver) == 'search_metal':
        raise ValueError('The persistent solver supports CPU/CUDA builds only')
    with _stop_as_exit(), Worker(solver, timeout) as worker:
        token = _worker.set(worker)
        try:
            yield worker
        finally:
            _worker.reset(token)


_cpu_threads = ContextVar('solver_cpu_threads', default=None)     # set by hybrid.py only (--cpu-threads); None: every core


def _command(solver, names, args, cpu_batch):
    """The solver's command line over these job files: a CPU build also takes its threads, one a core unless
    hybrid.py set another number, and the tries of a launch."""
    cmd = [solver] + names + [str(a) for a in args]
    if is_cpu(solver): cmd += ['--threads', str(_cpu_threads.get() or os.cpu_count() or 1), '--batch', str(cpu_batch)]
    return cmd


def _run(solver, jobs, args, cpu_batch=1024):
    with _stop_as_exit():
        return _run_jobs(solver, jobs, args, cpu_batch)


def _run_jobs(solver, jobs, args, cpu_batch):
    names = []
    try:
        for b in jobs:
            with tempfile.NamedTemporaryFile(dir=_job_dir.get(), suffix='.qsbjob', delete=False) as f:
                names.append(f.name)
                f.write(b)
        cmd = _command(solver, names, args, cpu_batch)
        worker = _worker.get()
        if worker is not None:
            if os.path.realpath(solver) != worker.solver:
                raise ValueError('A session cannot switch solver executables')
            return worker.run(cmd[1:])
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0: raise RuntimeError(f'solver failed ({p.returncode}): {p.stderr.strip()}')
        return [line.split() for line in p.stdout.splitlines()]
    finally:
        for n in names: os.unlink(n)


def _run_until(solver, jobs, args, cpu_batch, accept):
    """One run of the solver over these jobs, its reports read as they come: accept(k, fields) is called for every HIT
    of job k (counted from 0), in the solver's order, and the first answer that is not None stops the solver there.
    Returns (answer, searched, seconds). A run that ends by itself gives (None, the tries and the seconds of its DONE
    record). A stopped solver prints no DONE: searched is then None, and seconds is the time from the line the solver
    writes to stderr as its search starts, where its own clock starts, to the accepted report.

    The solver writes the reports of a launch when the launch ends, so a report that is refused costs no start of the
    solver: the search goes on in the same run, at the locktimes after it. The job files are removed and the solver is
    gone on every way out, as with _run."""
    names, p, err = [], None, {'at': None, 'tail': []}

    def drain():
        for line in p.stderr:
            if err['at'] is None and line.startswith('search, '): err['at'] = time.monotonic()
            err['tail'] = (err['tail'] + [line.strip()])[-6:]
    with _stop_as_exit():
        try:
            for b in jobs:
                with tempfile.NamedTemporaryFile(dir=_job_dir.get(), suffix='.qsbjob', delete=False) as f:
                    names.append(f.name)
                    f.write(b)
            cmd = _command(solver, names, args, cpu_batch)
            t0 = time.monotonic()
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
            reader = threading.Thread(target=drain, daemon=True); reader.start()
            k, done = 0, None
            for line in p.stdout:
                w = line.split()
                if not w: continue
                if w[0] == 'JOB': k = int(w[1])
                elif w[0] == 'DONE': done = dict(x.split('=') for x in w[1:])
                elif w[0] == 'HIT':
                    got = accept(k, dict(x.split('=') for x in w[1:]))
                    if got is not None:
                        at = time.monotonic()
                        return got, None, at - (err['at'] if err['at'] is not None else t0)
            code = p.wait(); reader.join()
            if code != 0: raise RuntimeError(f'solver failed ({code}): ' + ' '.join(err['tail']))
            if done is None: raise RuntimeError('the solver ended without its DONE record')
            return None, int(done['searched']), float(done['seconds'])
        finally:
            if p is not None:
                if p.poll() is None:
                    p.terminate()
                    try: p.wait(5)
                    except subprocess.TimeoutExpired: p.kill(); p.wait()
                for pipe in (p.stdout, p.stderr):
                    try: pipe.close()
                    except (OSError, ValueError): pass
            for n in names: os.unlink(n)


def rate(lock, solver, seconds=4.0):
    """(tries, seconds in the solver) of the signer's search on this solver over about `seconds`: jobs over the
    locktimes of a few sequence numbers at one transaction, sized after a short first run. At a level's real lengths
    hits are rare, so nearly every try is a full one."""
    from .tx import Tx, Input
    tx = Tx(2, 0); tx.inputs.append(Input('ab' * 32, 0)); tx.outputs.append((45_000, b'\x00\x14' + bytes(20)))
    args = ['--max-hits', 1 << 30] + ([] if is_cpu(solver) else ['--batch', FULL_LOAD_BATCH])
    count = 1 << 20 if is_cpu(solver) else 1 << 26
    while True:
        jobs = []
        for k in range(min(-(-count // LOCKTIME_COUNT), 200)):          # the solver takes up to 256 job files
            tx.inputs[0].sequence = SEQ_NO_RELATIVE | (k + 1)
            jobs.append(job(lock, tx, 50_000, count=min(count, LOCKTIME_COUNT)))
        tries = secs = 0
        for line in _run(solver, jobs, args, cpu_batch=1 << 20):
            if line and line[0] == 'DONE':
                d = dict(w.split('=') for w in line[1:]); tries += int(d['searched']); secs += float(d['seconds'])
        if secs >= seconds / 2 or len(jobs) >= 200: return tries, secs
        count = int(count * min(64, max(2, seconds / max(secs, 1e-3))))


def search(lock, tx, amount, solver, group=None, log=None):
    """The signer's search on the solver: a run takes `group` sequence numbers, one job each, over 2^29 locktimes.
    On a GPU a run takes the sequence numbers that hold four times the expected tries, at most JOBS_A_RUN: a job
    costs milliseconds to write, and one job is enough for a level whose search rarely leaves its first sequence
    number. The tries of a launch come from the expected tries (launch_tries). Neither changes the order of the
    tries. Every hit is checked in Python, as it comes (_run_until): the solver reports every locktime at which each
    position has an opening, and the lock may still refuse it (the entries must be distinct, and for the locks with
    pins or tags these must be met within the cutoff: about 4 reports in 10 are refused for the lock with pins, and
    most of them for the lock with tags). A refused report does not end the run: the solver goes on to the locktimes
    after it, and is stopped at the first report that passes. Stopped at its first report, as it was, it left the rest
    of its sequence numbers and had to be started again for each report refused: 3 to 5 starts a spend of the lock
    with tags [measured, levels 64, 72 and 77 on a CPU build], each with a GPU build's start to pay.

    Sets the sequence number and locktime on tx; returns (solution, tries, seconds). The tries are those of every
    launch up to the one with the solution, in the order searched, as the solver's own count would be had it stopped
    there; the seconds of the last run are measured here, from the start of the solver's search to the solution."""
    expected = lock.owner_tries()
    group = group or (1 if is_cpu(solver) else max(1, min(JOBS_A_RUN, math.ceil(4 * expected / LOCKTIME_COUNT))))
    batch = launch_tries(expected, solver, CPU_FULL_BATCH if is_cpu(solver) else FULL_LOAD_BATCH)
    args = ['--max-hits', 1 << 30] + ([] if is_cpu(solver) else ['--batch', batch])
    tries = seconds = 0; first = 1

    def accept(k, d):
        lt = int(d['b'])
        tx.inputs[0].sequence = SEQ_NO_RELATIVE | (first + k); tx.locktime = lt
        sol = lock.try_tx(tx, amount)
        if sol and lock.items_ok(tx, amount, sol): return sol, k, lt
        if log: log(f'  a report at sequence {first + k}, locktime {lt} that does not pass in Python: skipped')
    while True:
        jobs = []
        for seq in range(first, first + group):
            tx.inputs[0].sequence = SEQ_NO_RELATIVE | seq
            jobs.append(job(lock, tx, amount))
        got, searched, secs = _run_until(solver, jobs, args, batch, accept)
        seconds += secs
        if got:
            sol, k, lt = got                               # the jobs before k whole, and job k's launches up to this one
            tries += k * LOCKTIME_COUNT + min(LOCKTIME_COUNT, -(-(lt - LOCKTIME_START + 1) // batch) * batch)
            return sol, tries, seconds
        tries += searched
        if log: log(f'  {tries:,} tries in {seconds:,.0f} s, sequence numbers to {first + group - 1}')
        first += group
