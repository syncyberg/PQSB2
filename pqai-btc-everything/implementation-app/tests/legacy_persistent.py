#!/usr/bin/env python3
"""Tests of the solver that stays running for one legacy search (qsb2/worker.py, solver/worker.h, --persistent-solver):
python3 tests/legacy_persistent.py [--solver PATH]. No node; needs a CPU build of the solver (solver/build.sh), or
with --solver the CUDA build on a machine with a GPU, which also runs the tests of the tiles.

The same executable is run both ways: started once for each request, as every other search here starts it, and as
one worker that takes the requests one after another. The records have to be the same, seconds aside.

1. Modes 7 and 8 over ranges, options and several jobs in a request: the same records, the hits those of Python, one
   process for all of them. The lanes of a CPU build do not carry over from one request to the next.
2. A whole search with persistent=True: the same nonce, scalars and subsets, one process, and a transaction the
   model accepts; through the command line's builder as well.
3. What a worker refuses: frames that are not requests, another number of CPU threads, a second session inside one.
4. No worker and no job file is left after a failed job, an exception in the caller, a request that times out, a
   worker that ends or answers out of turn, or SIGTERM.
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import platform
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from qsb2 import legacy, legacy_four as four, legacy_four_solver as f4, model, solver  # noqa: E402
from qsb2.script import parse, push_value  # noqa: E402

_cpu = APP / 'solver' / ('search_armsha_cpu' if platform.machine() in ('arm64', 'aarch64') else 'search_cpu')
ONE_SHOT = WORKER = str(_cpu) if _cpu.exists() else None       # the build under test, started both ways


def records(lines):
    return [[word for word in line if not word.startswith('seconds=')] for line in lines]


class WorkerTests(unittest.TestCase):
    request_cases = 0

    @classmethod
    def setUpClass(cls):
        cls.locks = {level: four.Lock.level(level, (59,) * 4) for level in (124, 140)}
        cls.pre = legacy._Pre(('a4' * 32, 0), [(45_000, b'\x00\x14' + bytes(range(20)))])

    @contextmanager
    def jobs(self):
        with tempfile.TemporaryDirectory() as directory:
            token = solver._job_dir.set(directory)
            try:
                yield Path(directory)
            finally:
                solver._job_dir.reset(token)
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_modes_ranges_options_and_job_transitions(self):
        cases = []
        for level, lock in self.locks.items():
            lt = 600_000_000 + level
            nonce = f4.nonce_job(lock, self.pre, lt, 11, 512)
            cases.append(([nonce], ['--max-hits', 1 << 30], None))
            cases.append(([nonce], ['--from', 7, '--limit', 83, '--max-hits', 1 << 30], None))
            expected = {(sq, *f4.nonce_hit(lock, self.pre, sq, lt)) for sq in range(11, 523)
                        if f4.nonce_hit(lock, self.pre, sq, lt) is not None}
            baseline, _ = f4.run_nonce(lock, self.pre, lt, 11, 512, ONE_SHOT,
                                        max_hits=1 << 30, cpu_batch=128, batch=128)
            self.assertEqual(set(baseline), expected)
            for i in (1, 2, 3):
                comp = f4.Component(lock, i, self.pre, self.pre.tail(17, lt),
                                    set(range(1, 1 + sum(lock.t[:i - 1]))))
                for start in (0, comp.subsets // 2, comp.subsets - 257):
                    job = f4.subset_job(comp, start, 257)
                    want = {(r, *comp.hit(comp.unrank(r))) for r in range(start, start + 257)
                            if comp.hit(comp.unrank(r)) is not None}
                    cases.append(([job], ['--max-hits', 1 << 30, '--run', 1], want))
                    cases.append(([job], ['--max-hits', 1 << 30, '--run', 16], want))
                    cases.append(([job], ['--from', 2, '--limit', 59, '--max-hits', 1], None))
                # Make the first job empty and the second a hit; exercise JOB transitions.
                miss = next(r for r in range(100) if comp.hit(comp.unrank(r)) is None)
                hit = next(r for r in range(100) if comp.hit(comp.unrank(r)) is not None)
                cases.append(([f4.subset_job(comp, miss, 1), f4.subset_job(comp, hit, 1)],
                              ['--max-hits', 1], None))
            cases.append(([nonce], ['--max-hits', 1], None))  # Return from mode 8 to mode 7.
        with self.jobs():
            # The executable started once for each request, outside the worker's session.
            reference = [records(solver._run(ONE_SHOT, jobs, args + ['--batch', 128], 128))
                         for jobs, args, _ in cases]
            with solver.persistent_solver(WORKER) as worker:
                pid = worker.process.pid
                for index, ((jobs, args, want), ref) in enumerate(zip(cases, reference)):
                    with self.subTest(case=index):
                        got = solver._run(WORKER, jobs, args + ['--batch', 128], 128)
                        self.assertEqual(records(got), ref)
                        if want is not None:
                            hits = {(int(d['r']), int(d['j']), int(d['e'])) for d in f4._fields(got)}
                            self.assertEqual(hits, want)
                        self.assertEqual(worker.process.pid, pid)
                self.assertEqual(worker.requests, len(cases))
            self.assertEqual(worker.process.returncode, 0)
        self.__class__.request_cases = len(cases)

    def test_cpu_lane_defaults_do_not_leak(self):
        if not solver.is_cpu(WORKER):
            self.skipTest('CPU lane options do not apply to a CUDA build')
        lock = self.locks[124]
        jobs = [f4.nonce_job(lock, self.pre, 600_000_124, 0, 512)]
        options = [['--lanes', n, '--max-hits', 1 << 30] for n in (0, 1, 4, 8, 16)] + [['--max-hits', 1]]
        with self.jobs():
            refs = [records(solver._run(ONE_SHOT, jobs, args, 128)) for args in options]
            with solver.persistent_solver(WORKER):
                for args, ref in zip(options, refs):
                    self.assertEqual(records(solver._run(WORKER, jobs, args, 128)), ref)

    def test_cuda_tiles_and_repeated_state(self):
        if solver.is_cpu(WORKER):
            self.skipTest('CUDA tile kernels require a GPU; CPU evidence does not cover them')
        cases = []
        for level in (124, 140):
            lock = four.Lock.level(level, (57,) * 4)
            for i in (1, 2, 3):
                comp = f4.Component(lock, i, self.pre, self.pre.tail(31, 600_000_000 + level),
                                    set(range(1, 1 + sum(lock.t[:i - 1]))))
                count = min(1 << 21, comp.subsets - 257)
                cases.append((comp, [f4.subset_job(comp, 257, count)]))
        options = ['--max-hits', 1 << 30, '--batch', 1 << 21]
        refs = [records(solver._run(ONE_SHOT, jobs, options)) for _, jobs in cases]
        with self.jobs(), solver.persistent_solver(WORKER):
            for (comp, jobs), ref in list(zip(cases, refs)) * 2:
                got = solver._run(WORKER, jobs, options)
                self.assertEqual(records(got), ref)
                for hit in f4._fields(got):
                    self.assertEqual(comp.hit(comp.unrank(int(hit['r']))), (int(hit['j']), int(hit['e'])))

    def test_cpu_thread_reconfiguration_is_rejected(self):
        if not solver.is_cpu(WORKER):
            self.skipTest('The fixed CPU scratch-space allocation does not apply to CUDA')
        lock = self.locks[124]
        comp = f4.Component(lock, 1, self.pre, self.pre.tail(17, 600_000_124))
        jobs = [f4.subset_job(comp, 0, 4096)]
        token = solver._cpu_threads.set(1)
        try:
            with self.jobs(), solver.persistent_solver(WORKER) as worker:
                solver._run(WORKER, jobs, ['--max-hits', 1, '--lanes', 4], 128)
                solver._cpu_threads.set(4)
                with self.assertRaises(RuntimeError):
                    solver._run(WORKER, jobs, ['--max-hits', 1, '--lanes', 4], 128)
                self.assertIsNotNone(worker.process.poll())
        finally:
            solver._cpu_threads.reset(token)

    def test_cli_entry_and_conflicting_backends(self):
        from qsb2 import cli
        lock = self.locks[124]
        outpoint, outputs = ('ed' * 32, 0), [(45_000, b'\x00\x14' + bytes(20))]
        tx, _ = cli.legacy_build_spend(lock, outpoint, outputs, how=WORKER, persistent=True, log=lambda _: None)
        self.assertEqual(tx.search_figures['process_starts'], 1)
        with self.assertRaises(ValueError):
            cli.legacy_build_spend(lock, outpoint, outputs, how='python', persistent=True)
        with self.assertRaises(ValueError):
            cli.legacy_build_spend(lock, outpoint, outputs, pair={'gpu': WORKER}, persistent=True)

    def test_complete_search_and_final_witness(self):
        for level in (124, 140):
            lock = four.Lock.level(level, (58,) * 4)
            outpoint = ('ce' * 32, level)
            outputs = [(45_000, b'\x00\x14' + bytes(range(20)))]
            with self.jobs():
                baseline = f4.search(lock, outpoint, outputs, ONE_SHOT, log=None)
                patched = f4.search(lock, outpoint, outputs, WORKER, log=None, persistent=True)
            self.assertEqual(baseline[:3], patched[:3])
            self.assertEqual(patched[3]['process_starts'], 1)
            self.assertGreaterEqual(patched[3]['worker_requests'], 4)
            final = []
            for seq, lt, solution, _ in (baseline, patched):
                tx = legacy.spend_tx(outpoint, seq, lt, outputs)
                tx.inputs[0].script_sig = lock.script_sig(tx, solution)
                stack = [push_value(op, data) for op, data in parse(tx.inputs[0].script_sig)]
                self.assertTrue(model.run(lock.script, stack, tx, 0)[0])
                altered = legacy.spend_tx(outpoint, seq, lt, [(44_999, outputs[0][1])])
                altered.inputs[0].script_sig = tx.inputs[0].script_sig
                self.assertFalse(model.run(lock.script, stack, altered, 0)[0])
                final.append(tx.serialize())
            self.assertEqual(final[0], final[1])

    def test_native_protocol_rejects_bad_frames(self):
        frames = [b'\x01', struct.pack('<I', 289), struct.pack('<II', 1, 4097),
                  struct.pack('<II', 1, 3) + b'a\0b', struct.pack('<II', 1, 2) + b'xx',
                  struct.pack('<II', 1, 8) + b'--worker']
        for frame in frames:
            with self.subTest(frame_length=len(frame)):
                p = subprocess.run([WORKER, '--worker'], input=frame, capture_output=True, timeout=5)
                self.assertNotEqual(p.returncode, 0)
                self.assertNotIn(b'END ', p.stdout)
        p = subprocess.run([WORKER, '--worker'], input=b'', capture_output=True, timeout=5)
        self.assertEqual((p.returncode, p.stdout), (0, b'READY QSB1\n'))

    def test_invalid_job_and_exceptions_reap_worker(self):
        with self.jobs():
            with self.assertRaises(RuntimeError):
                with solver.persistent_solver(WORKER) as worker:
                    solver._run(WORKER, [b'truncated'], [], 128)
            self.assertIsNotNone(worker.process.poll())
            with self.assertRaises(ValueError):
                with solver.persistent_solver(WORKER) as worker:
                    raise ValueError('An interrupted caller')
            self.assertIsNotNone(worker.process.poll())
            self.assertIsNone(solver._worker.get())

    def test_timeout_eof_and_invalid_response_cleanup(self):
        for action, exception in [('time.sleep(10)', TimeoutError), ('sys.exit(2)', RuntimeError),
                                  ('print("END 1 0", flush=True); time.sleep(10)', RuntimeError),
                                  ('print("END 999 0", flush=True); time.sleep(10)', RuntimeError)]:
            with self.subTest(action=action), tempfile.TemporaryDirectory() as directory, self.jobs():
                fake = Path(directory) / 'fake_cpu'
                fake.write_text('#!/usr/bin/env python3\nimport os,sys,time\n'
                                'sys.stderr.write("x" * 131072); sys.stderr.flush()\n'
                                'print("READY QSB1", flush=True)\nos.read(0, 4)\n' + action + '\n')
                fake.chmod(0o700)
                with solver.persistent_solver(str(fake), timeout=5) as worker:
                    worker.timeout = 0.3
                    with self.assertRaises(exception):
                        solver._run(str(fake), [b'test only'], [], 128)
                self.assertIsNotNone(worker.process.poll())

    def test_sigterm_removes_jobs_and_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fake = root / 'fake_cpu'
            fake.write_text('#!/usr/bin/env python3\nimport os,time\nprint("READY QSB1", flush=True)\n'
                            'os.read(0,4)\ntime.sleep(30)\n')
            fake.chmod(0o700)
            source = ('import sys\nfrom pathlib import Path\n'
                      f'sys.path.insert(0, {str(APP)!r})\nfrom qsb2 import solver\n'
                      f'solver._job_dir.set({directory!r})\n'
                      f'with solver.persistent_solver({str(fake)!r}) as w:\n'
                      f' Path({str(root / "pid")!r}).write_text(str(w.process.pid))\n'
                      f' solver._run({str(fake)!r}, [b"test only"], [], 128)\n')
            child = subprocess.Popen([sys.executable, '-c', source], stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
            try:
                deadline = time.monotonic() + 5
                while not list(root.glob('*.qsbjob')):
                    self.assertIsNone(child.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.01)
                pid = int((root / 'pid').read_text())
                child.send_signal(signal.SIGTERM)
                self.assertEqual(child.wait(timeout=5), 143)
                self.assertEqual(list(root.glob('*.qsbjob')), [])
                with self.assertRaises(ProcessLookupError):
                    os.kill(pid, 0)
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--solver', type=Path, help='the build to test; by default the CPU build in solver/')
    args, rest = parser.parse_known_args()
    if args.solver: ONE_SHOT = WORKER = str(args.solver.resolve())
    if not WORKER: raise SystemExit('no CPU build of the solver: run solver/build.sh')
    unittest.main(argv=sys.argv[:1] + rest)
