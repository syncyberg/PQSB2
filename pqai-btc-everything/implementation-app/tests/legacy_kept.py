#!/usr/bin/env python3
"""Tests of the subset search on kept hash states (solver/kept.h, mode 9; qsb2/legacy_kept.py, --kept):
python3 tests/legacy_kept.py [--solver PATH]. No node, no GPU; needs a CPU build of the solver (solver/build.sh).

The kernel is the CUDA source's: the CPU build runs the same kernel function on threads (host_shim.h), which checks
what it computes and what the host does with it, and not how a GPU runs it. With --solver, the CUDA build on a
machine with a GPU.

1. The solver reports exactly the subsets that pass in Python: every rank of a small lock is hashed in Python and
   looked up in each component's table; mode 9 has to report the same (rank, component, scalar, sign), whether
   states are kept or not, however the ranks are cut into requests and pieces, at several nonces on one process, and
   from states computed ahead. The same for a lock whose components open 3, 4 and 5 entries, one component a job.
2. More hits in a launch than the device keeps: none is lost.
3. Several sets of states on one process, each still there after the others were used, up to the number a process
   holds; a process started for one job keeps nothing past it.
4. The search returns what legacy_four_solver.search returns (tests/legacy_search.py), on one process; the same from
   states prepared before the outputs are known; its spends are accepted.
5. The command line's builder: --kept, and what it is refused with.
"""
import argparse
import itertools
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legacy_fixtures as fixtures  # noqa: E402
import legacy_search  # noqa: E402
from qsb2 import cli, legacy, legacy_four, legacy_four_solver as on_solver, legacy_kept, solver  # noqa: E402

SOLVER = fixtures.cpu_solver()
SEQUENCES = (7, 123_456, 4_000_000_000)
LOCKTIME = 500_000_000


def small(name):
    seed, D, t, K, Ns, spends = fixtures.SMALL[name]
    lock = fixtures.make_lock(seed, D, t, K, Ns)
    return (lock, *fixtures.spend_of(lock, spends[0]))


def components(lock, pre, sequence):
    return [on_solver.Component(lock, i, pre, pre.tail(sequence, LOCKTIME)) for i in (1, 2, 3)]


def passing(comps, served=(1, 2, 3)):
    """[(rank, component 0 .. 2, 2 j + (e == -1))] by the message and the lookup in Python, over every rank."""
    out, first = [], comps[served[0] - 1]
    for rank in range(first.subsets):
        z1 = first.z1(first.unrank(rank))
        for comp in comps:
            if comp.i not in served: continue
            found = legacy._lookup(comp.keys, comp.meta, 2 * (comp.z0 - z1) % legacy.N, comp.a, comp.L)
            if found: out.append((rank, comp.i - 1, 2 * found[0] + (found[1] == -1)))
    return out


def scanned(source, comps, request):
    out, done = [], 0
    while done < source.count:
        found, count = source.scan(comps, done, min(request, source.count - done))
        out += found
        done += count
    return out


@unittest.skipUnless(SOLVER, 'no CPU build of the solver: run solver/build.sh')
class KeptStates(unittest.TestCase):
    def check(self, name, kept, request, piece=64, fill=False, served=(1, 2, 3)):
        """kept: the share of the subsets whose hash states the solver may keep. request: the ranks of one request.
        piece: the ranks of a piece of kept states. fill: compute the kept states before any search."""
        lock, outpoint, outputs = small(name)
        pre = legacy._Pre(outpoint, outputs)
        hits = 0
        with solver.persistent_solver(SOLVER) as worker:
            source = legacy_kept.Kept(lock, outpoint, SOLVER, 0, served, piece)
            source.keep = int(kept * source.count)
            room = source.count if source.keep >= source.count else source.keep // piece * piece
            if fill: self.assertEqual(source.fill(), room)
            for sequence in SEQUENCES:
                comps = components(lock, pre, sequence)
                expected = passing(comps, served)
                hits += len(expected)
                with self.subTest(lock=name, kept=kept, request=request, sequence=sequence, served=served):
                    self.assertEqual(scanned(source, comps, request), expected)
            # every piece a request covered whole is kept by now: all the room, when requests are whole pieces
            if request % piece == 0 or request >= source.count: self.assertEqual(source.cached(), room)
            self.assertLessEqual(source.cached(), room)
            pid = worker.process.pid
        self.assertEqual(worker.process.returncode, 0)
        self.assertGreater(hits, 0, 'the lock has no passing subset: the test would show nothing')
        return pid

    def test_nothing_kept(self):
        self.check('restarts', 0, 1 << 20)
        self.check('threes', 0, 777)

    def test_everything_kept(self):
        self.check('restarts', 1, 1 << 20)
        self.check('plenty', 1, 4096)

    def test_part_kept_and_requests_that_cut_across_pieces(self):
        self.check('restarts', 0.4, 777)
        self.check('mixed', 0.5, 3001)
        self.check('plenty', 0.3, 640, piece=128)

    def test_states_computed_ahead(self):
        self.check('restarts', 1.1, 1 << 20, fill=True)
        self.check('mixed', 0.5, 3001, fill=True)
        self.check('threes', 0, 1 << 20, fill=True)

    def test_pieces_larger_than_the_search(self):
        self.check('threes', 1, 1 << 20, piece=1 << 14)
        self.check('threes', 0.5, 1 << 20, piece=1 << 14)

    def test_each_component_alone_where_they_open_unequal_numbers(self):
        for (c, kept), request in zip(itertools.product((1, 2, 3), (0, 0.5, 1)), itertools.cycle((1 << 20, 777, 3008))):
            self.check('unequal', kept, request, served=(c,))

    def test_more_hits_in_a_launch_than_the_device_keeps(self):
        """Loose lengths: about one rank in seven passes a component, so a launch has far more than the 256 hits the
        device keeps, and is cut down until each part fits."""
        seed, _, t, K, Ns, spends = fixtures.SMALL['plenty']
        lock = fixtures.make_lock(seed, (59, 59, 59, 59), t, K, Ns)
        outpoint, outputs = fixtures.spend_of(lock, spends[0])
        comps = components(lock, legacy._Pre(outpoint, outputs), 7)
        ranks, expected = 20_000, []
        for rank in range(ranks):
            z1 = comps[0].z1(comps[0].unrank(rank))
            for comp in comps:
                found = legacy._lookup(comp.keys, comp.meta, 2 * (comp.z0 - z1) % legacy.N, comp.a, comp.L)
                if found: expected.append((rank, comp.i - 1, 2 * found[0] + (found[1] == -1)))
        self.assertGreater(len(expected), 1000)
        with solver.persistent_solver(SOLVER):
            source = legacy_kept.Kept(lock, outpoint, SOLVER, 1 << 20, piece=64)
            self.assertEqual(source.scan(comps, 0, ranks), (expected, ranks))
            self.assertEqual(source.scan(comps, 0, ranks), (expected, ranks))   # and again from the kept states

    def test_several_sets_of_states_on_one_process(self):
        lock, _, outputs = small('restarts')
        outpoints = [(f'{i:02x}' * 32, 0) for i in range(1, 7)]
        with solver.persistent_solver(SOLVER):
            sources = [legacy_kept.Kept(lock, outpoint, SOLVER, 1 << 20, piece=64) for outpoint in outpoints]
            self.assertEqual(len({s.key for s in sources}), len(sources))
            for source in sources[:4]: self.assertEqual(source.fill(), source.count)
            for source, outpoint in list(zip(sources, outpoints))[:4]:           # four sets: each is still there
                comps = components(lock, legacy._Pre(outpoint, outputs), 7)
                self.assertEqual(source.scan(comps, 0, 64)[0], [h for h in passing(comps) if h[0] < 64])
                self.assertEqual(source.cached(), source.count)
            for source, outpoint in list(zip(sources, outpoints))[4:]:           # two more: they take the place of two
                comps = components(lock, legacy._Pre(outpoint, outputs), 7)
                self.assertEqual(scanned(source, comps, 640), passing(comps))
                self.assertEqual(source.cached(), source.count)
            comps = components(lock, legacy._Pre(outpoints[0], outputs), 7)      # the first one's states are gone:
            self.assertEqual(sources[0].scan(comps, 0, 64)[0], [h for h in passing(comps) if h[0] < 64])
            self.assertEqual(sources[0].cached(), 64)                            # computed again, right all the same

    def test_a_process_started_for_one_job_keeps_nothing_past_it(self):
        lock, outpoint, outputs = small('restarts')
        comps = components(lock, legacy._Pre(outpoint, outputs), 7)
        source = legacy_kept.Kept(lock, outpoint, SOLVER, 1 << 20, piece=64)
        expected = passing(comps)
        self.assertEqual(scanned(source, comps, 640), expected)
        self.assertEqual(source.cached(), source.count % 640 or 640)    # the last process's ranks, and no more
        self.assertEqual(scanned(source, comps, 640), expected)


@unittest.skipUnless(SOLVER, 'no CPU build of the solver: run solver/build.sh')
class KeptSearch(unittest.TestCase):
    def test_the_same_result_as_the_search_on_the_solver(self):
        want = legacy_search.expected()
        for name, *case in fixtures.cases():
            with self.subTest(case=name):
                found = legacy_kept.search(*case, solver=SOLVER, log=None, piece=64)
                self.assertEqual(fixtures.result(found), want[name])
                self.assertEqual(found[3]['process_starts'], 1)
                self.assertEqual(found[3]['worker_requests'], found[3]['runs'] + found[3]['subset_requests'])
        self.assertIsNone(solver._worker.get())

    def test_the_same_result_with_the_default_pieces_and_little_memory(self):
        want = legacy_search.expected()
        for name, *case in fixtures.cases()[::2]:
            with self.subTest(case=name):
                self.assertEqual(fixtures.result(legacy_kept.search(*case, solver=SOLVER, log=None)), want[name])
                found = legacy_kept.search(*case, solver=SOLVER, log=None, piece=64, cache_bytes=32 * 1500)
                self.assertEqual(fixtures.result(found), want[name])

    def test_the_same_result_from_states_prepared_before_the_outputs_are_known(self):
        """One preparation at an outpoint serves spends with different outputs, on one process."""
        cases = fixtures.small_cases()
        unequal = [case for case in cases if not legacy_kept.fusable(case[1])]
        self.assertTrue(unequal, 'no lock with unequal components: a job for each component would go untested')
        spends = ([(45_000, fixtures.PAY_TO)], [(31_000, b'\x00\x14' + bytes(range(20)))])
        for name, lock, outpoint, _ in cases[:9:3] + unequal[:1] + fixtures.cases()[-1:]:
            want = [legacy_search.solver_search(lock, outpoint, outputs) for outputs in spends]    # outside the session
            with legacy_kept.prepared(lock, outpoint, SOLVER, piece=64) as ready:
                kept = ready.cached()
                self.assertEqual(kept, sum(source.count for source in ready.sources))
                for outputs, expected in zip(spends, want):
                    with self.subTest(case=name, value=outputs[0][0]):
                        found = ready.search(outputs, log=None)
                        self.assertEqual(fixtures.result(found), expected)
                        self.assertEqual(found[3]['cached'], kept)
                pid = ready.worker.process.pid
            self.assertEqual(ready.worker.process.returncode, 0, pid)

    def test_a_lock_of_a_level(self):
        """The real script of level 124 with short lengths: its layout is the one mode 9 has to take."""
        lock = legacy_four.Lock.level(124, (58,) * 4)
        outpoint, outputs = ('ce' * 32, 1), [(45_000, b'\x00\x14' + bytes(range(20)))]
        source = legacy_kept.Kept(lock, outpoint, SOLVER, 0)
        self.assertGreaterEqual(source.v_free, 0)
        found = legacy_kept.search(lock, outpoint, outputs, SOLVER, log=None)
        self.assertEqual(fixtures.result(found), legacy_search.solver_search(lock, outpoint, outputs))
        self.assertIn('subset_hashes', found[3])

    def test_the_spend_is_accepted_and_an_altered_one_refused(self):
        asked = False
        for name, lock, seed in fixtures.spend_cases():
            with self.subTest(lock=name):
                found = legacy_kept.search(lock, *fixtures.spend_of(lock, seed), SOLVER, log=None, piece=64)
                asked |= fixtures.check_spend(self, lock, seed, found)
        if not asked: print('\n  (verifier/ is not built: the consensus library was not asked)', file=sys.stderr)

    def test_the_command_lines_builder(self):
        want, lines = legacy_search.expected(), []
        name, lock, outpoint, outputs = fixtures.cases()[0]
        tx, sol = cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, how=SOLVER, kept=True)
        self.assertEqual((tx.inputs[0].sequence, tx.locktime, sol['pick'], sol['subs']),
                         (want[name]['sequence'], want[name]['locktime'], want[name]['pick'], want[name]['subs']))
        self.assertIn('on kept hash states', lines[-1])
        self.assertEqual(tx.search_figures['process_starts'], 1)
        for more in (dict(persistent=True), dict(pair={'gpu': SOLVER})):
            with self.subTest(more=sorted(more)), self.assertRaises(SystemExit):
                cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, how=SOLVER, kept=True, **more)
        with self.assertRaises(SystemExit):
            cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, how='python', kept=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--solver', help='the build to test; by default the CPU build in solver/')
    args, rest = parser.parse_known_args()
    if args.solver: SOLVER = os.path.abspath(args.solver)
    unittest.main(argv=sys.argv[:1] + rest)
