#!/usr/bin/env python3
"""Tests of the fused subset kernel and the search on it (qsb2/legacy_fused.py, solver/fused_kernel.cpp):
python3 tests/legacy_fused.py. No node; needs solver/build.sh. With QSB_PLAIN_SHA=1, the build without the SHA-256
instructions.

1. The kernel reports exactly the subsets that pass in Python: every rank of a small lock is hashed in Python and
   looked up in each component's table (Component.z1, legacy._lookup); the kernel has to report the same (rank,
   component, scalar, sign) list, whatever it keeps in memory and however the ranks are cut into calls and pieces.
   The same for a lock whose components open 3, 4 and 5 entries, each with a kernel of its own.
2. The first subset in rank order without a taken entry.
3. The search returns what legacy_four_solver.search returns (tests/legacy_search.py), and its spends are accepted;
   the same from hash states prepared before the outputs are known.
"""
import itertools
import os
import random
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legacy_fixtures as fixtures  # noqa: E402
import legacy_search  # noqa: E402
from qsb2 import cli, kernels, legacy, legacy_four_solver as on_solver, legacy_fused, legacy_nonce  # noqa: E402

SEQUENCES = (7, 123_456, 4_000_000_000)
LOCKTIME = 500_000_000
BUILT = kernels.built('fused_kernel') and kernels.built('nonce_kernel')
NEEDS = 'the kernels or the solver are not built: run solver/build.sh'


def components(lock, pre, sequence):
    return [on_solver.Component(lock, i, pre, pre.tail(sequence, LOCKTIME)) for i in (1, 2, 3)]


def passing(comps):
    """[(rank, component, 2 j + (e == -1))] by the message and the lookup in Python, over every rank."""
    out = []
    for rank in range(comps[0].subsets):
        z1 = comps[0].z1(comps[0].unrank(rank))
        for c, comp in enumerate(comps):
            found = legacy._lookup(comp.keys, comp.meta, 2 * (comp.z0 - z1) % legacy.N, comp.a, comp.L)
            if found: out.append((rank, c, 2 * found[0] + (found[1] == -1)))
    return out


def scanned(subsets, comps, call):
    out, done = [], 0
    while done < subsets.count:
        found, count = subsets.scan(comps, done, min(call, subsets.count - done))
        out += found
        done += count
    return out


@unittest.skipUnless(BUILT, NEEDS)
class KernelMatchesPython(unittest.TestCase):
    def check(self, name, kept, call, threads=0, piece=256, fill=False):
        """kept: the share of the subsets whose hash states may stay in memory. call: the ranks of one call of the
        kernel. piece: the ranks a thread takes at a time. fill: compute the kept states before any search."""
        seed, D, t, K, Ns, spends = fixtures.SMALL[name]
        lock = fixtures.make_lock(seed, D, t, K, Ns)
        outpoint, outputs = fixtures.spend_of(lock, spends[0])
        pre = legacy._Pre(outpoint, outputs)
        count = on_solver.Component(lock, 1, pre, b'').subsets
        subsets = legacy_fused.Subsets(lock, outpoint, cache_bytes=32 * int(kept * count), threads=threads, piece=piece)
        hits = 0
        try:
            if fill:
                room = int(kept * count) // piece * piece
                self.assertEqual(subsets.fill(), count if room >= count - count % piece + piece else min(room, count))
            for sequence in SEQUENCES:
                comps = components(lock, pre, sequence)
                expected = passing(comps)
                hits += len(expected)
                with self.subTest(lock=name, kept=kept, call=call, sequence=sequence):
                    self.assertEqual(scanned(subsets, comps, call), expected)
        finally:
            subsets.close()
        self.assertGreater(hits, 0, 'the lock has no passing subset: the test would show nothing')

    def test_nothing_kept(self):
        self.check('restarts', 0, 1 << 20)
        self.check('threes', 0, 1 << 20)

    def test_everything_kept(self):
        self.check('restarts', 1, 1 << 20)
        self.check('plenty', 1, 1 << 20)

    def test_part_kept_and_calls_that_cut_across_it(self):
        self.check('restarts', 0.4, 777)
        self.check('mixed', 0.5, 3001)

    def test_one_thread_and_many(self):
        self.check('threes', 1, 1 << 20, threads=1)
        self.check('plenty', 0.3, 40_000, threads=5, piece=1 << 13)

    def test_states_computed_ahead(self):
        self.check('restarts', 1.1, 1 << 20, fill=True)
        self.check('mixed', 0.5, 3001, fill=True)
        self.check('threes', 0, 1 << 20, fill=True)

    def test_pieces_larger_than_the_search(self):
        self.check('threes', 1, 1 << 20, piece=1 << 13)


@unittest.skipUnless(BUILT, NEEDS)
class OneComponentKernels(unittest.TestCase):
    """A lock whose components open 3, 4 and 5 entries: each has a kernel of its own, and its own ranks."""

    def test_each_component_alone(self):
        seed, D, t, K, Ns, spends = fixtures.SMALL['unequal']
        lock = fixtures.make_lock(seed, D, t, K, Ns)
        outpoint, outputs = fixtures.spend_of(lock, spends[0])
        pre = legacy._Pre(outpoint, outputs)
        hits = [0, 0, 0]
        for (c, kept), call in zip(itertools.product((1, 2, 3), (0, 0.5, 1)), itertools.cycle((1 << 20, 777, 3001))):
            count = on_solver.Component(lock, c, pre, b'').subsets
            subsets = legacy_fused.Subsets(lock, outpoint, cache_bytes=32 * int(kept * count), piece=256, components=(c,))
            try:
                self.assertEqual((subsets.count, subsets.t), (count, t[c - 1]))
                for sequence in SEQUENCES:
                    comps = components(lock, pre, sequence)
                    comp = comps[c - 1]
                    expected = [(rank, c - 1, 2 * found[0] + (found[1] == -1)) for rank in range(count)
                                if (found := comp.hit(comp.unrank(rank)))]
                    hits[c - 1] += len(expected)
                    with self.subTest(component=c, kept=kept, call=call, sequence=sequence):
                        self.assertEqual(scanned(subsets, comps, call), expected)
            finally:
                subsets.close()
        self.assertTrue(all(hits), f'a component has no passing subset: the test would show little ({hits})')


class NextFree(unittest.TestCase):
    def test_first_subset_without_a_taken_position(self):
        rnd = random.Random(1)
        for n, t in ((7, 3), (9, 4), (8, 1), (6, 5)):
            subsets = list(itertools.combinations(range(n), t))             # in rank order
            for _ in range(60):
                taken = set(rnd.sample(range(n), rnd.randrange(0, n)))
                for at, start in enumerate(subsets):
                    expected = next((list(c) for c in subsets[at:] if taken.isdisjoint(c)), None)
                    self.assertEqual(legacy_fused._next_free(list(start), n, taken), expected, (n, t, taken, start))


@unittest.skipUnless(BUILT and fixtures.cpu_solver(), NEEDS)
class FusedSearch(unittest.TestCase):
    def search(self, *case, **more):
        return legacy_fused.search(*case, solver=fixtures.cpu_solver(), log=None, **more)

    def test_the_same_result_as_the_search_on_the_solver(self):
        want = legacy_search.expected()
        for name, *case in fixtures.cases():
            with self.subTest(case=name):
                self.assertEqual(fixtures.result(self.search(*case)), want[name])

    def test_the_same_result_with_the_solvers_nonces(self):
        want = legacy_search.expected()
        for name, *case in fixtures.cases()[::3]:
            with self.subTest(case=name):
                self.assertEqual(fixtures.result(self.search(*case, nonce_solver=fixtures.cpu_solver())), want[name])

    def test_the_same_result_with_the_solver_for_the_subsets(self):
        """The way of a lock the subset kernel cannot take: the kernel's nonces, the solver for each component."""
        want = legacy_search.expected()
        for name, *case in fixtures.small_cases()[::4]:
            with mock.patch.object(legacy_fused, 'subsets_of', side_effect=ValueError), self.subTest(case=name):
                found = self.search(*case)
                self.assertIn('subset_tries', found[3])
                self.assertEqual(fixtures.result(found), want[name])

    def test_the_same_result_with_small_pieces_and_little_memory(self):
        """Pieces of 64 ranks make the small locks' searches jump over taken entries and cut across kept pieces."""
        want = legacy_search.expected()
        for name, *case in fixtures.small_cases():
            with self.subTest(case=name):
                self.assertEqual(fixtures.result(self.search(*case, piece=64, cache_bytes=32 * 1500)), want[name])

    def test_the_same_result_from_states_prepared_before_the_outputs_are_known(self):
        """One preparation at an outpoint serves spends with different outputs. (One output each: the solver takes
        no more.)"""
        small = fixtures.small_cases()
        unequal = [case for case in small if not legacy_fused.fusable(case[1])]
        self.assertTrue(unequal, 'no lock with unequal components: a kernel for each component would go untested')
        for name, lock, outpoint, _ in small[:9:3] + unequal + fixtures.cases()[-1:]:
            subsets = legacy_fused.prepare(lock, outpoint)
            try:
                for outputs in ([(45_000, fixtures.PAY_TO)], [(31_000, b'\x00\x14' + bytes(range(20)))]):
                    with self.subTest(case=name, value=outputs[0][0]):
                        want = legacy_search.solver_search(lock, outpoint, outputs)
                        self.assertEqual(fixtures.result(self.search(lock, outpoint, outputs, subsets=subsets)), want)
            finally:
                subsets.close()

    def test_the_spend_is_accepted_and_an_altered_one_refused(self):
        asked = False
        for name, lock, seed in fixtures.spend_cases():
            with self.subTest(lock=name):
                asked |= fixtures.check_spend(self, lock, seed, self.search(lock, *fixtures.spend_of(lock, seed)))
        if not asked: print('\n  (verifier/ is not built: the consensus library was not asked)', file=sys.stderr)

    def test_the_command_lines_builder_with_kernels(self):
        want, lines = legacy_search.expected(), []
        for name, lock, outpoint, outputs in fixtures.cases()[:1] + [c for c in fixtures.cases() if c[0] == 'unequal-1']:
            tx, sol = cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, how=fixtures.cpu_solver(), kernels=True)
            self.assertEqual((tx.inputs[0].sequence, tx.locktime, sol['pick'], sol['subs']),
                             (want[name]['sequence'], want[name]['locktime'], want[name]['pick'], want[name]['subs']))
            self.assertIn('found by the kernels', lines[-1])
        with mock.patch.object(legacy_fused, 'subsets_of', side_effect=ValueError):
            cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, how=fixtures.cpu_solver(), kernels=True)
        self.assertIn('the subset kernel does not take this lock', lines[-1])
        with self.assertRaises(SystemExit):
            cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, how='python', kernels=True)


if __name__ == '__main__':
    unittest.main()
