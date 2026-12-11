#!/usr/bin/env python3
"""Parity, ownership and default dispatch of the optimized legacy CPU search.

Run after solver/build.sh --cpu-only. QSB_PLAIN_SHA=1 exercises portable C++.
QSB_VERIFIER can name an independently built consensus verifier.
"""
import itertools
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legacy_fixtures as fixtures  # noqa: E402
import legacy_search  # noqa: E402
from qsb2 import cli, kernels, legacy, legacy_four_solver as on_solver, legacy_optimized, legacy_nonce  # noqa: E402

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
    def check(self, name, call, threads=0, piece=256):
        seed, D, t, K, Ns, spends = fixtures.SMALL[name]
        lock = fixtures.make_lock(seed, D, t, K, Ns)
        outpoint, outputs = fixtures.spend_of(lock, spends[0])
        pre = legacy._Pre(outpoint, outputs)
        hits = 0
        with legacy_optimized.Subsets(lock, outpoint, threads=threads, piece=piece) as subsets:
            for sequence in SEQUENCES:
                comps = components(lock, pre, sequence)
                expected = passing(comps)
                hits += len(expected)
                with self.subTest(lock=name, call=call, sequence=sequence):
                    self.assertEqual(scanned(subsets, comps, call), expected)
        self.assertGreater(hits, 0, 'the lock has no passing subset: the test would show nothing')

    def test_every_rank_and_repeated_nonces(self):
        self.check('restarts', 1 << 20)
        self.check('threes', 1 << 20)

    def test_calls_crossing_worker_pieces(self):
        self.check('restarts', 777)
        self.check('mixed', 3001)

    def test_one_thread_and_many(self):
        self.check('threes', 1 << 20, threads=1)
        self.check('plenty', 40_000, threads=5, piece=1 << 13)

    def test_pieces_larger_than_the_search(self):
        self.check('threes', 1 << 20, piece=1 << 13)

    def test_hit_buffer_overflow_retries_preserve_all_hits(self):
        with mock.patch.object(legacy_optimized, 'MAX_HITS', 3):
            self.check('restarts', 1 << 20, threads=1)


@unittest.skipUnless(BUILT, NEEDS)
class OneComponentKernels(unittest.TestCase):
    """A lock whose components open 3, 4 and 5 entries: each has a kernel of its own and its own ranks."""

    def test_each_component_alone(self):
        seed, D, t, K, Ns, spends = fixtures.SMALL['unequal']
        lock = fixtures.make_lock(seed, D, t, K, Ns)
        outpoint, outputs = fixtures.spend_of(lock, spends[0])
        pre = legacy._Pre(outpoint, outputs)
        hits = [0, 0, 0]
        for c, call in itertools.product((1, 2, 3), (1 << 20, 777, 3001)):
            count = on_solver.Component(lock, c, pre, b'').subsets
            subsets = legacy_optimized.Subsets(lock, outpoint, piece=256, components=(c,))
            try:
                self.assertEqual((subsets.count, subsets.t), (count, t[c - 1]))
                for sequence in SEQUENCES:
                    comps = components(lock, pre, sequence)
                    comp = comps[c - 1]
                    expected = [(rank, c - 1, 2 * found[0] + (found[1] == -1)) for rank in range(count)
                                if (found := comp.hit(comp.unrank(rank)))]
                    hits[c - 1] += len(expected)
                    with self.subTest(component=c, call=call, sequence=sequence):
                        self.assertEqual(scanned(subsets, comps, call), expected)
            finally:
                subsets.close()
        self.assertTrue(all(hits), f'a component has no passing subset: the test would show little ({hits})')


@unittest.skipUnless(BUILT and fixtures.cpu_solver(), NEEDS)
class OptimizedSearch(unittest.TestCase):
    def search(self, *case, **more):
        return legacy_optimized.search(*case, solver=fixtures.cpu_solver(), log=None, **more)

    def test_the_same_result_as_the_search_on_the_solver(self):
        want = legacy_search.expected()
        for name, *case in fixtures.cases():
            with self.subTest(case=name):
                self.assertEqual(fixtures.result(self.search(*case)), want[name])

    def test_the_same_result_with_the_solver_for_the_subsets(self):
        """The way of a lock the subset kernel cannot take: the kernel's nonces, the solver for each component."""
        want = legacy_search.expected()
        for name, *case in fixtures.small_cases()[::4]:
            with mock.patch.object(legacy_optimized, 'subsets_of', side_effect=legacy_optimized.UnsupportedLayout), self.subTest(case=name):
                found = self.search(*case)
                self.assertIn('subset_tries', found[3])
                self.assertEqual(fixtures.result(found), want[name])

    def test_same_result_with_one_native_thread(self):
        want = legacy_search.expected()
        for name, *case in fixtures.small_cases()[::3]:
            with self.subTest(case=name):
                self.assertEqual(fixtures.result(self.search(*case, threads=1)), want[name])

    def test_context_reuse_with_changed_outputs(self):
        name, lock, outpoint, outputs = fixtures.small_cases()[0]
        pre = legacy._Pre(outpoint, outputs)
        with legacy_optimized.subsets_of(lock, outpoint) as reused:
            for value in (45_000, 31_000):
                changed = legacy._Pre(outpoint, [(value, fixtures.PAY_TO)])
                with legacy_optimized.subsets_of(lock, outpoint) as fresh:
                    self.assertEqual(reused.at(changed, 7, LOCKTIME), fresh.at(changed, 7, LOCKTIME))
            wrong = legacy._Pre(('ff' * 32, 1), outputs)
            with self.assertRaisesRegex(ValueError, 'another outpoint'):
                reused.at(wrong, 7, LOCKTIME)
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            reused.at(pre, 7, LOCKTIME)
        reused.close()

    def test_cancellation_releases_nonce_and_subset_kernels(self):
        _, lock, outpoint, outputs = fixtures.small_cases()[0]
        subsets, nonces = [], []
        make_subsets, make_nonce = legacy_optimized.subsets_of, legacy_nonce.at_locktime
        def own_subsets(*args, **kwargs):
            value = make_subsets(*args, **kwargs)
            subsets.append(value)
            return value
        def own_nonce(*args, **kwargs):
            value = make_nonce(*args, **kwargs)
            nonces.append(value)
            return value
        with mock.patch.object(legacy_optimized, 'subsets_of', side_effect=own_subsets), \
             mock.patch.object(legacy_nonce, 'at_locktime', side_effect=own_nonce), \
             mock.patch.object(legacy_optimized.Subsets, 'at', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt): self.search(lock, outpoint, outputs)
        self.assertTrue(subsets and nonces)
        self.assertTrue(all(s.kernel is None for value in subsets for s in value.sources))
        self.assertTrue(all(value.kernel is None for value in nonces))

    def test_the_spend_is_accepted_and_an_altered_one_refused(self):
        asked = False
        for name, lock, seed in fixtures.spend_cases():
            with self.subTest(lock=name):
                asked |= fixtures.check_spend(self, lock, seed, self.search(lock, *fixtures.spend_of(lock, seed)))
        if not asked: print('\n  (verifier/ is not built: the consensus library was not asked)', file=sys.stderr)

    def test_explicit_reference_solver_remains_available(self):
        _, lock, outpoint, outputs = fixtures.small_cases()[0]
        optimized, _ = cli.legacy_build_spend(lock, outpoint, outputs, log=lambda _: None)
        reference, _ = cli.legacy_build_spend(lock, outpoint, outputs, how=fixtures.cpu_solver(), log=lambda _: None)
        self.assertEqual(optimized.serialize(), reference.serialize())
        self.assertEqual(reference.search_figures['solver'], fixtures.cpu_solver())
        self.assertIn('subset_hashes', optimized.search_figures)

    def test_the_command_lines_default_builder(self):
        want, lines = legacy_search.expected(), []
        for name, lock, outpoint, outputs in fixtures.cases()[:1] + [c for c in fixtures.cases() if c[0] == 'unequal-1']:
            tx, sol = cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append)
            self.assertEqual((tx.inputs[0].sequence, tx.locktime, sol['pick'], sol['subs']),
                             (want[name]['sequence'], want[name]['locktime'], want[name]['pick'], want[name]['subs']))
            self.assertIn('found by the kernels', lines[-1])
        with mock.patch.object(legacy_optimized, 'subsets_of', side_effect=legacy_optimized.UnsupportedLayout):
            cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append)
        self.assertIn('the subset kernel does not take this lock', lines[-1])


@unittest.skipUnless(BUILT, NEEDS)
class RealLayouts(unittest.TestCase):
    def test_head_and_tail_windows_at_every_supported_level(self):
        from qsb2 import legacy_four
        for level in legacy_four.LEVELS:
            lock = fixtures.level_lock(9000 + level, level)
            outpoint, outputs = fixtures.spend_of(lock, 21)
            pre = legacy._Pre(outpoint, outputs)
            with legacy_optimized.subsets_of(lock, outpoint, threads=2, piece=64) as context:
                for sequence in (7, 4_000_000_000):
                    comps = components(lock, pre, sequence)
                    for source in context.sources:
                        for first in (0, source.count - 257):
                            expected = []
                            for rank in range(first, first + 257):
                                for c in source.components:
                                    comp = comps[c - 1]
                                    hit = comp.hit(comp.unrank(rank))
                                    if hit: expected.append((rank, c - 1, 2 * hit[0] + (hit[1] == -1)))
                            with self.subTest(level=level, sequence=sequence, first=first, components=source.components):
                                self.assertEqual(source.scan(comps, first, 257), (expected, 257))

    def test_invalid_ranges_and_native_parameters(self):
        _, lock, outpoint, outputs = fixtures.small_cases()[0]
        comps = components(lock, legacy._Pre(outpoint, outputs), 7)
        for kwargs in ({'threads': -1}, {'threads': 1 << 32}, {'piece': 0}, {'components': (0,)}, {'piece': 1 << 32}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                legacy_optimized.Subsets(lock, outpoint, **kwargs)
        with legacy_optimized.Subsets(lock, outpoint) as source:
            for first, count in ((-1, 1), (0, -1), (source.count, 1)):
                with self.assertRaises(ValueError): source.scan(comps, first, count)
            self.assertEqual(source.scan(comps, source.count, 0), ([], 0))


class LibraryCompatibility(unittest.TestCase):
    def test_stale_library_requires_rebuild_before_binding_changed_abi(self):
        with mock.patch.object(kernels, 'built', return_value=True), \
             mock.patch.object(kernels.ctypes, 'CDLL', return_value=object()):
            with self.assertRaisesRegex(SystemExit, 'incompatible ABI'):
                kernels.library('fused_kernel', abi=('fk_abi_version', 2))


if __name__ == '__main__':
    unittest.main()
