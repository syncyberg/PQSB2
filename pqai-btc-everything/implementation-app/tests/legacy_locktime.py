#!/usr/bin/env python3
"""Tests of the nonces in the order 'locktime' (qsb2/legacy_nonce.py): python3 tests/legacy_locktime.py. No node;
needs solver/build.sh. With QSB_PLAIN_SHA=1, the build without the SHA-256 instructions.

The rule: the locktimes in ascending order at sequence number 0, LOCKTIMES of them, then at sequence number 1, and
so on; at the first nonce that passes component 0 and at which components 1, 2 and 3 each have a subset under the
rule of legacy_four_solver.search, those subsets. Here the rule is written out in Python, one try at a time, and
compared with the search; few locktimes at a sequence number, so that the search goes through several.

1. The kernel over the locktime reports exactly the locktimes that pass in Python.
2. The search finds what the rule says, with the kernels' subsets and with the solver's.
3. Its spends are accepted, with locktimes that are times in the past; an unknown order is refused.
"""
import itertools
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legacy_fixtures as fixtures  # noqa: E402
from qsb2 import cli, kernels, legacy, legacy_four_solver as on_solver, legacy_fused, legacy_nonce  # noqa: E402

FIRST = 500_000_000
BUILT = kernels.built('fused_kernel') and kernels.built('nonce_kernel') and fixtures.cpu_solver()


def by_the_rule(lock, pre, locktimes):
    """(sequence, locktime, sol, nonces passing component 0 up to it)."""
    passing = 0
    for sequence in itertools.count():
        for locktime in range(FIRST, FIRST + locktimes):
            found = on_solver.nonce_hit(lock, pre, sequence, locktime)
            if not found: continue
            passing += 1
            picks, subs, taken = [found[0]], [], set()
            for i in (1, 2, 3):
                comp = on_solver.Component(lock, i, pre, pre.tail(sequence, locktime), taken)
                first = next(((c, hit) for c in map(comp.unrank, range(comp.subsets)) if (hit := comp.hit(c))), None)
                if first is None: break
                picks.append(first[1][0])
                subs.append(comp.subset(first[0]))
                taken |= set(subs[-1])
            if len(subs) == 3: return sequence, locktime, dict(pick=picks, subs=subs), passing


def small(name):
    seed, D, t, K, Ns, spends = fixtures.SMALL[name]
    lock = fixtures.make_lock(seed, D, t, K, Ns)
    return lock, fixtures.spend_of(lock, spends[0])


@unittest.skipUnless(BUILT, 'the kernels or the solver are not built: run solver/build.sh')
class LocktimeOrder(unittest.TestCase):
    def test_the_kernel_over_the_locktime(self):
        lock, spend = small('restarts')
        pre = legacy._Pre(*spend)
        sequence, count = 77, 40_000
        expected = []
        for locktime in range(FIRST, FIRST + count):
            found = on_solver.nonce_hit(lock, pre, sequence, locktime)
            if found: expected.append((locktime, *found))
        self.assertGreater(len(expected), 3)
        kernel = legacy_nonce.at_sequence(lock, pre, sequence)
        try:
            self.assertEqual(kernel.scan(FIRST, count), (expected, count))
        finally:
            kernel.close()

    def test_the_search_finds_what_the_rule_says(self):
        several = 0
        for name in ('restarts', 'mixed', 'threes', 'unequal'):
            lock, (outpoint, outputs) = small(name)
            with mock.patch.object(legacy_nonce, 'LOCKTIMES', 1500), self.subTest(lock=name):
                expected = by_the_rule(lock, legacy._Pre(outpoint, outputs), 1500)
                found = legacy_fused.search(lock, outpoint, outputs, fixtures.cpu_solver(), log=None, order='locktime')
                self.assertEqual(found[:3], expected[:3])
                with mock.patch.object(legacy_fused, 'subsets_of', side_effect=ValueError):      # the solver's subsets
                    found = legacy_fused.search(lock, outpoint, outputs, fixtures.cpu_solver(), log=None, order='locktime')
                self.assertEqual(found[:3], expected[:3])
                several += expected[0] > 0
        self.assertGreater(several, 0, 'no search went past the first sequence number: the test would show little')

    def test_the_spend_is_accepted_in_either_order(self):
        asked = False
        for (name, lock, seed), order in itertools.product(fixtures.spend_cases(), legacy_nonce.ORDERS):
            with self.subTest(lock=name, order=order):
                found = legacy_fused.search(lock, *fixtures.spend_of(lock, seed), fixtures.cpu_solver(), log=None, order=order)
                # a time, and one in the past: the transaction is final in any block
                self.assertTrue(FIRST <= found[1] < FIRST + legacy_nonce.LOCKTIMES <= 1_600_000_000)
                asked |= fixtures.check_spend(self, lock, seed, found)
        if not asked: print('\n  (verifier/ is not built: the consensus library was not asked)', file=sys.stderr)

    def test_an_unknown_order_and_a_solver_for_the_other_order_are_refused(self):
        lock, spend = small('plenty')
        with self.assertRaises(ValueError):
            legacy_fused.search(lock, *spend, log=None, order='neither')
        with self.assertRaises(ValueError):
            legacy_fused.search(lock, *spend, log=None, order='locktime', nonce_solver=fixtures.cpu_solver())

    def test_the_command_lines_builder(self):
        lock, (outpoint, outputs) = small('restarts')
        lines = []
        with mock.patch.object(legacy_nonce, 'LOCKTIMES', 1500):
            expected = by_the_rule(lock, legacy._Pre(outpoint, outputs), 1500)
            tx, sol = cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, kernels=True, order='locktime')
        self.assertEqual((tx.inputs[0].sequence, tx.locktime, sol), expected[:3])
        self.assertIn("nonces in the order 'locktime'", lines[-1])
        with self.assertRaises(SystemExit):
            cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, order='locktime')


if __name__ == '__main__':
    unittest.main()
