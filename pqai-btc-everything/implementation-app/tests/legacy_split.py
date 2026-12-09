#!/usr/bin/env python3
"""Tests of the search split by phase between a GPU build of the solver and the kernels in this process
(legacy_fused.split_search, --split): python3 tests/legacy_split.py [--solver PATH]. No node, no GPU; needs
solver/build.sh.

The GPU build is stood in for by the CPU build: the solver's mode 7 is the same code on both, and the test is of what
is done with its reports. With --solver, the build named finds the nonces (search on a machine with a GPU). Where
search_metal is built it runs as well: it cannot be kept running, and starts once a batch of nonces.

1. The same nonce, scalars and subsets as legacy_four_solver.search, on locks that often run out of subsets, on a lock
   whose components open different numbers of entries, and from prepared hash states; the spends are accepted.
2. One solver process for a whole search, and none left after it or after a failure.
3. The command line's builder: --split, and what it is refused with.
"""
import argparse
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legacy_fixtures as fixtures  # noqa: E402
import legacy_search  # noqa: E402
from qsb2 import cli, kernels, legacy_fused, solver  # noqa: E402

NONCES = fixtures.cpu_solver()                              # the build that finds the nonces
METAL = os.path.join(solver.SOLVER_DIR, 'search_metal')
BUILT = kernels.built('fused_kernel') and kernels.built('nonce_kernel')


@unittest.skipUnless(BUILT and NONCES, 'the kernels or the solver are not built: run solver/build.sh')
class SplitSearch(unittest.TestCase):
    def test_the_same_result_as_the_search_on_the_solver(self):
        want = legacy_search.expected()
        for name, *case in fixtures.cases():
            with self.subTest(case=name):
                found = legacy_fused.split_search(*case, NONCES, log=None)
                self.assertEqual(fixtures.result(found), want[name])
                self.assertEqual(found[3]['process_starts'], 1)
                if legacy_fused.fusable(case[0]): self.assertEqual(found[3]['worker_requests'], found[3]['runs'])
        self.assertIsNone(solver._worker.get())

    def test_the_same_result_from_prepared_states(self):
        want = legacy_search.expected()
        for name, lock, outpoint, outputs in fixtures.small_cases()[:6:3]:
            subsets = legacy_fused.prepare(lock, outpoint)
            try:
                with self.subTest(case=name):
                    found = legacy_fused.split_search(lock, outpoint, outputs, NONCES, log=None, subsets=subsets)
                    self.assertEqual(fixtures.result(found), want[name])
            finally:
                subsets.close()

    @unittest.skipUnless(os.path.exists(METAL), 'search_metal is not built')
    def test_the_metal_build_for_the_nonces(self):
        want = legacy_search.expected()
        for name, *case in fixtures.cases()[::4]:
            with self.subTest(case=name):
                found = legacy_fused.split_search(*case, METAL, log=None)
                self.assertEqual(fixtures.result(found), want[name])
                self.assertNotIn('process_starts', found[3])

    def test_the_spend_is_accepted_and_an_altered_one_refused(self):
        asked = False
        for name, lock, seed in fixtures.spend_cases():
            with self.subTest(lock=name):
                found = legacy_fused.split_search(lock, *fixtures.spend_of(lock, seed), NONCES, log=None)
                asked |= fixtures.check_spend(self, lock, seed, found)
        if not asked: print('\n  (verifier/ is not built: the consensus library was not asked)', file=sys.stderr)

    def test_no_worker_is_left_after_a_failure(self):
        name, *case = fixtures.cases()[0]
        seen = []
        real = solver.persistent_solver

        def watched(*args, **more):
            session = real(*args, **more)
            worker = session.__enter__()
            seen.append(worker)
            return mock.MagicMock(__enter__=lambda _: worker, __exit__=lambda _, *exc: session.__exit__(*exc))

        with mock.patch.object(legacy_fused, 'persistent_solver', watched), \
                mock.patch.object(legacy_fused.Subsets, 'at', side_effect=RuntimeError('a kernel that fails')):
            with self.assertRaises(RuntimeError):
                legacy_fused.split_search(*case, NONCES, log=None)
        self.assertEqual(len(seen), 1)
        self.assertIsNotNone(seen[0].process.poll())
        self.assertIsNone(solver._worker.get())

    def test_the_command_lines_builder(self):
        want, lines = legacy_search.expected(), []
        name, lock, outpoint, outputs = fixtures.cases()[0]
        tx, sol = cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, how=NONCES, split=True)
        self.assertEqual((tx.inputs[0].sequence, tx.locktime, sol['pick'], sol['subs']),
                         (want[name]['sequence'], want[name]['locktime'], want[name]['pick'], want[name]['subs']))
        self.assertIn('and the subset kernel', lines[-1])
        self.assertIn('1 start(s)', lines[-1])
        for more in (dict(kernels=True), dict(persistent=True), dict(pair={'gpu': NONCES})):
            with self.subTest(more=sorted(more)), self.assertRaises(SystemExit):
                cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, how=NONCES, split=True, **more)
        with self.assertRaises(SystemExit):
            cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, how='python', split=True)
        with mock.patch.object(solver, 'default_solver', return_value=NONCES), self.assertRaises(SystemExit):
            cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, split=True)      # no GPU build by default


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--solver', help='the build that finds the nonces; by default the CPU build in solver/')
    args, rest = parser.parse_known_args()
    if args.solver: NONCES = os.path.abspath(args.solver)
    unittest.main(argv=sys.argv[:1] + rest)
