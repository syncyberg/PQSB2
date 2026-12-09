#!/usr/bin/env python3
"""What the legacy search returns, pinned: python3 tests/legacy_search.py. No node; needs a CPU build of the solver
(solver/build.sh).

For a lock, an outpoint, the outputs and a first locktime, legacy_four_solver.search returns one (sequence, locktime,
scalars, subsets), and that result depends on those inputs only:

  * the nonce is the first one, in the order locktime then sequence number, that passes component 0 and at which
    components 1, 2 and 3 all find a subset;
  * component i takes its first passing subset in lexicographic order of script positions, among the list entries the
    earlier components left;
  * a nonce at which a component finds no subset is dropped; an earlier component's choice is never taken back.

A faster search may change how much work is done, never this result: the script, the scriptSig and the distribution
of what a signer publishes stay what they were. The tests of the search kernels (tests/legacy_*.py) compare with
these results. --record writes them again.
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legacy_fixtures as fixtures  # noqa: E402
from qsb2 import legacy_four_solver  # noqa: E402

EXPECTED = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'legacy-search.json')


def solver_search(lock, outpoint, outputs):
    return fixtures.result(legacy_four_solver.search(lock, outpoint, outputs, fixtures.cpu_solver(), log=None))


def expected():
    with open(EXPECTED) as f: return json.load(f)


@unittest.skipUnless(fixtures.cpu_solver(), 'no CPU build of the solver: run solver/build.sh')
class SolverSearchIsPinned(unittest.TestCase):
    def test_the_search_on_the_solver_returns_the_recorded_results(self):
        want = expected()
        for name, lock, outpoint, outputs in fixtures.cases():
            with self.subTest(case=name):
                self.assertEqual(solver_search(lock, outpoint, outputs), want[name])


if __name__ == '__main__':
    if '--record' in sys.argv:
        with open(EXPECTED, 'w') as f:
            f.write(json.dumps({name: solver_search(*case) for name, *case in fixtures.cases()}, indent=1) + '\n')
    else:
        unittest.main()
