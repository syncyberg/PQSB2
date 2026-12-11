#!/usr/bin/env python3
"""Tests of the nonce kernel and the search with its nonces (qsb2/legacy_nonce.py, solver/nonce_kernel.cpp):
python3 tests/legacy_nonce.py. No node; needs solver/build.sh. With QSB_PLAIN_SHA=1, the build without the SHA-256
instructions.

1. The kernel reports exactly the sequence numbers that pass in Python: on made-up preimages of every alignment,
   against hashlib and legacy._lookup (the sequence number can lie anywhere in a 64-byte block, or across two), and
   on a real lock against legacy_four_solver.nonce_hit.
2. The search with the kernel's nonces returns what legacy_four_solver.search returns (tests/legacy_search.py), and
   its spends are accepted.
"""
import hashlib
import os
import random
import struct
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legacy_fixtures as fixtures  # noqa: E402
import legacy_search  # noqa: E402
from qsb2 import kernels, legacy, legacy_four_solver as on_solver, legacy_nonce, predicate  # noqa: E402

N = legacy.N


def number(preimage):
    return int.from_bytes(hashlib.sha256(hashlib.sha256(preimage).digest()).digest(), 'big')


@unittest.skipUnless(kernels.built('nonce_kernel'), 'the nonce kernel is not built: run solver/build.sh')
class NonceKernelMatchesPython(unittest.TestCase):
    def test_made_up_preimages_of_every_alignment(self):
        rnd = random.Random(7)
        a, L = predicate.bounds(59)                         # loose bounds: a few tries in a hundred pass
        keys = sorted(rnd.randrange(1, N) for _ in range(12))
        meta = [(i // 2, 1 if i % 2 else -1) for i in range(12)]
        total = 0
        for case in range(72):
            at = case if case < 64 else rnd.randrange(64)   # the sequence number's offset in its block
            whole = rnd.randbytes(64 * rnd.randrange(0, 4) + at)
            after = rnd.randbytes(rnd.randrange(0, 200))
            rest = rnd.randbytes(rnd.choice((0, 1, 40, 43, 55, 56, 119, 300)))
            start = rnd.choice((0, 1, 255, 0xfffff000, 0xffffffff - 600, rnd.randrange(1 << 32)))
            count = min(600, (1 << 32) - start)
            expected = []
            for sequence in range(start, start + count):
                end = struct.pack('<I', sequence) + rest
                found = legacy._lookup(keys, meta, 2 * (number(after + end) - number(whole + end)) % N, a, L)
                if found: expected.append((sequence, *found))
            kernel = legacy_nonce.Kernel(whole, after, rest, keys, meta, a, L, threads=1 + case % 3)
            try:
                with self.subTest(at=at, after=len(after), rest=len(rest), start=start):
                    self.assertEqual(kernel.scan(start, count), (expected, count))
            finally:
                kernel.close()
            total += len(expected)
        self.assertGreater(total, 500, 'too few tries pass: the test would show little')

    def test_overflow_retries_and_closed_handle(self):
        seed, D, t, K, Ns, spends = fixtures.SMALL['restarts']
        lock = fixtures.make_lock(seed, D, t, K, Ns)
        pre = legacy._Pre(*fixtures.spend_of(lock, spends[0]))
        count = 8000
        expected = [(seq, *hit) for seq in range(count)
                    if (hit := on_solver.nonce_hit(lock, pre, seq, 500_000_000))]
        self.assertGreater(len(expected), 2)
        with mock.patch.object(legacy_nonce, 'MAX_HITS', 2):
            with legacy_nonce.at_locktime(lock, pre, 500_000_000, threads=2) as kernel:
                hits, done = [], 0
                while done < count:
                    found, scanned = kernel.scan(done, count - done)
                    self.assertGreater(scanned, 0)
                    hits.extend(found)
                    done += scanned
                self.assertEqual(hits, expected)
                for start, length in ((-1, 1), (0, -1), ((1 << 32) - 1, 2)):
                    with self.assertRaises(ValueError): kernel.scan(start, length)
                self.assertEqual(kernel.scan(1 << 32, 0), ([], 0))
            with self.assertRaisesRegex(RuntimeError, 'closed'): kernel.scan(0, 1)
            kernel.close()

    def test_a_lock(self):
        seed, D, t, K, Ns, spends = fixtures.SMALL['restarts']
        lock = fixtures.make_lock(seed, D, t, K, Ns)
        pre = legacy._Pre(*fixtures.spend_of(lock, spends[0]))
        locktime, count = 500_000_123, 40_000
        expected = []
        for sequence in range(count):
            found = on_solver.nonce_hit(lock, pre, sequence, locktime)
            if found: expected.append((sequence, *found))
        self.assertGreater(len(expected), 3)
        kernel = legacy_nonce.at_locktime(lock, pre, locktime)
        try:
            self.assertEqual(kernel.scan(0, count), (expected, count))
            self.assertEqual(kernel.scan(1000, 9001), ([h for h in expected if 1000 <= h[0] < 10_001], 9001))
        finally:
            kernel.close()


@unittest.skipUnless(kernels.built('nonce_kernel') and fixtures.cpu_solver(), 'the kernel or the solver is not built: run solver/build.sh')
class SearchWithTheKernelsNonces(unittest.TestCase):
    def test_the_same_result_as_the_search_on_the_solver(self):
        want = legacy_search.expected()
        for name, lock, outpoint, outputs in fixtures.cases():
            with self.subTest(case=name):
                found = legacy_nonce.search(lock, outpoint, outputs, fixtures.cpu_solver(), log=None)
                self.assertEqual(fixtures.result(found), want[name])

    def test_the_spend_is_accepted_and_an_altered_one_refused(self):
        asked = False
        for name, lock, seed in fixtures.spend_cases():
            with self.subTest(lock=name):
                found = legacy_nonce.search(lock, *fixtures.spend_of(lock, seed), fixtures.cpu_solver(), log=None)
                asked |= fixtures.check_spend(self, lock, seed, found)
        if not asked: print('\n  (verifier/ is not built: the consensus library was not asked)', file=sys.stderr)


if __name__ == '__main__':
    unittest.main()
