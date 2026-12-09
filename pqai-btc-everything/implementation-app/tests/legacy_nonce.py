#!/usr/bin/env python3
"""Tests of the nonce kernel and the search with its nonces (qsb2/legacy_nonce.py, solver/nonce_kernel.cpp):
python3 tests/legacy_nonce.py. No node; needs solver/build.sh. With QSB_PLAIN_SHA=1, the build without the SHA-256
instructions.

1. The kernel reports exactly the sequence numbers that pass in Python: on made-up preimages of every alignment,
   against hashlib and legacy._lookup (the sequence number can lie anywhere in a 64-byte block, or across two), and
   on a real lock against legacy_four_solver.nonce_hit.
2. The bound behind the kernel's test on the leading bits of the two digests.
3. The search with the kernel's nonces returns what legacy_four_solver.search returns (tests/legacy_search.py), and
   its spends are accepted.
"""
import hashlib
import os
import random
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legacy_fixtures as fixtures  # noqa: E402
import legacy_search  # noqa: E402
from qsb2 import cli, kernels, legacy, legacy_four_solver as on_solver, legacy_nonce, predicate  # noqa: E402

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

    def test_the_bound_behind_the_leading_bits_test(self):
        """The kernel skips a try from the leading 64 bits of its two digests, t1 and t0: it relies on the leading
        64 bits of 2 (z1 - z0) mod n being 2 (t1 - t0) + c modulo 2^64 with c from -4 to 2, for digests below n."""
        rnd = random.Random(11)
        edges = [0, 1, 2, N - 1, N - 2, N // 2, N // 2 + 1, (N - 1) // 2, 1 << 192, (1 << 192) - 1, 1 << 255,
                 (1 << 255) - 1, 1 << 128, (1 << 129) - 1, N - (1 << 192), N - (1 << 129)]
        numbers = edges + [rnd.randrange(N) for _ in range(300)]
        numbers += [(z + d) % N for z in edges for d in (-(1 << 191), 1 << 191, -3, 3)]
        seen = set()
        for z1 in numbers:
            for z0 in numbers + [(z1 + d) % N for d in (-1, 1, N // 2, N // 2 + 1, 1 << 192)]:
                c = ((2 * (z1 - z0) % N >> 192) - 2 * ((z1 >> 192) - (z0 >> 192))) % (1 << 64)
                c -= (c >= 1 << 63) << 64
                seen.add(c)
        self.assertTrue(seen <= set(range(-4, 3)), sorted(seen))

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

    def test_the_command_lines_builder_with_kernels(self):
        name, lock, outpoint, outputs = fixtures.cases()[0]
        lines = []
        tx, sol = cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, how=fixtures.cpu_solver(), kernels=True)
        want = legacy_search.expected()[name]
        self.assertEqual((tx.inputs[0].sequence, tx.locktime, sol['pick'], sol['subs']),
                         (want['sequence'], want['locktime'], want['pick'], want['subs']))
        self.assertIn('found by the nonce kernel', lines[-1])
        with self.assertRaises(SystemExit):
            cli.legacy_build_spend(lock, outpoint, outputs, log=lines.append, how='python', kernels=True)


if __name__ == '__main__':
    unittest.main()
