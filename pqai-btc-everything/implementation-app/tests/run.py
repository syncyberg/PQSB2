#!/usr/bin/env python3
"""Tests. python3 tests/run.py: the quick tier, about a minute, no node. With --regtest and BITCOIN_BIN set: both locks
funded, spent and mined on a regtest node as well. The consensus checks run where verifier/ is built, and the
solver's where solver/ is built; otherwise they are reported as skipped."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qsb2 import check, ecc, legacy, legacy_four, legacy_four_solver, model, p2wsh, p2wsh_pins, p2wsh_tags, predicate as pr, solver  # noqa: E402
from qsb2.script import find_and_delete, push, parse, push_value, encode_num, decode_num, is_strict_der, hash160, count_ops  # noqa: E402
from qsb2.tx import Tx, Input, parse_tx, script_of_address, segwit_address  # noqa: E402

failed, skipped = [], []


def test(name, good, detail=''):
    print(f"  {'ok  ' if good else 'FAIL'} {name}" + (f'   [{detail}]' if detail else ''))
    if not good: failed.append(name)


def skip(name, why):
    print(f'  skip {name}   [{why}]'); skipped.append(name)


def near(x, want, places=3):
    return round(x, places) == want


def basics():
    print('basics')
    key = 0x1e99423a4ed27608a15a2616a2b0e9e52ced330ac530edcc32c8ffc6a526aedd
    z = int.from_bytes(hashlib.sha256(b'qsb2').digest(), 'big')
    r, s = ecc.sign(key, z)
    test('ECDSA: a signature verifies, low s, and fails for another digest',
         ecc.verify(ecc.mul(key), z, r, s) and s <= ecc.N // 2 and not ecc.verify(ecc.mul(key), z + 1, r, s))
    sig = ecc.der(r, s)
    test('DER: encode and parse back', ecc.parse_der(sig) == (r, s, 1))
    lk = p2wsh.Lock.generate(p2wsh.TEST_LIMITS); d = p2wsh.to_json(lk, 'regtest')
    old = {k: x for k, x in d.items() if k != 'clamp'}
    test('a lock file of the P2WSH lock with no pins, already funded: read back, with clamp: false and without the key',
         p2wsh_pins.from_json(d).script == lk.script and p2wsh_pins.from_json(old).script == lk.script
         and p2wsh_tags.from_json(d).script == lk.script and p2wsh_tags.from_json(old).script == lk.script)
    test('bech32: the BIP 173 vector', segwit_address('main', 0, bytes.fromhex('751e76e8199196d454941c45d1b3a323f1433bd6'))
         == 'bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4')
    test('bech32: decoded back to its script', script_of_address('bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4', 'main')
         == bytes.fromhex('0014751e76e8199196d454941c45d1b3a323f1433bd6'))
    a, b = b'\x01\x02', b'\x03'
    s = push(a) + push(b) + push(a) + bytes([0x4c, 3]) + push(a)[:3]       # the third push of a sits inside PUSHDATA1
    test('FindAndDelete: removes pushes at opcode boundaries only', find_and_delete(s, a) == push(b) + bytes([0x4c, 3]) + push(a)[:3])
    test('the fixed r: X(((q + 1) / 2) G), 21 bytes', pr.r == ecc.mul((ecc.N + 1) // 2)[0] % ecc.N and ecc.der_len(pr.r) == 21)
    test('the dummy signatures\' first numbers: the table is the x-coordinates below 128, computed again',
         list(legacy.DUMMY_X) == [x for x in range(1, 128) if ecc.lift_x(x)], f'{len(legacy.DUMMY_X)} numbers')


def _plain_mul(k, pt=ecc.G):
    """k pt by doubling and adding in affine coordinates, one inversion a step: what ecc.mul is checked against."""
    k %= ecc.N
    out, step = ecc.INF, pt
    while k:
        if k & 1: out = ecc.add(out, step)
        step = ecc.add(step, step)
        k >>= 1
    return out


def _plain_verify(pub, z, r, s):
    if pub is ecc.INF or not (1 <= r < ecc.N and 1 <= s < ecc.N): return False
    w = ecc.inv(s)
    pt = ecc.add(_plain_mul(z * w), _plain_mul(r * w, pub))
    return pt is not ecc.INF and pt[0] % ecc.N == r


def curve():
    """ecc.mul and ecc.verify, which run in Jacobian coordinates with tables, against doubling and adding in affine
    coordinates: the same points and the same verdicts, at the edges and at random."""
    print('the curve arithmetic against plain doubling and adding')
    n = ecc.N
    rnd = __import__('random').Random(11)
    edge = [0, 1, 2, 3, 15, 16, 17, 255, 256, n - 2, n - 1, n, n + 1, (n + 1) // 2, 1 << 255, (1 << 256) - 1,
            int('f' * 64, 16) % n, int('10' * 32, 16), int('0f' * 32, 16), 1 << 252, 15 << 252]
    ks = edge + [rnd.randrange(n) for _ in range(40)] + [rnd.randrange(1 << b) for b in (5, 17, 64, 129, 200)]
    test(f'k G for {len(ks)} scalars, the edges included', all(ecc.mul(k) == _plain_mul(k) for k in ks))
    pts = [ecc.mul(2), ecc.lift_x(5), ecc.mul(rnd.randrange(n)), ecc.neg(ecc.G)]
    test(f'k Q for {len(ks)} scalars and {len(pts)} points', all(ecc.mul(k, q) == _plain_mul(k, q) for q in pts for k in ks[::2]))
    test('k of the point at infinity, and 0 Q', ecc.mul(5, ecc.INF) is ecc.INF and ecc.mul(0, pts[0]) is ecc.INF
         and ecc.mul(n, pts[1]) is ecc.INF)
    cases = []
    for _ in range(12):
        key, z = rnd.randrange(1, n), rnd.randrange(n)
        r, s = ecc.sign(key, z)
        pub = _plain_mul(key)
        cases += [(pub, z, r, s), (pub, z + 1, r, s), (pub, z, r, n - s), (pub, z, s, r), (ecc.neg(pub), z, r, s)]
    for d in (1, 2, rnd.randrange(1, n)):                # u1 G = u2 Q, a doubling, and u1 G = -u2 Q, the point at infinity
        q, r, s = _plain_mul(d), rnd.randrange(1, n), rnd.randrange(1, n)
        cases += [(q, r * d % n, r, s), (q, -r * d % n, r, s), (q, 0, r, s)]
    cases += [(ecc.INF, 5, 1, 1), (ecc.G, 5, 0, 1), (ecc.G, 5, 1, 0), (ecc.G, 5, n, 1), (ecc.G, 5, 1, n)]
    got = [ecc.verify(*c) for c in cases]
    test(f'ECDSA verdicts for {len(cases)} signatures, right and wrong, {sum(got)} accepted',
         got == [_plain_verify(*c) for c in cases] and sum(got) >= 24)


def figures():
    print('the figures of SegWit PQSB at level 80')
    lock = p2wsh_tags.TagLock.level(80)
    test('the script: 2,686 bytes and 201 operations', (len(lock.script), lock.ops()) == (2686, 201))
    test('the correction delta: 2^-90.197 at 58 and 2^-82.304 at 59', near(math.log2(pr.delta(58)), -90.197) and near(math.log2(pr.delta(59)), -82.304))
    test('the forger\'s bound 2^-80.00', near(math.log2(lock.forgery_bound()), -80.00, 2))
    test('the signer: 2^27.46 tries', near(math.log2(lock.owner_tries()), 27.46, 2), f'2^{math.log2(lock.owner_tries()):.3f}')
    old = p2wsh_pins.PinLock.level(80)
    test('the earlier lock with pins at level 80, still spent: 1,985 bytes, the bound 2^-80.09, 2^31.79 tries',
         len(old.script) == 1985 and near(math.log2(old.forgery_bound()), -80.09, 2) and near(math.log2(old.owner_tries()), 31.79, 2))


def mainnet():
    print('the P2WSH spend on mainnet, from public data')
    out = subprocess.run([sys.executable, '-m', 'qsb2', 'check-mainnet'], cwd=ROOT, capture_output=True, text=True).stdout
    test('check-mainnet', 'RESULT: matches the first version of the P2WSH lock' in out, out.strip().splitlines()[-1] if out else 'no output')


def p2wsh_spends():
    print('P2WSH: spends at test limits')
    lock = p2wsh.Lock.generate(p2wsh.TEST_LIMITS)
    amount = 100_000
    fund = Tx(2, 0); fund.inputs.append(Input('aa' * 32, 0))
    fund.outputs = [(amount, b'\x00\x20' + hashlib.sha256(lock.script).digest())]
    tx = Tx(2, 0); tx.inputs.append(Input(fund.txid(), 0)); tx.outputs.append((98_000, b'\x00\x14' + bytes(range(20))))
    sol, tries = lock.search(tx, amount)
    tx.inputs[0].witness = lock.witness(tx, amount, sol)
    w = tx.inputs[0].witness
    good, why, _ = model.run(lock.script, w[:-1], tx, 0, amount, legacy=False)
    test('found by Python, accepted by the model', good, f'{tries} tries; {why}')
    test('relay rules hold', not model.p2wsh_relay_rules(w))
    c = check.consensus(tx.serialize().hex(), fund.serialize().hex(), 0)
    (skip if c is None else test)('accepted by Bitcoin Core\'s consensus library', *(('verifier/ not built',) if c is None else (c,)))

    def refused(name, wit=None, outputs=None):
        t2 = Tx(2, tx.locktime); t2.inputs.append(Input(tx.inputs[0].txid, 0, tx.inputs[0].sequence, witness=wit or w))
        t2.outputs = outputs or tx.outputs
        good, why, _ = model.run(lock.script, t2.inputs[0].witness[:-1], t2, 0, amount, legacy=False)
        c = check.consensus(t2.serialize().hex(), fund.serialize().hex(), 0)
        test(f'refused: {name}', not good and c is not True, why)
    refused('one satoshi less paid', outputs=[(97_999, tx.outputs[0][1])])
    j0 = lock.indexes([sol[0][0]])[0]
    other = (j0 + 1) % (lock.n - 0)
    w2 = list(w); w2[-2] = __import__('qsb2.script', fromlist=['encode_num']).encode_num(other)
    refused('the first index pointing at another commitment', w2)
    w3 = list(w); w3[-3 - 5], w3[-3] = w3[-3], w3[-3 - 5]                   # the openings of the first two positions swapped
    refused('the openings of two positions swapped', w3)
    w4 = list(w); w4[-5] = w4[-5][:-2] + bytes([w4[-5][-2] ^ 1, w4[-5][-1]])
    refused('T of the first position changed in its last byte', w4)
    # the Python search tests the strictest position first, from hash states; every locktime tested whole must agree
    same, found = True, 0
    for k in range(2):
        lk = p2wsh.Lock.generate((59, 59, 58) + (59,) * 7)
        ta, tb = Tx(2, 0), Tx(2, 0)
        for t in (ta, tb): t.inputs.append(Input('bc' * 32, k)); t.outputs.append((90_000, b'\x00\x14' + bytes(20)))
        got = lk.search(tb, amount, 100_000)
        ta.inputs[0].sequence, want = tb.inputs[0].sequence, (None, 100_000)
        for n, lt in enumerate(range(p2wsh.LOCKTIME_START, p2wsh.LOCKTIME_START + 100_000), 1):
            ta.locktime = lt
            sol = lk.try_tx(ta, amount)
            if sol and lk.items_ok(ta, amount, sol): want = (sol, n); break
        same &= got == want and ta.locktime == tb.locktime; found += got[0] is not None
    test('the Python search at one position of 58 bytes: the solution and the tries of testing every locktime whole',
         same and found, f'{found} of 2 found')
    path = solver.default_solver()
    if not path: return skip('the solver finds a spend', 'solver/ not built')
    lock2 = p2wsh.Lock.generate((58, 58) + (59,) * 8)
    t3 = Tx(2, 0); t3.inputs.append(Input('bb' * 32, 1)); t3.outputs.append((90_000, b'\x00\x14' + bytes(20)))
    sol, tries, secs = solver.search(lock2, t3, amount, path)
    t3.inputs[0].witness = lock2.witness(t3, amount, sol)
    good, why, _ = model.run(lock2.script, t3.inputs[0].witness[:-1], t3, 0, amount, legacy=False)
    test(f'{os.path.basename(path)} finds a spend with two positions at 58 bytes, 2^{math.log2(lock2.owner_tries()):.1f} expected',
         good, f'{tries:,} tries, {secs:.0f} s')


def p2wsh_solver_hits():
    """The solver's mode 4 against Python at test limits: over a range of locktimes, the reported hits must be exactly
    the locktimes at which Lock.try_tx finds a solution; for a CPU build at every width (--lanes)."""
    print('the solver\'s mode 4, the P2WSH lock, against Python, at test limits')
    builds = solver_builds()
    if not builds: return skip('the solver\'s mode 4', 'solver/ not built')
    for h, n_coms in ((10, 90), (9, 79)):
        lock, level = p2wsh.Lock.generate((59,) * h, n_coms), f'{h} positions, {n_coms} commitments'
        tx = Tx(2, 0); tx.inputs.append(Input('c5' * 32, 2, p2wsh.SEQ_NO_RELATIVE | 9)); tx.outputs.append((77_000, b'\x00\x14' + bytes(range(20))))
        lt0, n = solver.LOCKTIME_START + 12_345, 1 << 12
        want = set()
        for lt in range(lt0, lt0 + n):
            tx.locktime = lt
            if lock.try_tx(tx, 80_000): want.add(lt)
        for b in builds:
            for ex in ([[]] + [['--lanes', k] for k in (0, 1, 4, 8, 16)] if solver.is_cpu(b) else [['--batch', 256]]):
                lines = solver._run(b, [solver.job(lock, tx, 80_000, lt0, n)], ['--max-hits', 1 << 30] + ex, cpu_batch=256)
                got = [int(x[1][2:]) for x in lines if x and x[0] == 'HIT']
                test(f'{os.path.basename(b)}, {level}{", " + " ".join(map(str, ex)) if ex and solver.is_cpu(b) else ""}: '
                     f'{len(want)} hits over {n:,} locktimes, as Python', set(got) == want and len(got) == len(want), f'{len(got)} reported')
    # The lock with tags: the solver reports the locktimes at which every position has an opening, each used once, as
    # for the lock above; the tags and the cap are then asked in Python, which keeps a part of them.
    for bits in (80, 77):
        lock = p2wsh_tags.TagLock.level(bits, test=True); level = f'the lock with tags, {lock.h} positions, {lock.n} commitments'
        tx = Tx(2, 0); tx.inputs.append(Input('c5' * 32, 2, p2wsh.SEQ_NO_RELATIVE | 9)); tx.outputs.append((77_000, b'\x00\x14' + bytes(range(20))))
        lt0, n = solver.LOCKTIME_START + 12_345, 1 << 12
        want, kept = set(), set()
        for lt in range(lt0, lt0 + n):
            tx.locktime = lt
            if p2wsh.Lock.try_tx(lock, tx, 80_000): want.add(lt)
            if lock.try_tx(tx, 80_000): kept.add(lt)
        for b in builds:
            lines = solver._run(b, [solver.job(lock, tx, 80_000, lt0, n)], ['--max-hits', 1 << 30] + ([] if solver.is_cpu(b) else ['--batch', 256]), cpu_batch=256)
            got = [int(x[1][2:]) for x in lines if x and x[0] == 'HIT']
            test(f'{os.path.basename(b)}, {level}: {len(want)} hits over {n:,} locktimes, as Python without the tags; '
                 f'{len(kept)} of them have tags within the cap of {lock.cutoff}',
                 set(got) == want and len(got) == len(want) and kept <= want and 0 < len(kept) < len(want), f'{len(got)} reported')


def legacy_fundtx_key():
    """legacy fundtx --key: the funding signed here from an ordinary P2WPKH key, checked against its paying output."""
    print('legacy: the funding transaction signed from a key')
    import json, tempfile
    with tempfile.TemporaryDirectory() as d:
        key = 0x5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a     # a test key, for this test only
        pub = ecc.compress(ecc.mul(key)); h = __import__('qsb2.script', fromlist=['hash160']).hash160(pub)
        json.dump(dict(network='regtest', key='%064x' % key), open(os.path.join(d, 'key.json'), 'w'))
        prev = Tx(2, 0); prev.inputs.append(Input('ee' * 32, 1)); prev.outputs = [(1_000, b'\x51'), (63_000, b'\x00\x14' + h)]
        open(os.path.join(d, 'prev.hex'), 'w').write(prev.serialize().hex())
        lock = legacy_four.Lock.level(124, (58, 58, 58, 58))
        json.dump(legacy_four.to_json(lock, 'regtest'), open(os.path.join(d, 'lock.json'), 'w'))
        args = ['legacy', 'fundtx', os.path.join(d, 'lock.json'), '--input', f'{prev.txid()}:1', '--input-sats', '63000',
                '--value', '18288', '--change', segwit_address('regtest', 0, h), '--fee', '44712',
                '--key', os.path.join(d, 'key.json'), '--prev', os.path.join(d, 'prev.hex')]
        p = subprocess.run([sys.executable, '-m', 'qsb2'] + args, cwd=ROOT, capture_output=True, text=True)
        c = check.consensus(p.stdout.strip(), prev.serialize().hex(), 1) if p.returncode == 0 else False
        (skip if c is None else test)('signed from the key, one output paying the lock: the consensus library accepts the input',
                                      *(('verifier/ not built',) if c is None else (c and 'change 0' in p.stderr, p.stderr.strip()[-80:])))
        bad = list(args); bad[bad.index('--input-sats') + 1] = '63001'; bad[bad.index('--fee') + 1] = '44713'
        p = subprocess.run([sys.executable, '-m', 'qsb2'] + bad, cwd=ROOT, capture_output=True, text=True)
        test('refused: an amount that is not the paying output\'s', p.returncode != 0 and 'does not pay this key' in p.stderr,
             p.stderr.strip()[-60:])


def solver_builds():
    builds = [check.binary_in(solver.SOLVER_DIR, b)
              for b in ('search_cpu', 'search_shani_cpu', 'search_armsha_cpu', 'search', 'search_metal')]
    return [b for b in builds if b]


def legacy_four_solver_hits():
    """The solver's modes 7 and 8 against Python, at D = 59 where about one try in three or four passes, for the sizes
    of level 124 (t = 4, 4, 4; K = 206) and of level 140 (t = 3, 4, 5; K = 230): over a range of sequence numbers and
    three ranges of subset ranks for each component, the reported hits (with the scalar and its sign) must be exactly
    those Python finds; and the first find of the Python search itself must be the solver's first hit."""
    print('the solver\'s modes 7 and 8, the legacy lock with four components, against Python, at D = 59')
    builds = solver_builds()
    if not builds: return skip('the solver\'s modes 7 and 8', 'solver/ not built')
    f4 = legacy_four_solver
    for level in (124, 140):
        lock = legacy_four.Lock.level(level, (59,) * 4)
        pre = legacy._Pre(('d4' * 32, 1), [(66_000, b'\x00\x14' + bytes(range(20)))])
        lt, seq0, nseq = 600_000_321, 70_000, 1 << 12
        want = {(s,) + h for s in range(seq0, seq0 + nseq) for h in [f4.nonce_hit(lock, pre, s, lt)] if h}
        tl = pre.tail(seq0 + 3, lt)
        taken, comps = set(), []
        for i in (1, 2, 3):                                  # each component among the entries the earlier ones left
            comps.append(f4.Component(lock, i, pre, tl, taken)); taken |= set(comps[-1].entry[-lock.t[i - 1]:])
        sub_want = {}
        for comp in comps:
            for r0 in (0, comp.subsets // 3 + 4_321, comp.subsets - 1024):
                sub_want[(comp.i, r0)] = {(r,) + h for r in range(r0, r0 + 1024) for h in [comp.hit(comp.unrank(r))] if h}
        # the Python search's own functions: its first nonce, and its first subset for the last few first positions
        codeX, codeY = f4._codes(lock)
        hX = pre.state(len(codeX)); hX.update(codeX); hY = pre.state(len(codeY)); hY.update(codeY)
        keys, meta = lock.table(0)
        legacy._init({'hX': hX, 'hY': hY, 'D0': 59, 'outs': pre.outs, 'keys': keys, 'meta': meta})
        py_seq, py_hit, _ = legacy._search_nonce((seq0, 1, nseq, lt))
        firsts = []
        for comp in comps:
            q = legacy_four._subset_state(lock, comp.i, pre, tl, set(range(1, lock.K + 1)) - set(comp.entry))
            legacy._init({'sub': {comp.i: q}})
            c0 = comp.n - comp.t - 6
            got, _ = legacy._search_subset((comp.i, c0))
            firsts.append((comp, c0, got))
        test(f'level {level} sizes: unrank and rank are inverse; the Python search\'s positions are the components\'',
             all(f4.rank(c.unrank(r), c.n) == r for c in comps for r in (0, 1, c.subsets // 2, c.subsets - 1))
             and all([p for p, _ in legacy_four._subset_state(lock, c.i, pre, tl, set(range(1, lock.K + 1)) - set(c.entry))['pos']] == c.pos
                     for c in comps))
        for b in builds:
            name = os.path.basename(b)
            small = [] if solver.is_cpu(b) else ['--batch', f4.SMALL_BATCH]
            got, (n, _) = f4.run_nonce(lock, pre, lt, seq0, nseq, b, 1 << 30, small, cpu_batch=f4.SMALL_BATCH)
            test(f'{name}, level {level} sizes, component 0: {len(want)} hits over {nseq:,} sequence numbers, scalars and '
                 'signs as Python', set(got) == want and n == nseq, f'{len(got)} reported')
            got, _ = f4.run_nonce(lock, pre, lt, seq0, nseq, b, 1, small, cpu_batch=f4.SMALL_BATCH)
            test(f'{name}, level {level} sizes, component 0: the first hit is the Python search\'s first nonce',
                 got and (got[0][0], got[0][1:]) == (py_seq, py_hit), f'{got[:1]} against {py_seq}, {py_hit}')
            for comp in comps:
                for (i, r0), w in sub_want.items():
                    if i != comp.i: continue
                    for run in (1, 7, 16):
                        got, (n, _) = f4.run_subset(comp, r0, 1024, b, 1 << 30, small + ['--run', run], cpu_batch=f4.SMALL_BATCH)
                        test(f'{name}, level {level} sizes, component {i} (t = {comp.t}, {comp.n} entries free), runs of '
                             f'{run}: {len(w)} hits over ranks {r0:,} to {r0 + 1023:,}, as Python', set(got) == w and n == 1024,
                             f'{len(got)} reported')
            for lanes in ((0, 1, 4, 8, 16) if solver.is_cpu(b) else ()):     # a CPU build's widths; 0: the kernels a GPU runs
                ex = ['--lanes', lanes]
                good = set(f4.run_nonce(lock, pre, lt, seq0, nseq, b, 1 << 30, ex, cpu_batch=f4.SMALL_BATCH)[0]) == want
                good = good and all(set(f4.run_subset(c, r0, 1024, b, 1 << 30, ex, cpu_batch=f4.SMALL_BATCH)[0]) == w
                                    for c in comps for (i, r0), w in sub_want.items() if i == c.i)
                test(f'{name}, level {level} sizes, --lanes {lanes}: every component\'s hits as Python', good)
            for comp, c0, py in firsts:
                r0 = f4.rank(list(range(c0, c0 + comp.t)), comp.n)
                got, _ = f4.run_subset(comp, r0, comp.subsets - r0, b, 1, small, cpu_batch=f4.SMALL_BATCH)
                mine = (comp.subset(comp.unrank(got[0][0])), got[0][1:]) if got else None
                theirs = (sorted(py[0]), py[1]) if py else None
                test(f'{name}, level {level} sizes, component {comp.i}: the first hit from first position {c0} is the '
                     'Python search\'s', mine == theirs and theirs is not None, f'{mine} against {theirs}')


def legacy_default_solver():
    """Reference solver selection; optimized CLI dispatch is covered in legacy_optimized.py."""
    print('legacy: reference solver selection')
    f4, saved = legacy_four_solver, (legacy_four_solver.default_solver, legacy_four_solver.cpu_has_sha)
    d = solver.SOLVER_DIR
    try:
        for name, sha, want in (('search_cpu', True, None), ('search_cpu', False, 'search_cpu'),
                                ('search_shani_cpu', True, 'search_shani_cpu'), ('search_armsha_cpu', True, 'search_armsha_cpu'),
                                ('search', True, 'search'), ('search_metal', True, 'search_metal'), (None, True, None)):
            f4.default_solver = lambda: name and os.path.join(d, name)
            f4.cpu_has_sha = lambda: sha
            got = f4.default_legacy_solver()
            test(f'only {name or "no build"}, {"with" if sha else "without"} the SHA instructions: '
                 f'{want or "Python"}', got == (want and os.path.join(d, want)), str(got))
    finally:
        f4.default_solver, f4.cpu_has_sha = saved


def segwit_default_solver():
    """The SegWit commands' default search (solver.segwit_solver): with a GPU build and a CPU build with the SHA-256
    instructions both built, the faster of the two as measured on the lock, for a search long enough to be worth the
    two runs; default_solver otherwise."""
    print('SegWit: the search the commands choose')
    import shutil, tempfile
    saved = solver.SOLVER_DIR, solver.rate
    long, short = p2wsh_tags.TagLock.level(88), p2wsh_tags.TagLock.level(80)      # 2^35.46 and 2^27.46 expected tries
    try:
        with tempfile.TemporaryDirectory() as d:
            solver.SOLVER_DIR = d
            def have(*names):
                for f in os.listdir(d): os.unlink(os.path.join(d, f))
                for n in names:
                    with open(os.path.join(d, n), 'w') as f: f.write('#!/bin/sh\n')
                    os.chmod(os.path.join(d, n), 0o755)
            def pick(rates, lock=long, **kw):
                runs, log = [], []
                solver.rate = lambda lk, path, seconds: (runs.append((os.path.basename(path), seconds)) or
                                                         (int(rates[os.path.basename(path)] * seconds), seconds))
                got = solver.segwit_solver(lock, log=log.append, **kw)
                return got and os.path.basename(got), runs, log
            both = [('search_metal', solver.PICK_SECONDS), ('search_armsha_cpu', solver.PICK_SECONDS)]
            have('search_metal', 'search_armsha_cpu', 'search_cpu')
            got, runs, log = pick({'search_metal': 57e6, 'search_armsha_cpu': 85e6})
            test('a GPU build and a faster CPU build, a long search: both timed on the lock, the CPU build taken, one line logged',
                 got == 'search_armsha_cpu' and runs == both and len(log) == 1 and 'search_armsha_cpu searches' in log[0], f'{got}; {log}')
            got, runs, log = pick({'search_metal': 300e6, 'search_armsha_cpu': 85e6})
            test('the GPU build faster: the GPU build taken', got == 'search_metal' and runs == both and 'search_metal searches' in log[0], str(got))
            got, runs, log = pick({'search_metal': 50e6, 'search_armsha_cpu': 50e6})
            test('the two level: the GPU build, as before', got == 'search_metal' and runs == both, str(got))
            got, runs, log = pick({'search_metal': 57e6, 'search_armsha_cpu': 85e6}, lock=short)
            test('a search expected under PICK_TRIES tries: nothing timed, the build default_solver names',
                 short.owner_tries() < solver.PICK_TRIES <= long.owner_tries() and got == 'search_metal' and not runs and not log, f'{got}, {runs}')
            got, runs, log = pick({'search_metal': 57e6, 'search_armsha_cpu': 85e6}, lock=short, always=True)
            test('the same with always, as p2wsh rate asks: both timed, the faster taken', got == 'search_armsha_cpu' and runs == both, str(got))
            for names, want in ((('search_metal', 'search_cpu'), 'search_metal'), (('search_armsha_cpu', 'search_cpu'), 'search_armsha_cpu'),
                                (('search', 'search_shani_cpu'), None), (('search_cpu',), 'search_cpu'), ((), None)):
                have(*names)
                got, runs, log = pick({'search': 9e9, 'search_shani_cpu': 2e7})
                if want is None and names:
                    test('search with search_shani_cpu: both timed, search taken', got == 'search' and len(runs) == 2, str(got))
                else:
                    test(f'only {" and ".join(names) or "no build"}: nothing timed, {want or "none"}', got == want and not runs and not log, str(got))
            solver.rate = saved[1]
            real = next((n for n in ('search_armsha_cpu', 'search_shani_cpu') if check.binary_in(saved[0], n)), None)
            if not real: return skip('two real builds timed', 'no CPU build with the SHA-256 instructions in solver/')
            have()
            for n in ('search', real): shutil.copy(os.path.join(saved[0], real), os.path.join(d, n))     # a copy stands in for the GPU build
            log = []
            got = solver.segwit_solver(short, log=log.append, always=True)
            test(f'two copies of {real}, one named search: each is run on the lock and one of them is taken',
                 got in (os.path.join(d, 'search'), os.path.join(d, real)) and len(log) == 1 and ' tries a second on this lock' in log[0], log[0] if log else str(got))
            from qsb2 import cli
            tx = cli.p2wsh_build_spend(p2wsh_tags.TagLock.level(64), 'regtest', 'cd' * 32 + ':0', 100_000, segwit_address('regtest', 0, bytes(20)),
                                       2_000, log=log.append)
            test('p2wsh_build_spend with no solver named searches with the build chosen (a short search: nothing timed)',
                 'found by search:' in log[-1] and sum(' tries a second on this lock' in x for x in log) == 1 and len(tx.inputs[0].witness) > 1, log[-1])
    finally:
        solver.SOLVER_DIR, solver.rate = saved


def legacy_four_solver_spend():
    """A spend at D = 58 found by the solver, for the sizes of level 124 and of level 140."""
    print('legacy, four components: spends at D = 58 found by the solver')
    path = solver.default_solver()
    if not path: return skip('a spend found by the solver', 'solver/ not built')
    for level in (124, 140):
        lock = legacy_four.Lock.level(level, (58,) * 4)
        fund = Tx(2, 0); fund.inputs.append(Input('5e' * 32, level)); fund.outputs = [(50_000, lock.script)]
        fh = fund.serialize().hex()
        outputs = [(45_000, b'\x00\x14' + bytes(range(20)))]
        seq, lt, sol, fig = legacy_four_solver.search(lock, (fund.txid(), 0), outputs, path, log=None)
        tx = legacy.spend_tx((fund.txid(), 0), seq, lt, outputs)
        tx.inputs[0].script_sig = lock.script_sig(tx, sol)
        stack = [push_value(o, it) for o, it in parse(tx.inputs[0].script_sig)]
        ok, why, _ = model.run(lock.script, stack, tx, 0)
        cc = check.consensus(tx.serialize().hex(), fh, 0)
        test(f'level {level} sizes, {os.path.basename(path)}: found ({fig["nonces"]} nonce(s), {fig["nonce_tries"]:,} nonce '
             f'and {sum(fig["subset_tries"]):,} subset tries), accepted by the model and the consensus library',
             ok and cc is not False, f'{why}; consensus {cc}')
        t2 = legacy.spend_tx((fund.txid(), 0), seq, lt, [(44_999, outputs[0][1])]); t2.inputs[0].script_sig = tx.inputs[0].script_sig
        test(f'level {level} sizes: refused with one satoshi less', not model.run(lock.script, stack, t2, 0)[0]
             and check.consensus(t2.serialize().hex(), fh, 0) is not True)


def p2wsh_levels():
    print('SegWit PQSB: the ten levels, the lock with tags')
    a, b_, c = (2686, 113, 8, 'AllBlCllllf', '422', 1), (2686, 113, 8, 'AlBllCllllf', '224', 2), (2036, 82, 9, 'AllBlClllllf', '424', 4)
    want = {64: (a, 11.46, -64.0), 72: (a, 19.46, -72.0), 77: (c, 24.9, -77.0), 79: (b_, 26.99, -79.0), 80: (a, 27.46, -80.0),
            85: (c, 32.9, -85.0), 87: (b_, 34.99, -87.0), 88: (a, 35.46, -88.0), 93: (c, 40.9, -93.0), 95: (b_, 42.99, -95.0)}
    for b, ((size, n, h, sched, sizes, cap), t, f) in want.items():
        lk = p2wsh_tags.TagLock.level(b)
        got = (len(lk.script), round(math.log2(lk.owner_tries()), 2), round(math.log2(lk.forgery_bound()), 2))
        test(f'level {b}: {size:,} bytes, 201 operations, {n} commitments, {h} positions, schedule {sched} {sizes}, cap {cap}; '
             f'the signer 2^{t}, the bound 2^{f}', got == (size, t, f) and lk.ops() == 201
             and (lk.n, lk.h, lk.sched, lk.sizes, lk.cutoff) == (n, h, sched, sizes, cap) and lk.D == p2wsh_tags.LEVELS[b][0], f'{got}')
    lk = p2wsh_tags.TagLock.level(64)
    d = json.loads(json.dumps(p2wsh_tags.to_json(lk, 'regtest')))
    back = p2wsh_tags.from_json(d)
    test('a lock file that `p2wsh new` writes loads again as the lock with tags, with the same script',
         isinstance(back, p2wsh_tags.TagLock) and back.script == lk.script and back.cutoff == 1)
    try: p2wsh_tags.from_json(dict(d, script=d['script'][:-2] + '00')); wrong = False
    except ValueError: wrong = True
    test('a file of the lock with tags with another script is refused', wrong)
    print('SegWit PQSB: the earlier lock with pins, no longer made, still loaded and spent')
    nine, eight, five = (1985, 79, 9, 4), (2176, 88, 8, 6), (2402, 99, 8, 5)
    want = {64: (nine, 15.79, -64.09), 72: (nine, 23.79, -72.09), 77: (five, 28.11, -77.42), 79: (eight, 29.79, -79.0),
            80: (nine, 31.79, -80.09), 85: (five, 36.11, -85.42), 87: (eight, 37.79, -87.0), 88: (nine, 39.79, -88.09),
            93: (five, 44.11, -93.42), 95: (eight, 45.79, -95.0)}
    for b, ((size, n, h, k), t, f) in want.items():
        lk = p2wsh_pins.PinLock.level(b)
        got = (len(lk.script), round(math.log2(lk.owner_tries()), 2), round(math.log2(lk.forgery_bound()), 2))
        test(f'level {b}: {size:,} bytes, 201 operations, {n} commitments, {h} positions, {k} pins; the signer 2^{t}, the bound 2^{f}',
             got == (size, t, f) and lk.ops() == 201 and (lk.n, lk.h, lk.k) == (n, h, k) and lk.D == p2wsh_pins.LEVELS[b][0], f'{got}')
    lk = p2wsh_pins.PinLock.level(64)
    d = json.loads(json.dumps(p2wsh_pins.to_json(lk, 'regtest')))
    back = p2wsh_tags.from_json(d)                    # the loader `p2wsh spend` and the page use
    test('a lock file of the earlier lock loads again as the lock with pins, with the same script',
         type(back) is p2wsh_pins.PinLock and back.script == lk.script and back.k == 4 and p2wsh_pins.from_json(d).script == lk.script)
    try: p2wsh_pins.from_json(dict(d, script=d['script'][:-2] + '00')); wrong = False
    except ValueError: wrong = True
    try: p2wsh_pins.from_json(dict({k: x for k, x in d.items() if k != 'pins'}, clamp=True)); refused = False
    except ValueError: refused = True
    test('a file with another script, and a file of the first version (clamp: true), are refused', refused and wrong)




_F4 = {}


def _init_f4(state):
    _F4.update(state)


def _f4_run(args):
    """One modified witness of the four-component lock, run by the model (in a worker)."""
    lock, tx_parts, stack, label, value, opening = _F4['lock'], _F4['tx'], _F4['stack'], *args[:2], args[2] if len(args) > 2 else None
    st = list(stack)
    if label is not None: st[_F4['at'](label)] = encode_num(value) if isinstance(value, int) else value
    if opening is not None: st[_F4['at'](opening[0])] = opening[1]
    outpoint, seq, lt, outputs = tx_parts
    t2 = legacy.spend_tx(outpoint, seq, lt, outputs); t2.inputs[0].script_sig = b''.join(push(x) for x in st)
    good, why, _ = model.run(lock.script, st, t2, 0)
    return value, good, why


def legacy_four_spends():
    """The legacy lock with four components (qsb2/legacy_four.py): its size, its depth constants, a spend, and the
    witnesses an attacker could try: indices of the selectors without a clamp, openings moved between repetitions,
    scalars of another vector, the depth guard."""
    print('legacy, four components: the settings, the depths, a spend at D = 58, and what the script must refuse')
    import hashlib, multiprocessing
    want = {124: (9987, 199, 28.712), 132: (10000, 199, 35.152), 140: (9995, 198, 41.275)}
    for b, (size, ops, tries) in want.items():
        lk = legacy_four.Lock.level(b); fg = lk.figures()
        test(f'setting {b}: {size:,} bytes and {ops} operations, 2^{tries} signing trials, 2^{b}.00 forgery work',
             (len(lk.script), lk.ops()) == (size, ops) and near(fg['log2_tries'], tries) and near(fg['forgery'], b, 2),
             f"{len(lk.script):,} bytes, {lk.ops()} ops, 2^{fg['log2_tries']:.3f}, 2^{fg['forgery']:.2f}")
    lock = legacy_four.Lock.level(124, (58, 58, 58, 58))
    c, U = lock.consts, 2 * lock.K + sum(lock.Ns)
    good = True
    for i in (1, 2, 3):
        G = sum(lock.t[:i - 1]); H = U + 2 + 3 * (i - 1) - G; tt = lock.t[i - 1]
        good &= (c[('a', i)], c[('b', i)], c[('c', i)], c[('H', i)]) == (H + 3 * tt + 4, H + 3 * tt + 3,
                 2 * lock.K + sum(lock.Ns[1:i + 1]) - G - (i - 1), H)
        good &= [c[('idx', i, k)] for k in range(tt)] == [H + tt - j for j in range(tt)]
        good &= [c[('open', i, k)] for k in range(tt)] == [H + 2 * tt + 1 - 2 * j for j in range(tt)]
        good &= [c[('late', i, x)] for x in 'TASB'] == [U - 11, U - 11, U - 10, U - 10]
    test('every depth the model of the stack gives equals its closed form: a_i, b_i, c_i, H_i, the index and opening '
         'fetches, and C', good)
    # the sorted lookup against every scalar of a vector, for digests near a window and far from one
    a_, L_ = pr.bounds(58)
    keys, meta = lock.table(1)
    rnd = __import__('random').Random(5)
    bad = 0
    for i in range(3000):
        j = rnd.randrange(lock.Ns[1]); e = rnd.choice((1, -1))
        d = (-e * lock.s[1][j] + rnd.choice((1, -1)) * rnd.randrange(L_ + (1 << 230))) % pr.N if i % 3 else rnd.randrange(pr.N)
        brute = [(k, f) for k in range(lock.Ns[1]) for f in (1, -1)
                 if a_ <= min((d + f * lock.s[1][k]) % pr.N, pr.N - (d + f * lock.s[1][k]) % pr.N) <= L_]
        got = legacy._lookup(keys, meta, d, a_, L_)
        bad += (got is None) != (not brute) or (got is not None and got not in brute)
    test('the sorted lookup finds exactly the scalar a brute-force test finds, 3,000 digests', bad == 0, f'{bad} differ')
    # the Python search's first test, on a digest's first bytes: it must let through every digest that passes
    half, missed, passing, let = (pr.N + 1) // 2, 0, 0, 0
    for D in (55, 56, 57, 58, 59):
        a_, L_ = pr.bounds(D)
        z0 = rnd.randrange(1 << 256)
        nb, prefixes = pr.near_keys(keys, L_, z0)
        nb0, prefixes0 = pr.near_keys(keys, L_)
        for i in range(4000):
            k = rnd.choice(keys)
            u = rnd.choice((a_, L_, L_ + 1, a_ - 1, rnd.randrange(a_, L_ + 1), rnd.randrange(a_, L_ + 1), rnd.randrange(pr.N)))
            x = (k - rnd.choice((1, -1)) * u) % pr.N                     # 2 (z1 - z0) = x: at a distance u from k
            z1 = (z0 + x * half) % pr.N
            if i % 50 == 0 and z1 < (1 << 256) - pr.N: z1 += pr.N        # a digest of q or more
            hit = legacy._lookup(keys, meta, 2 * (z0 - z1) % pr.N, a_, L_)
            through = z1 >> (256 - 8 * nb) in prefixes
            through0 = (z1 - z0) % pr.N >> (256 - 8 * nb0) in prefixes0  # the nonce search tests z1 - z0
            passing += hit is not None; let += through
            missed += hit is not None and not (through and through0)
        if D == 56: share = len(prefixes) / 256 ** nb
    test(f'the first test on a digest\'s first bytes lets through every passing digest: {passing:,} passing of 20,000 near '
         'the windows, T of 55 to 59 bytes', missed == 0 and passing > 5000 and nb0 == nb == 1 and share < 1e-6,
         f'{missed} missed; {let:,} let through; at 56 bytes the prefixes are {share:.1e} of all')
    fund = Tx(2, 0); fund.inputs.append(Input('cf' * 32, 0)); fund.outputs = [(50_000, lock.script)]
    outputs = [(45_000, b'\x00\x14' + bytes(20))]
    seq, lt, sol, fig = legacy_four.search(lock, (fund.txid(), 0), outputs, log=None)
    tx = legacy.spend_tx((fund.txid(), 0), seq, lt, outputs)
    tx.inputs[0].script_sig = lock.script_sig(tx, sol)
    stack = [push_value(o, it) for o, it in parse(tx.inputs[0].script_sig)]
    fh = fund.serialize().hex()
    ok, why, peak = model.run(lock.script, stack, tx, 0)
    test('found, accepted by the model: 57 items, a peak stack of 617', ok and len(stack) == 57 and peak == 617,
         f'{why}, {len(stack)} items, peak {peak}')
    cc = check.consensus(tx.serialize().hex(), fh, 0)
    (skip if cc is None else test)("accepted by Bitcoin Core's consensus library", *(('verifier/ not built',) if cc is None else (cc,)))
    from qsb2.script import strip_separators
    digests = [tx.legacy_digest(0, strip_separators(lock.script)), tx.legacy_digest(0, strip_separators(lock.script[lock.seps[0][1]:]))]
    for i in (1, 2, 3):
        a_, b_ = lock.seps[i]
        digests += [tx.legacy_digest(0, strip_separators(legacy._delete(lock.script[a_:], [lock.J[e - 1] for e in sol['subs'][i - 1]]))),
                    tx.legacy_digest(0, strip_separators(lock.script[b_:]))]
    test('the eight digests are distinct', len(set(digests)) == 8)
    at = lock.witness_labels().index
    _F4.update(lock=lock, tx=((fund.txid(), 0), seq, lt, outputs), stack=stack, at=at)
    pool = multiprocessing.Pool(os.cpu_count() or 1, initializer=_init_f4, initargs=(_F4,))

    def accepted(label, values, opening=None):
        return [v for v, g, _ in pool.map(_f4_run, [(label, v, opening) for v in values]) if g]

    try:
        maxd = len(stack) + U + 40
        for i in (1, 2, 3):
            H, tt = c[('H', i)], lock.t[i - 1]
            for k in (0, tt - 1):
                honest = decode_num(stack[at(('idx', i, k))])
                vals = sorted(set(range(H - 6, H + 2 * tt + 14)) | set(range(0, maxd, 5)) | set(range(honest - 3, honest + 4))
                              | {maxd, 1000, 70000, 2 ** 31 - 1})
                got = accepted(('idx', i, k), vals)
                test(f'repetition {i}, selector {k + 1} of {tt}, no clamp: of {len(vals)} indices, the retained signatures and the '
                     f'scriptSig items included, only the honest one is accepted', got == [honest], f'accepted {got}')
            honest = decode_num(stack[at(('mi', i))])
            vals = sorted(set(range(0, 12)) | set(range(honest - 3, honest + 4)) | set(range(c[('c', i)] - 3, c[('c', i)] + 12)) | {1000})
            got = accepted(('mi', i), vals)
            # the clamp turns every index past it into the deepest commitment: when that is the honest scalar's, those
            # indices name the honest scalar too
            want = [v for v in vals if v == honest or (honest == c[('c', i)] and v > honest)]
            test(f'repetition {i}: of {len(vals)} scalar indices, past the clamp included, only those that name the honest '
                 f'scalar are accepted', got == want, f'accepted {got}')
        # openings moved between repetitions, at the index of the entry they open
        moves = []
        x = lambda e: lock.x[e - 1]
        sha = lambda b: hashlib.sha256(b).digest()
        e1, e2, e3 = sol['subs'][0][0], sol['subs'][1][0], sol['subs'][2][0]
        moves.append(('repetition 2 with an entry of repetition 1, opened by SHA256(x)', 2, e1, sha(x(e1))))
        moves.append(('repetition 3 with an entry of repetition 1, opened by SHA256(SHA256(x))', 3, e1, sha(sha(x(e1)))))
        moves.append(('repetition 3 with an entry of repetition 2, opened by SHA256(SHA256(x))', 3, e2, sha(sha(x(e2)))))
        moves.append(('repetition 1 with an entry of repetition 2, opened by what the spend showed, SHA256(x)', 1, e2, lock.opens[2][e2 - 1]))
        moves.append(('repetition 2 with an entry of repetition 3, opened by what the spend showed', 2, e3, lock.opens[3][e3 - 1]))
        for name, i, e, opening in moves:
            d = lock.entry_depth(sol, i, e)
            vals = sorted(set(range(max(0, d - 3), d + 4)) | {0, 1, 2})
            got = accepted(('idx', i, 0), vals, (('open', i, 0), opening))
            test(f'{name}: refused at that entry\'s index and around it', got == [], f'accepted {got}')
        # a scalar of another repetition: repetition 2 shown the scalar that repetition 1 opened
        got = accepted(('mi', 2), list(range(0, c[('c', 2)] + 12)), (('S', 2), stack[at(('S', 1))]))
        test("repetition 2 given repetition 1's scalar: no scalar index is accepted", got == [], f'accepted {got}')
        # the depth guard
        _, g1, w1 = _f4_run((None, None))
        _F4['stack'] = [b'\x01'] + stack; _, g2, w2 = _f4_run((None, None))
        _F4['stack'] = stack[1:]; _, g3, w3 = _f4_run((None, None))
        _F4['stack'] = stack
        test('the depth guard: the honest scriptSig is accepted, one item more or fewer refused', g1 and not g2 and not g3, (w2, w3))
        # the co-signature
        st2 = list(stack); st2[at(('cosig',))] = ecc.der(*ecc.sign(lock.key ^ 1, 12345))
        _F4['stack'] = st2; _, g4, w4 = _f4_run((None, None)); _F4['stack'] = stack
        test('a wrong co-signature: refused', not g4, w4)
    finally:
        pool.terminate()
    t2 = legacy.spend_tx((fund.txid(), 0), seq, lt, [(44_999, outputs[0][1])]); t2.inputs[0].script_sig = tx.inputs[0].script_sig
    test('refused: one satoshi less paid', not model.run(lock.script, stack, t2, 0)[0] and check.consensus(t2.serialize().hex(), fh, 0) is not True)

def legacy_mainnet():
    """Legacy PQSB's spend on mainnet (docs/legacy.md, "On mainnet"), checked from its two transactions alone."""
    print('Legacy PQSB on mainnet, from mainnet/legacy-124-1-funding.hex and mainnet/legacy-124-1-spend.hex')
    d = os.path.join(ROOT, 'mainnet')
    fh = open(os.path.join(d, 'legacy-124-1-funding.hex')).read().strip()
    sh = open(os.path.join(d, 'legacy-124-1-spend.hex')).read().strip()
    fund, tx = parse_tx(bytes.fromhex(fh)), parse_tx(bytes.fromhex(sh))
    inp = tx.inputs[0]; amount, script = fund.outputs[inp.vout]
    test('the spend names the funding output, a bare script', inp.txid == fund.txid(), f'{amount:,} sats')
    shape = lambda sc: [(o, it if len(it) < 20 else len(it)) for o, it in parse(sc)]
    want = legacy_four.Lock.level(124)
    test('the script is level 124\'s: a fresh lock of that level gives the same opcodes, numbers and push lengths',
         shape(script) == shape(want.script) and count_ops(script) == 199, f'{len(script):,} bytes, {count_ops(script)} operations')
    stack = [push_value(o, it) for o, it in parse(inp.script_sig)]
    good, why, _ = model.run(script, stack, tx, 0)
    test('the model accepts', good, why)
    c = check.consensus(sh, fh, inp.vout)
    (skip if c is None else test)('Bitcoin Core\'s consensus library accepts', *(('verifier/ not built',) if c is None else (c,)))
    t2 = legacy.spend_tx((fund.txid(), inp.vout), inp.sequence, tx.locktime, [(tx.outputs[0][0] - 1, tx.outputs[0][1])])
    t2.inputs[0].script_sig = inp.script_sig
    test('refused with one satoshi less paid', not model.run(script, stack, t2, 0)[0]
         and check.consensus(t2.serialize().hex(), fh, inp.vout) is not True)



def regtest():
    print('regtest')
    for args in (['p2wsh', 'demo'], ['p2wsh', 'demo', '--python', '--level', '88'],
                 ['p2wsh', 'demo', '--level', '64', '--real'], ['p2wsh', 'demo', '--level', '87'], ['p2wsh', 'demo', '--level', '77'],
                 ['p2wsh', 'demo', '--pins'], ['p2wsh', 'demo', '--pins', '--python', '--level', '87'],     # the earlier lock, still spent
                 ['p2wsh', 'demo', '--pins', '--level', '64', '--real'],
                 ['legacy', 'demo', '--level', '124', '--D', '58'], ['legacy', 'demo', '--python', '--level', '124', '--D', '58'],
                 ['legacy', 'demo', '--level', '116', '--D', '57', '57', '57', '57'],):
        if args[:2] == ['p2wsh', 'demo'] and '--python' not in args and not solver.default_solver():
            skip('p2wsh demo with the solver', 'solver/ not built'); continue
        p = subprocess.run([sys.executable, '-m', 'qsb2'] + args, cwd=ROOT, capture_output=True, text=True)
        out = p.stdout
        good = p.returncode == 0 and 'REFUSED' in out and 'mined' in out and 'model: accepted' in out and 'True' in out
        if args[0] == 'p2wsh': good = good and 'relay rules: accepted' in out.replace('mempool under default relay rules: accepted', 'relay rules: accepted')
        test(' '.join(args), good, (p.stderr.strip().splitlines() or [''])[-1] if p.returncode else '')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--regtest', action='store_true'); a = ap.parse_args()
    basics(); curve(); figures(); mainnet(); p2wsh_spends(); p2wsh_solver_hits(); legacy_fundtx_key(); legacy_four_solver_hits(); legacy_default_solver(); segwit_default_solver(); legacy_four_solver_spend(); p2wsh_levels(); legacy_four_spends(); legacy_mainnet()
    if a.regtest: regtest()
    print(f'\n{len(failed)} failed, {len(skipped)} skipped')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
