"""Fixed legacy locks and transactions for the tests of the search kernels (tests/legacy_*.py).

The secrets come from a seeded generator, so they are public: these locks must never be funded. The construction is
that of Lock.generate, with the seed in place of the operating system's randomness.
"""
import hashlib
import os
import platform
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from qsb2 import check, ecc, legacy, legacy_four, model, predicate  # noqa: E402
from qsb2.script import hash160, is_strict_der, parse, push_value  # noqa: E402
from qsb2.solver import SOLVER_DIR  # noqa: E402
from qsb2.tx import Input, Tx  # noqa: E402

if os.environ.get('QSB_VERIFIER'):          # a verifier built elsewhere than in verifier/target
    check.VERIFIER = os.environ['QSB_VERIFIER']
N = ecc.N
PAY_TO = b'\x00\x14' + bytes(20)


def cpu_solver():
    """The CPU build of the solver that solver/build.sh makes here for the legacy search: with the SHA-256
    instructions on 64-bit ARM, search_cpu elsewhere. None when it is not built."""
    name = 'search_armsha_cpu' if platform.machine() in ('arm64', 'aarch64') else 'search_cpu'
    path = os.path.join(SOLVER_DIR, name)
    return path if os.path.exists(path) else None


def make_lock(seed, D, t, K, Ns):
    """A lock with lengths D, subset sizes t, K list entries and Ns scalars a vector, from `seed`."""
    rnd = random.Random(f'legacy-lock:{seed}')
    L = predicate.bounds(max(D))[1]
    lo, hi = L + 1, (N - 1) // 2 - L
    seen, vectors = set(), []
    for n in Ns:
        width = (hi - lo + 1) // n
        cells = list(range(n))
        rnd.shuffle(cells)
        vector = []
        for cell in cells:
            while True:
                s = lo + cell * width + rnd.randrange(width - 2 * L - 1)
                h = hashlib.sha1(ecc.der(predicate.r, s)).digest()
                if not is_strict_der(h) and h not in seen: break
            seen.add(h)
            vector.append(s)
        vectors.append(vector)
    secrets = []
    while len(secrets) < K:
        x = rnd.randbytes(32)
        c = hash160(hashlib.sha256(x).digest())
        if not is_strict_der(c) and c not in seen:
            secrets.append(x)
            seen.add(c)
    return legacy_four.Lock(D, t, vectors, secrets, 1 + rnd.randrange(N - 1))


def level_lock(seed, bits):
    """A lock with the sizes of one of the levels."""
    D, t, K, Ns = legacy_four.LEVELS[bits]
    return make_lock(seed, D, t, K, Ns)


def funding_of(lock, seed):
    """A transaction that funds the lock, different for each `seed`."""
    fund = Tx(2, 0)
    fund.inputs.append(Input(hashlib.sha256(f'legacy-funding:{seed}'.encode()).hexdigest(), 0))
    fund.outputs = [(50_000, lock.script)]
    return fund


def spend_of(lock, seed):
    """(outpoint, outputs) of a spend of the lock funded by funding_of(lock, seed)."""
    return (funding_of(lock, seed).txid(), 0), [(45_000, PAY_TO)]


# name: (lock seed, D, t, K, Ns, spend seeds). Small pools with loose lengths, so a search takes a moment:
# `restarts` runs out of subsets at most nonces, `plenty` almost never does, `mixed` has unequal lengths, `unequal`
# opens another number of entries in each component, as level 140 does.
SMALL = {
    'restarts': (1, (58, 58, 58, 58), (4, 4, 4), 20, (6, 6, 6, 6), (1, 2, 3)),
    'plenty': (2, (58, 58, 58, 58), (4, 4, 4), 40, (6, 6, 6, 6), (1, 2, 3)),
    'mixed': (3, (58, 59, 58, 59), (4, 4, 4), 24, (5, 7, 6, 8), (1, 2, 3)),
    'threes': (4, (58, 58, 58, 58), (3, 3, 3), 26, (6, 6, 6, 6), (1, 2)),
    'unequal': (5, (58, 58, 58, 58), (3, 4, 5), 22, (6, 6, 6, 6), (1, 2)),
}


def small_cases():
    """[(name, lock, outpoint, outputs)] over SMALL."""
    cases = []
    for name, (seed, D, t, K, Ns, spends) in SMALL.items():
        lock = make_lock(seed, D, t, K, Ns)
        cases += [(f'{name}-{s}', lock, *spend_of(lock, s)) for s in spends]
    return cases


def cases():
    """[(name, lock, outpoint, outputs)]: the small locks, and two spends of a lock with level 92's sizes."""
    lock = level_lock(92, 92)
    return small_cases() + [(f'level92-{s}', lock, *spend_of(lock, s)) for s in (1, 2)]


def result(found):
    """What a search found, without its figures."""
    sequence, locktime, sol, _ = found
    return {'sequence': sequence, 'locktime': locktime, 'pick': sol['pick'], 'subs': sol['subs']}


def check_spend(case, lock, seed, found):
    """For a unittest case: the spend of funding_of(lock, seed) that a search found is accepted by the model of the
    script interpreter, and refused when it pays one satoshi less; the same by the consensus library where verifier/
    is built. Returns whether the library was asked."""
    fund = funding_of(lock, seed)
    outpoint, outputs = spend_of(lock, seed)
    sequence, locktime, sol, _ = found
    tx = legacy.spend_tx(outpoint, sequence, locktime, outputs)
    tx.inputs[0].script_sig = lock.script_sig(tx, sol)
    stack = [push_value(op, item) for op, item in parse(tx.inputs[0].script_sig)]
    less = legacy.spend_tx(outpoint, sequence, locktime, [(outputs[0][0] - 1, outputs[0][1])])
    less.inputs[0].script_sig = tx.inputs[0].script_sig
    case.assertLess(sequence, legacy.SEQ_END)
    ok, why, _ = model.run(lock.script, stack, tx, 0)
    case.assertTrue(ok, why)
    case.assertFalse(model.run(lock.script, stack, less, 0)[0])
    core = check.consensus(tx.serialize().hex(), fund.serialize().hex(), 0)
    if core is not None:
        case.assertTrue(core, 'refused by the consensus library')
        case.assertFalse(check.consensus(less.serialize().hex(), fund.serialize().hex(), 0))
    return core is not None


def spend_cases():
    """[(name, lock, funding seed)] for check_spend: three small locks, and a lock with level 92's sizes."""
    small = [(name, make_lock(seed, D, t, K, Ns), spends[0])
             for name, (seed, D, t, K, Ns, spends) in SMALL.items() if name in ('restarts', 'mixed', 'threes')]
    return small + [('level92', level_lock(92, 92), 1)]
