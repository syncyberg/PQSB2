#!/usr/bin/env python3
"""Times of the legacy search by the solver and by the kernels, on the same spends in turn:
python3 tests/legacy_bench.py [--level 124] [--spends 6] [--rounds 5] [--output FILE]. Needs solver/build.sh.

Whole searches, each spend by every arm, the arms in another order at each spend; every arm has to return what the
solver's search returns, or the run stops:

  solver                  legacy_four_solver.search on the CPU build
  nonce kernel            the kernel's nonces, the solver's subsets (legacy_nonce.search)
  fused subsets           the solver's nonces, the fused kernel's subsets (legacy_fused.search, nonce_solver)
  kernels                 both kernels (legacy_fused.search)
  kernels, prepared       both kernels, on hash states computed before the spend; the preparation is timed apart

And the nonce search alone, 2^28 tries by the solver and by the kernel in turn, `--rounds` times: tries a second,
the median, the least and the most. A machine's speed moves from one minute to the next, on a shared one by a sixth
or more: a time compares only with the time beside it in the same run.

--output writes the record as JSON; an existing file is not written over.
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import legacy_fixtures as fixtures  # noqa: E402
from qsb2 import legacy, legacy_four_solver as on_solver, legacy_fused, legacy_nonce  # noqa: E402

ARMS = ('solver', 'nonce kernel', 'fused subsets', 'kernels', 'kernels, prepared')


def searches(lock, outpoint, outputs, solver):
    """{arm: (result, seconds, more)} for one spend, the arms from `first` on in turn."""
    def prepared():
        start = time.perf_counter()
        subsets = legacy_fused.prepare(lock, outpoint)
        ready = time.perf_counter() - start
        try:
            return legacy_fused.search(lock, outpoint, outputs, solver, log=None, subsets=subsets), ready
        finally:
            subsets.close()
    return {'solver': lambda: (on_solver.search(lock, outpoint, outputs, solver, log=None), 0.0),
            'nonce kernel': lambda: (legacy_nonce.search(lock, outpoint, outputs, solver, log=None), 0.0),
            'fused subsets': lambda: (legacy_fused.search(lock, outpoint, outputs, solver, log=None, nonce_solver=solver), 0.0),
            'kernels': lambda: (legacy_fused.search(lock, outpoint, outputs, solver, log=None), 0.0),
            'kernels, prepared': prepared}


def whole(level, spends, solver):
    lock = fixtures.level_lock(level, level)
    rows = []
    for k in range(spends):
        outpoint, outputs = fixtures.spend_of(lock, 100 + k)
        run, row, results = searches(lock, outpoint, outputs, solver), {}, {}
        for arm in ARMS[k % len(ARMS):] + ARMS[:k % len(ARMS)]:
            start = time.perf_counter()
            found, apart = run[arm]()
            seconds = time.perf_counter() - start - apart
            results[arm] = fixtures.result(found)
            row[arm] = dict(seconds=seconds, nonces=found[3]['nonces'], nonce_tries=found[3]['nonce_tries'])
            if apart: row[arm]['prepare_seconds'] = apart
        if any(r != results['solver'] for r in results.values()): raise SystemExit(f'spend {k}: an arm found another result')
        rows.append(row)
        print(f'spend {k}: ' + ', '.join(f'{arm} {row[arm]["seconds"]:.1f} s' for arm in ARMS), flush=True)
    return rows


def nonce_rates(level, rounds, solver, tries=1 << 28):
    lock = fixtures.level_lock(level, level)
    pre = legacy._Pre(*fixtures.spend_of(lock, 1))
    kernel = legacy_nonce.at_locktime(lock, pre, 500_000_000)
    rates = {'solver': [], 'kernel': []}
    try:
        for _ in range(rounds):
            done, seconds = on_solver.run_nonce(lock, pre, 500_000_000, 0, legacy.SEQ_END, solver, 1 << 30, ['--limit', tries])[1]
            rates['solver'].append(done / seconds)
            start = time.perf_counter()
            kernel.scan(0, tries)
            rates['kernel'].append(tries / (time.perf_counter() - start))
    finally:
        kernel.close()
    return {name: dict(median=statistics.median(runs), least=min(runs), most=max(runs)) for name, runs in rates.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--level', type=int, default=124)
    parser.add_argument('--spends', type=int, default=6, help='whole searches by each arm; 0 for the nonce rates alone')
    parser.add_argument('--rounds', type=int, default=5, help='rounds of the nonce rates; 0 for the searches alone')
    parser.add_argument('--output')
    args = parser.parse_args()
    if args.output and os.path.exists(args.output): parser.error('the record exists: it is not written over')
    solver = fixtures.cpu_solver()
    if not solver: raise SystemExit('no CPU build of the solver: run solver/build.sh')
    record = dict(level=args.level, machine=platform.machine(), processor=platform.processor(), system=platform.platform(),
                  cores=os.cpu_count(), started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), solver=os.path.basename(solver))
    if args.rounds:
        record['nonce tries a second'] = rates = nonce_rates(args.level, args.rounds, solver)
        for name, r in rates.items():
            print(f'nonce, {name}: {r["median"] / 1e6:.1f} M tries a second ({r["least"] / 1e6:.1f} to {r["most"] / 1e6:.1f})')
        print(f'  the kernel is {rates["kernel"]["median"] / rates["solver"]["median"]:.2f} times the solver, by the medians')
    if args.spends:
        record['spends'] = rows = whole(args.level, args.spends, solver)
        totals = {arm: sum(row[arm]['seconds'] for row in rows) for arm in ARMS}
        record['total seconds'] = totals
        for arm in ARMS:
            print(f'{arm}: {totals[arm]:.1f} s, {totals["solver"] / totals[arm]:.2f} times as fast as the solver')
        print(f'preparation: {statistics.mean(row["kernels, prepared"]["prepare_seconds"] for row in rows):.1f} s an outpoint')
    if args.output:
        with open(args.output, 'w') as f: f.write(json.dumps(record, indent=1) + '\n')
