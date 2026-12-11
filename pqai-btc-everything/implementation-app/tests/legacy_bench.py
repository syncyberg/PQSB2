#!/usr/bin/env python3
"""Compare complete optimized and reference CPU signatures on independent public fixtures.

Run after solver/build.sh --cpu-only and building verifier/:
  python3 tests/legacy_bench.py --spends 6 --output /tmp/legacy-bench.json
Use --solver to pin a reference build; QSB_VERIFIER may name a verifier built elsewhere.
Every measurement runs in a fresh process. Timing includes native setup, search,
resource release, scriptSig construction and serialization, and excludes fixture
construction, interpreter startup and independent validation. Never fund these fixtures.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import legacy_fixtures as fixtures
from qsb2 import check, kernels, legacy, legacy_four, legacy_four_solver, legacy_optimized, model
from qsb2.script import parse, push_value


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def measure(arm, seed, level, solver):
    check.require_verifier()
    lock = fixtures.level_lock(seed, level)
    outpoint, _ = fixtures.spend_of(lock, seed + 100000)
    outputs = [(40000 + seed % 4000, b'\x00\x14' + hashlib.sha256(str(seed).encode()).digest()[:20])]
    identity = dict(script=lock.script.hex(), outpoint=outpoint,
                    outputs=[(value, script.hex()) for value, script in outputs],
                    D=lock.D, t=lock.t, K=lock.K, Ns=lock.Ns)
    search = legacy_optimized.search if arm == 'optimized' else legacy_four_solver.search
    started = time.perf_counter()
    sequence, locktime, solution, figures = search(lock, outpoint, outputs, solver, log=None)
    tx = legacy.spend_tx(outpoint, sequence, locktime, outputs)
    tx.inputs[0].script_sig = lock.script_sig(tx, solution)
    raw = tx.serialize()
    elapsed = time.perf_counter() - started
    scale = 1 if sys.platform == 'darwin' else 1024
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale
    stack = [push_value(op, item) for op, item in parse(tx.inputs[0].script_sig)]
    changed = legacy.spend_tx(outpoint, sequence, locktime, [(outputs[0][0] - 1, outputs[0][1])])
    changed.inputs[0].script_sig = tx.inputs[0].script_sig
    fund = fixtures.funding_of(lock, seed + 100000).serialize().hex()
    if not model.run(lock.script, stack, tx, 0)[0] or model.run(lock.script, stack, changed, 0)[0]:
        raise RuntimeError('script model validation failed')
    if check.consensus(raw.hex(), fund, 0) is not True or check.consensus(changed.serialize().hex(), fund, 0) is not False:
        raise RuntimeError('consensus validation failed')
    return dict(arm=arm, seed=seed, level=level, input_sha256=digest(identity),
                seconds=elapsed, tx_sha256=hashlib.sha256(raw).hexdigest(),
                process_peak_rss_bytes=rss, child_peak_rss_bytes=child_rss,
                core_accepted=True, mutation_rejected=True, figures=figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--level', type=int, choices=sorted(legacy_four.LEVELS), default=124)
    parser.add_argument('--spends', type=int, default=6)
    parser.add_argument('--seed', type=int, default=2026121100)
    parser.add_argument('--solver', default=fixtures.cpu_solver())
    parser.add_argument('--output', type=Path)
    parser.add_argument('--worker', choices=('solver', 'optimized'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.solver: parser.error('build a reference CPU solver or provide --solver')
    if args.spends < 1: parser.error('--spends must be positive')
    if args.worker:
        print(json.dumps(measure(args.worker, args.seed, args.level, args.solver)))
        return
    if args.output and args.output.exists(): parser.error('the output already exists')
    check.require_verifier()
    files = [Path(args.solver), Path(kernels.path('nonce_kernel')), Path(kernels.path('fused_kernel'))]
    record = dict(level=args.level, seed=args.seed, requested_spends=args.spends, status='running',
                  machine=platform.platform(), python=sys.version,
                  cores=os.cpu_count(), started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                  binaries={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}, rows=[])
    for i in range(args.spends):
        pair = {}
        for arm in (('solver', 'optimized') if i % 2 == 0 else ('optimized', 'solver')):
            command = [sys.executable, str(Path(__file__).resolve()), '--worker', arm, '--seed', str(args.seed + i),
                       '--level', str(args.level), '--solver', args.solver]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            pair[arm] = json.loads(result.stdout)
        if any(pair['solver'][key] != pair['optimized'][key] for key in ('input_sha256', 'tx_sha256')):
            raise RuntimeError(f'seed {args.seed + i}: implementations disagree')
        record['rows'].append(pair)
        print(f"seed {args.seed + i}: reference {pair['solver']['seconds']:.3f}s, optimized {pair['optimized']['seconds']:.3f}s", flush=True)
        if args.output:
            # The exclusive first write prevents overwriting a previous report.
            with args.output.open('x' if i == 0 else 'w') as stream:
                json.dump(record, stream, indent=2)
                stream.write('\n')
    totals = {arm: sum(pair[arm]['seconds'] for pair in record['rows']) for arm in ('solver', 'optimized')}
    record.update(status='complete', speedup=totals['solver'] / totals['optimized'])
    if args.output:
        with args.output.open('w') as stream:
            json.dump(record, stream, indent=2)
            stream.write('\n')
    print(f"complete-signing speedup: {record['speedup']:.3f}x over {args.spends} paired fixtures")


if __name__ == '__main__':
    main()
