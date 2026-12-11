# The nonces of a legacy spend from a kernel in the signer's process

> Historical experiment at `94d0bfe` and its ancestors. The retained-state APIs and `--kernels` option described here
> are not part of `legacy-optimized`. See the [current implementation guide](../README.md#legacy-optimized-branch).

`qsb2/legacy_nonce.py` and `solver/nonce_kernel.cpp`, with `--kernels` on `legacy spend` and `legacy demo`. The nonces
of component 0 come from a kernel that Python calls in its own process; the subsets still come from the solver. The
spend is the one `legacy_four_solver.search` finds: `tests/legacy_nonce.py` compares the two on fixed locks
(`tests/legacy_search.py`), checks the kernel against Python try by try, and has the spends accepted by the model and,
where `verifier/` is built, by the consensus library. Figures marked [measured] were measured; those marked
[estimate] were worked out.

## What the kernel does differently from mode 7

* **Four tries side by side on the SHA-256 instructions of 64-bit ARM** (`solver/sha256_lanes.h`): one hash is a chain
  of steps that wait for each other, and a core has room for four such chains.
* **The rounds in front of the sequence number once.** In the block that holds the sequence number, the rounds over
  the words before it are the same for every try: 8 and 12 of 64 rounds at level 124, for the two digests.
* **The leading 64 bits first.** The leading 64 bits of 2 (z1 - z0) mod n are 2 (t1 - t0) + c modulo 2^64 with c from
  -4 to 2, where t1 and t0 are the leading 64 bits of the two digests (tested in `tests/legacy_nonce.py`). A table of
  the 16-bit prefixes near a scalar drops nearly every try before any 256-bit arithmetic.
* **One nonce at a time.** The kernel reports the passing sequence numbers of a range in order, and the search asks
  for more only when a nonce ran out of subsets; the solver's search finds a batch of nonces a run.

Without the instructions the kernel is plain C++, one hash at a time, which was not measured against the solver's
wide code on x86-64 and should be slower [estimate]: `--kernels` is for 64-bit ARM until the kernels have lanes for
x86-64.

## Rates [measured]

Nonce tries a second on every core, the solver's CPU build (`search_armsha_cpu`) and the kernel run in turn, 2^28
tries a run. Measured before this code was moved here, on the same sources, in the repository it was developed in
(github.com/syncyberg/PQSB, branches `speedup-legacy` and `ag/aliyun-legacy-three-points`).

| machine | level | solver | kernel | kernel / solver |
|---|---|---|---|---|
| Apple M4 Pro, a macOS VM, medians of 8 | 124 | 73.9 M | 99.1 M | 1.34 |
| | 132 | 88.2 M | 115.5 M | 1.31 |
| | 140 | 79.8 M | 111.3 M | 1.39 |
| Arm Neoverse N2, 16 cores at 3.0 GHz, Linux, medians of 5 | 124 | 51.6 M | 135.5 M | 2.63 |
| | 132 | 58.4 M | 147.0 M | 2.52 |
| | 140 | 59.6 M | 148.4 M | 2.49 |

The VM's speed moved by a sixth from one minute to the next, and the solver's rate read from 58 M to 92 M over a
day: only rates taken in turn compare.

## Whole searches [measured]

Level 132, where nearly all of a search is the nonce: two spends on the Apple VM, the solver's search and the search
with both kernels on the same nonces: 107.3 s and 282.8 s against 77.6 s and 201.1 s, 1.38 and 1.41 times as fast.

At level 124 the nonce is a tenth to a third of the solver's search, so this kernel alone gains little there: eight
spends on the Apple VM after the move here, each searched both ways in turn, took 136.6 s by the solver and 128.7 s
with the kernel's nonces, 1.06 times as fast. (Measured with `tests/legacy_bench.py`, where both kernels are.)

## Not measured

* No x86-64 machine, and no 64-bit ARM machine without the SHA-256 instructions.
* No whole search at level 140 (hours on a CPU). [estimate: about 1.4 times as fast as the solver's, from the rates]
