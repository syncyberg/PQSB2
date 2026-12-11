# The legacy search on kernels in the signer's process

> Historical experiment at `94d0bfe` and its ancestors. The retained-state APIs and `--kernels` option described here
> are not part of `legacy-optimized`. See the [current implementation guide](../README.md#legacy-optimized-branch).

`--kernels` on `legacy spend` and `legacy demo`: the nonces from `solver/nonce_kernel.cpp`
(`docs/opt-legacy-nonce-kernel.md`), the subsets from `solver/fused_kernel.cpp` (`docs/opt-legacy-fused.md`), both
called by Python in its own process (`qsb2/kernels.py`). The spend is the one `legacy_four_solver.search` finds, at
every level; the solver is used only for the subsets of a lock the subset kernel cannot take. Figures marked
[measured] were measured; those marked [estimate] were worked out.

The kernels hash on the SHA-256 instructions of 64-bit ARM. Elsewhere they are plain C++, one hash at a time, which
was not measured against the solver's wide code on x86-64 and should be slower [estimate]: `--kernels` is for 64-bit
ARM.

## Level 140: a kernel for each component

Level 140 opens 3, 4 and 5 entries in its three components, so no hash is shared between them. Each component has a
kernel of its own with its own kept hash states (`legacy_fused.Parts`), the memory going to them in turn: all of
components 1 and 2 (64 MB and 3.6 GB) and the first ranks of component 3, which has 5.1 x 10^9 subsets.

## Whole searches at level 124, after the move here [measured]

`python3 tests/legacy_bench.py --level 124 --spends 8`, on an Apple M4 Pro, a macOS VM, every core: eight spends, each
searched by every arm in turn, every arm returning the same nonce, scalars and subsets. The record is
`docs/legacy-records/kernels-level124-apple-m4-pro-vm.json`.

| arm | eight spends | against the solver |
|---|---|---|
| the solver (`search_armsha_cpu`) | 136.6 s | 1.00 |
| the nonce kernel, the solver's subsets | 128.7 s | 1.06 |
| the solver's nonces, the fused subsets | 59.1 s | 2.31 |
| both kernels | 45.2 s | 3.02 |
| both kernels on prepared hash states | 24.4 s | 5.59 |

The preparation took 3.1 s an outpoint, and is not in the last row: it is done before the outputs are known. The
nonce search alone, in the same run, five rounds in turn: 81.8 M tries a second for the solver (72.9 to 87.2) and
106.9 M for the kernel (102.2 to 108.1), 1.31 times.

## Before the move [measured]

In the repository this was developed in (github.com/syncyberg/PQSB, branches `speedup-legacy`,
`speedup-legacy-unequal-components` and `ag/aliyun-legacy-three-points`), on the same sources.

Level 124, 24 spends, both kernels against the solver:

| machine | from nothing | on prepared states | preparation |
|---|---|---|---|
| Apple M4 Pro VM, ratios of totals, two runs | 2.63 and 2.94 | 5.34 and 6.61 | 3.4 s an outpoint |
| Arm Neoverse N2, 16 cores, Linux | at least 3.27 | 7.4 by the medians | 1.7 s an outpoint |

On the N2 each search was stopped after 90 s of its whole process: 22 of the solver's 24 finished, with a median of
10.8 s, and all of the kernels', with a median of 3.25 s from nothing and 1.43 s on prepared states. With two of the
solver's searches cut off, 3.27 is a lower bound.

Level 132, two spends on the Apple VM: 107.3 s and 282.8 s for the solver, 77.6 s and 201.1 s for the kernels, 1.38
and 1.41 times as fast.

Level 140, subsets a second on every core of the Apple VM, a component at a time:

| component | solver | its kernel, on kept states |
|---|---|---|
| 1 | 13.9 M | 187.2 M |
| 2 | 14.2 M | 187.9 M |
| 3 (too many subsets to keep) | 13.5 M | 16.6 M |

## Not measured

* No whole search at level 140. From the expected tries and the rates above, about 12 h for the solver and 6.8 h for
  the kernels on the Apple VM [estimate].
* No x86-64 machine.
* With less memory than a level's states need, the first ranks are kept and the rest hashed again at every nonce:
  tested for its result, not timed.
