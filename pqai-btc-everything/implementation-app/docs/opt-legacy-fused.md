# The three subset components of a legacy spend in one shared pass

> Historical experiment at `94d0bfe` and its ancestors. The retained-state APIs and `--kernels` option described here
> are not part of `legacy-optimized`. See the [current implementation guide](../README.md#legacy-optimized-branch).

`qsb2/legacy_fused.py` and `solver/fused_kernel.cpp`, with `--kernels` on `legacy spend` and `legacy demo`. The subsets
of components 1, 2 and 3 are searched by a kernel that Python calls in its own process; the nonces still come from
the solver. The spend is the one `legacy_four_solver.search` finds: `tests/legacy_fused.py` compares the two on fixed
locks (`tests/legacy_search.py`), checks the kernel against Python rank by rank, and has the spends accepted by the
model and, where `verifier/` is built, by the consensus library. Figures marked [measured] were measured.

## What is shared

A subset try hashes one message: the script code with t of the list's dummy-signature pushes deleted, then the end of
the transaction.

* **One hash for three components.** Where the components open the same number of entries (every level but 140) the
  message is the same for the three, which differ only in the number its digest is compared with. Mode 8 hashes it
  once for each component.
* **The hash state in front of the nonce is kept.** Every block before the end of the script code is the same at
  every nonce, so the state after those blocks belongs to the subset alone: 32 bytes a subset, 2.33 GB for all of
  level 124. At the next nonce a subset costs about three compressions in place of about 28.
* **The rule is applied to the hits.** The kernel reports every hit of the ranks it is asked for; component 1 takes
  its first, component 2 its first one that shares no entry with it, component 3 its first that shares none with
  either, and the pass jumps over the long runs of ranks that hold a taken entry.

## Prepared states

The kept states depend on the lock and the outpoint it is funded at, not on the outputs of the spend.
`legacy_fused.prepare(lock, outpoint)` computes them ahead, and `search(..., subsets=...)` then spends only the time
after the outputs are known. The whole of the work is the same: the gain is in when it is done.

## Whole searches [measured]

On an Apple M4 Pro, a macOS VM, every core, before this code was moved here (github.com/syncyberg/PQSB, branch
`speedup-legacy`): six spends at level 124, the solver's search against this one with the solver's nonces, 96.7 s
against 48.2 s, 2.0 times as fast; level 108 unchanged; level 92 0.69 s against 0.78 s.

After the move here, eight spends at level 124 on the same machine, each searched both ways in turn: 136.6 s by the
solver, 59.1 s with the fused subsets and the solver's nonces, 2.31 times as fast. (Measured with
`tests/legacy_bench.py`, where both kernels are.)

## Not measured

* No x86-64 machine: without the SHA-256 instructions of 64-bit ARM the kernel is plain C++.
* Memory: the states of level 124 need 2.33 GB; with less (`cache_bytes`), the first ranks are kept and the rest
  hashed again at every nonce. How a search fares with a part kept was tested for its result, not timed.
