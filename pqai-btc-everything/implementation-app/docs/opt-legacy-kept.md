# The subset components on hash states the solver keeps

`solver/kept.h` (mode 9) and `qsb2/legacy_kept.py`, with `--kept` on `legacy spend` and `legacy demo`. One process of
the solver serves the whole search (`docs/opt-legacy-persistent.md`). The nonces are mode 7's. The subsets of
components 1, 2 and 3 are searched in one pass a nonce on hash states that stay in the solver's memory, the GPU's in
the GPU build. The spend is the one `legacy_four_solver.search` finds.

**Not measured on a GPU.** No GPU was at hand: the kernel is the CUDA source's, built and tested here as the CPU build
of that source (`host_shim.h` runs the same kernel function on threads). `tests/legacy_kept.py` checks what it computes,
rank by rank against Python, and what the host does with it; it says nothing of how fast a GPU runs it, nor that
nvcc compiles it. Every figure below is an estimate.

## What mode 9 does

A job of mode 9 is a job of mode 8 over every list entry, with the tables of up to three components and the number
of blocks at its end that hold script code only.

* **One hash for three components.** Components that open the same number of entries hash the same message for a
  subset; the kernel looks one digest up in each table. Mode 8 hashes it once a component.
* **The state in front of the nonce's blocks is kept**, 32 bytes a rank in device memory, by whole pieces of ranks:
  2.33 GB for all of level 124. A process that stays holds it from one request to the next, for up to four locks and
  outpoints. On a kept state a try is the nonce's blocks (K + W made once a job), the second hash and three lookups:
  the same work in every thread of a warp, with no unranking and no gathering of script bytes. Mode 8 answers the
  uneven work of its tries with tiles (`docs/opt-cuda.md`); here there is none.
* **Every hit of the range is reported**, and Python applies the search's rule to them. A launch with more hits than
  the device keeps (256) is cut in two and run again.
* **States before the outputs are known**: `legacy_kept.prepared(lock, outpoint)` holds a solver with the states
  computed, for any number of spends at that outpoint.

Level 140, whose components open 3, 4 and 5 entries, takes a job a component: all of components 1 and 2 fit (64 MB
and 3.6 GB), and the first ranks of component 3, whose 5.1 x 10^9 subsets would need 163 GB.

## What to expect [estimate]

Mode 8 makes 0.58 to 0.73 G tries a second on an RTX 5090, which does about 25 G compressions a second
(`docs/opt-cuda.md`): a try costs about as much as 35 compressions, and three components three tries. On a kept state
the three cost about four compressions and 32 bytes read. The subset search is about nine tenths of the solver's own
time at level 124, so most of what `--persistent-solver` leaves of a level-124 spend is in reach. How much of it a
GPU gives back is for a measurement to say: memory traffic, the requests' own cost and the first pass that computes
the states all count against it.

## To measure

`python3 tests/legacy_kept.py --solver solver/search` on a machine with a GPU first: it runs the same checks on the
CUDA build. Then `legacy demo --kept` against `--persistent-solver` on the same locks, in turn.
