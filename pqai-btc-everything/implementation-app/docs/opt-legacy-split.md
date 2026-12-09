# A legacy search split by phase between a GPU and the CPU

`legacy_fused.split_search`, with `--split` on `legacy spend` and `legacy demo`. The nonces come from a GPU build of
the solver (mode 7), one process for the whole search where the build can be kept running
(`docs/opt-legacy-persistent.md`); the subsets come from the kernels in the signer's process
(`docs/opt-legacy-cpu.md`). The spend is the one `legacy_four_solver.search` finds.

`--hybrid` (`docs/hybrid.md`) gives a GPU build and a CPU build a part of every phase. `--split` gives each device the
phase it is best at: a GPU makes billions of nonce tries a second, and the CPU kernels finish a kept hash state in
about three compressions for the three components at once.

**Not measured.** No machine with a CUDA GPU was at hand. `tests/legacy_split.py` runs the search with the CPU build
in the GPU build's place, and with the Metal build where it is built: it checks the result, that one process serves
a search, and that none is left behind. The Metal build cannot be kept running and starts once a batch of nonces.

## What to expect [estimate]

At level 124 on an NVIDIA A10 host, from the rates of each part measured alone: the nonces about 0.15 s on the GPU;
the subsets about 1.7 s on 16 ARM cores from nothing, and about 0.5 s on prepared states. That is beside 2.45 s for
`--persistent-solver` on that GPU. The A10's host is x86-64, where the kernels need their SHA-extension lanes
(`docs/opt-legacy-x86.md`), which are not measured either.

## To measure

On a machine with a GPU: `python3 tests/legacy_split.py --solver solver/search`, then `legacy demo --split` against
`--persistent-solver` and `--kept` on the same locks, in turn.
