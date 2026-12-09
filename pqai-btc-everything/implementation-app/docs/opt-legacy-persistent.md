# One solver process for a legacy search

`qsb2/worker.py` and `solver/worker.h`, with `--persistent-solver` on `legacy spend` and `legacy demo`, and
`legacy_four_solver.search(persistent=True)`. A search at level 124 starts the solver about seven times, and each
start of the CUDA build pays for its context (`docs/opt-cuda.md`, "For the Python side"). Here one CPU or CUDA
process takes the search's requests one after another on its input and keeps its device buffers. The kernels, the job
files, the records and the results are unchanged, and the default is still one process a request. The Metal build
and `--hybrid` are outside it. `tests/legacy_persistent.py` runs the same build both ways and compares the records.

## Measured

On one NVIDIA A10 (Aliyun ecs.gn7i-c8g1.2xlarge, CUDA 12.8, Ubuntu 22.04), 100 paired spends at level 124 with the
level's own lengths, the patch against the unchanged solver, before this code was moved here (github.com/syncyberg/PQSB,
branch `ag/legacy-persistent-solver`). Every pair had the same transaction, tries and number of requests.

| mean a spend | one process a request | one process a search |
|---|---|---|
| search, with starts and ends | 3.523 s | 2.416 s |
| scriptSig and serialization | 0.037 s | 0.038 s |
| signing | 3.560 s | 2.453 s |
| in the solver's own loops, by its DONE records | 2.129 s | 2.151 s |
| the rest of the search | 1.394 s | 0.265 s |
| processes started | 7.08 | 1.00 |

Signing took 31.1% less time, 1.451 times as fast; the paired bootstrap interval of 5,000 resamples is 1.430 to 1.473.

## Not measured

* No other GPU. On an RTX 5090 the starts are two thirds of a level-124 search (`docs/opt-cuda.md`), so the gain there
  should be larger [estimate].
* Levels 132 and 140: their searches take minutes, and seven starts are nothing beside that.
* After the move here only the CPU build ran.
