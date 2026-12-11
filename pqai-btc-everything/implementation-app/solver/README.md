# solver

The default Legacy CPU path now calls `nonce_kernel.cpp` and `fused_kernel.cpp` as shared libraries.
`solver/build.sh --cpu-only` builds them and the reference CPU solvers without GPU tooling; `CXX` selects the compiler.
The descriptions of `search.cu` below apply to explicit reference/GPU backends and SegWit.
See the [branch guide](../README.md#legacy-optimized-branch).

The signer's searches for both locks: one CUDA source, `search.cu`, built for a GPU with `nvcc` or for the CPU with
`g++`.

```sh
solver/build.sh          # search_cpu always; search_armsha_cpu on 64-bit ARM; search_shani_cpu on x86-64 with the
                         # SHA extensions; search_metal on Apple silicon; search where nvcc is on the PATH
```

A CPU build takes one more argument, `--lanes N`: see [The CPU builds](#the-cpu-builds).

| mode | lock | what a try is | jobs written by |
|---|---|---|---|
| 4 | P2WSH | a locktime | `qsb2/solver.py` |
| 7 | legacy, component 0 | a sequence number, at one locktime | `qsb2/legacy_four_solver.py` |
| 8 | legacy, component 1, 2 or 3 | a subset of t of the free list entries (t of 3 to 5), by rank | `qsb2/legacy_four_solver.py` |

Modes 5 and 6 are still in `search.cu`: they searched an earlier legacy lock, and nothing writes their jobs any more.
Mode 8 runs on the same kernels, so they are to be taken out with a GPU build at hand to check the result.

**P2WSH.** A job holds the h + 1 digest preimages of one transaction, cut so that a try hashes only the block with the
locktime; the openings' second numbers sorted with their signs; and each position's two digests and length bounds.
The solver varies the locktime and reports a locktime at which every position has an opening, each used once.
`python3 -m qsb2 p2wsh spend` uses it by default. In the source a position is called a gate and the commitments a
pool.

**Legacy.** Modes 7 and 8 search the lock of `qsb2/legacy_four.py`, which `legacy spend` and `legacy demo` use.
Mode 7 holds component 0's two digests, z1 over the whole script and z0 after the first separator, each cut so that a
try hashes only the end of its preimage from the block with the sequence number. Mode 8 holds the script code after the
first separator, the offsets of the list's dummy-signature pushes still free, the hash state before each of them, and
the end of the preimage that every subset shares; a try is a subset of t of them (3 to 5), up to 240 entries, ranked in
lexicographic order of their positions in the script (`legacy_four_solver.unrank`). Each component has a vector of
secret scalars: a try computes d = 2 (z0 - z1) and looks n - d up among the vector's signed scalars, sorted, as mode 4
does, and reports the scalar and its sign (`HIT b=<sequence> j=<scalar> e=<sign>`, `HIT r=<rank> j=<scalar>
e=<sign>`). `tests/run.py` checks both modes against the Python search at D = 59, for the sizes of levels 124 and 140,
over ranges of sequence numbers and of ranks of each component.

Python checks every report again, for every mode.

## Build used for the measured figures

| | |
|---|---|
| card | NVIDIA GeForce RTX 5090 (compute capability 12.0), Windows driver 610.88, under WSL2 |
| CUDA | 12.9.86 (`nvcc`), from conda-forge (`cuda-nvcc`, `cuda-cudart-dev`), with g++ 14.4.0 |
| GPU build | `nvcc -O3 -o search search.cu`, as `build.sh` has it: no `-arch` |
| CPU build | `g++ -O2 -std=gnu++17 -x c++ -DQSB_HOST_BUILD -pthread -o search_cpu search.cu` |

Without `-arch`, nvcc embeds code for an older target and the driver compiles it for the card at the first launch,
which takes a few seconds once. A build with `-arch=sm_120` was tried and was not faster for mode 4: 1.67 to 1.70
billion tries a second against 1.71 to 1.74 for the default build, three runs of 2^34 tries each, and both found the
same hits. So `build.sh` names no architecture. That comparison was made with the first build, before the changes below.

## How the hashing is made fast

* **The rounds unrolled.** Both compression functions unroll their 64 rounds (`QSB_UNROLL`), so the 16 words of the
  message schedule stay in registers. With a loop and a computed index into the schedule, the compiler put it in local
  memory. The function that starts at a later round guards its first 16 rounds with a test that is the same for every
  thread of a job, so it unrolls as well.
* **Shared blocks from their schedule (mode 8).** The blocks after the last deleted push are the same for every subset.
  The loader computes their whole schedule once, with the round constants added, and a try runs only the rounds
  (`sha256_compress_kw`).
* **Words, not bytes (mode 8).** The loader lays the script code out as big-endian words starting at each byte offset
  modulo 4, so a word of the preimage with no deletion inside it is one load. Only a word in which a deleted push starts
  is built byte by byte.
* **Runs of consecutive subsets (mode 8).** Neighbouring ranks share their first deletions: in lexicographic order
  the last position changes at almost every step, and the one that changes only moves later in the script, with the
  positions after it set right behind it. A thread takes consecutive ranks (`kernel_subset_runs`) and keeps, for each
  deletion, the hash state at the start of the block that holds it, hashed with the deletions before it only. A subset
  resumes from the state of the first deletion in which it differs from the subset before, so most tries hash from the
  block of their last deleted push instead of their first. The reported hits are the same for every run length:
  `tests/run.py` checks runs of 1, 7 and 16 against Python.
* **Every block after the last deletion from its schedule (mode 8).** Not only the blocks of `post`, from the end of
  the list: once all t deletions lie behind a block, its bytes are the same for every subset at the
  same message offset. The loader computes the schedule of every such block before `q` (`full_kw`), so a try gathers
  and schedules only the blocks from its first changed deletion to its last.
* **No arrays indexed at run time in the nonce's and the locktime's digests (modes 4 and 7).** `gate_digest` wrote the
  four bytes of the sequence number or the locktime into the block at an offset known only when the kernel runs, which
  put the 32 words of the block in local memory. It now compares each word's index with that offset, so they stay in
  registers: the nonce kernel's stack frame went from 160 bytes to none. In the same way `length_window` chooses
  u = min(t, n - t) word by word instead of through a pointer.
* **One rotation fewer a round.** Σ1(e) = ROR(e ^ ROR(e, 5) ^ ROR(e, 19), 6) and Σ0(a) = ROR(a ^ ROR(a, 11) ^ ROR(a, 20),
  2), with the rotations written as the GPU's funnel shift (`__funnelshift_r`). Written with shifts, the same identity
  was 20 to 30% slower in every mode; the funnel shift with the usual form of the round gained nothing.
* **K + W four words a load.** The tables of precomputed schedules are 16-byte aligned, and `sha256_compress_kw` reads
  them as `uint4`: a load for four rounds.

Tried and not kept: forcing the hashing and arithmetic helpers inline (no change: they were inlined already); reading
the saved states of a run with compile-time indices (their 352 bytes of local memory go, but the kernel takes 141
registers and component 2 went from about 1,170 to 1,058 million a second); the same identity for the schedule's σ0
and σ1 (slower). A dedicated outer hash was not written: the second SHA-256's padding words are constants in fully
unrolled code, which the compiler folds already.

Only the tables a job file holds are read from it; the schedules are made when a job is loaded.

## Measured rates, RTX 5090 [measured]

| search | tries a second |
|---|---|
| mode 4, P2WSH at its real limits, 64 jobs of 2^29 locktimes (2^35 tries), two rounds | 3.94 and 4.16 billion |
| mode 4, a whole P2WSH search at the real limits on regtest, 2^38.70 tries in 123 s in the solver | 3.62 billion |
| mode 7, at level 124's sizes | 3.77 billion |
| mode 8, components 1, 2 and 3 at level 124's sizes (t = 4, 4, 4; K = 206) | 516, 505 and 502 million |
| mode 7, at level 140's sizes | 4.30 billion |
| mode 8, components 1, 2 and 3 at level 140's sizes (t = 3, 4, 5; K = 230) | 385, 471 and 437 million |

The legacy rates are over fixed tries at one transaction (`legacy_four_solver.rates`): every rank of a component, as
often as it takes; two rounds after a warm-up, which agreed within 3%. Spends found with them are in
[`../docs/legacy.md`](../docs/legacy.md). The first build of mode 4 ran at 1.79 billion tries a second;
each change above kept the reported hits exactly those Python finds.

The CPU build finds a P2WSH spend with two positions at 58 bytes, 2^22 tries, in seconds, and a legacy spend at
D = 58 in seconds.

## The CPU builds

A GPU thread is one try. A CPU core does better with a vector of tries, so the CPU builds do the hashing of modes 4,
7 and 8 in `cpu_wide.h`: the same SHA-256 rounds on L tries at once, one try a lane of a vector register. That code
only filters. A try whose lookup value could lie near a scalar goes to the kernel of `search.cu`, which decides and
reports as it always did: the hits are the kernels' own. `search.cu` includes `cpu_wide.h` only when `host_shim.h` has
defined `QSB_CPU_WIDE`, so neither the CUDA build nor the Metal build reads it.

* **The width, `--lanes N`.** N lanes at most: 16 with AVX-512, 8 with AVX2, 4 otherwise (SSE2, NEON), the widest
  the CPU has, found when the solver starts; the code for 8 and 16 is in every x86-64 build and runs only where the
  CPU has the instructions. `--lanes 1` is the same search with one try a lane through `sha256_compress` and its
  neighbours, the SHA-256 instructions in the builds that have them. `--lanes 0` runs the kernels as a GPU does, one
  GPU thread after another through `host_shim.h`, as every CPU build did before. Without `--lanes`: 16 lanes where the
  CPU has AVX-512; else `--lanes 1` in `search_shani_cpu` and `search_armsha_cpu`, and 8 or 4 lanes in `search_cpu`.
  The vectors are the compiler's own vector types, so one source serves every width. With `--lanes 0`, `host_shim.h`
  runs a launch's GPU threads on `--threads` workers, each a consecutive share of them, and a thread of mode 8 takes
  64 consecutive ranks unless `--run` says otherwise.
* **The test in front of the lookup.** A lookup passes only if x = 2 (z1 - z0) mod n (mode 4: 2 (Y - X) at the first
  position) lies within a window of a scalar. When a job is loaded, the top 16 bits of every such x are marked in a
  set. The top 32 bits of the two digests give those 16 bits up to one step either way, so a second set with each
  member's neighbours answers from one subtraction. At level 124's sizes three or four tries in a thousand go on to
  the exact test on four limbs, and about one in a thousand to the kernel [estimate: from the number of scalars].
* **Modes 4 and 7.** The two digests of the first position, or of component 0, for L consecutive locktimes or
  sequence numbers. Where a digest's preimage ends in two blocks and the four bytes end in the first, the second
  block's schedule is made once a job.
* **Mode 8.** A worker walks its ranks in order. For the subsets that share their first t - 1 deletions it hashes
  the message with those deletions once, one state a block. A try starts from the state in front of the block with
  its last deletion. That block depends only on the entry deleted last unless an earlier deletion lies in it too, so
  its schedule is made once a job for each entry, and L neighbouring entries take theirs in one go. From the next
  block on the message is the same for every subset at the same offset: the tries wait in a bucket for their block,
  and a full bucket runs to the end of the preimage as one vector, every lane on the job's schedules (`full_kw`,
  `post_kw`). `--run` has no effect here: it sets the run length of the kernels (`--lanes 0`).
* **A launch in pieces.** The workers of a launch take pieces of 2,048 tries (1,024 ranks in mode 8) from a shared
  counter until none is left. With one share a worker, a launch waited for the worker on its slowest core.
* **Four states at once (`--lanes 1`, SHA-256 instructions).** Mode 8's shared blocks run on four waiting tries in
  turn (`sha256_compress_kw_x4`), since one state alone leaves the instructions' unit idle between rounds.
* **Nothing left to `-O3`.** `build.sh` compiles with `-O2`, at which g++ does not unroll a loop where that makes the
  code larger. So the source unrolls what has to be unrolled: the 16 quads of rounds of `sha256_x86.h` are written
  out, the small loops over arrays of vectors in `cpu_wide.h` carry `QSB_UNROLL`, like the rounds, and with one try
  a lane the block of a digest is a copy with one or two words changed, not a loop over its words. Where the code
  for 8 or 16 lanes calls `sha256_compress` with the SHA extensions (mode 8's blocks in front of a try's last
  deletion), it clears the upper halves of the vector registers first (`vzeroupper`, in `WideVec::scalar`): g++ 13
  does not, and the instructions are slower with them set. On the machine of the measurements `-O3` then gains
  nothing and makes mode 8 with 16 lanes about a tenth slower in `search_cpu` [measured:
  [`../docs/opt-cpu.md`](../docs/opt-cpu.md), "`-O2` against `-O3`"]; on 64-bit ARM neither level was measured.

Python passes 65,536 tries a launch to a CPU build for modes 7 and 8 (`legacy_four_solver.CPU_BATCH`) and 2^20 for
mode 4. `default_solver` takes `search_armsha_cpu` or `search_shani_cpu` before `search_cpu`, and the legacy commands
do not take `search_cpu` by default on a CPU with the SHA-256 instructions
(`legacy_four_solver.default_legacy_solver`): there they search in Python unless `--solver` names it. That rule
predates `cpu_wide.h`; on a CPU with AVX-512 or AVX2 `search_cpu` is now faster than the Python search (below).

**Rates on 4 x86-64 cores with AVX-512 and the SHA extensions. [measured]** An Intel Xeon at 2.1 GHz (4 vCPUs of a
shared cloud VM, so within about 10 to 20% from run to run). Tries a second in millions, medians of three to five
runs of a fixed number of tries, 4 threads, the launch sizes Python passes. Modes 7 and 8: one transaction of a lock
of level 124 (the jobs of `legacy_four_solver.rates`; mode 8 is component 1, its first 6 to 30 million ranks). Mode
4: a lock of level 64 at its real lengths. Every figure, the rounds and each change: [`../docs/opt-cpu.md`](../docs/opt-cpu.md).

| search | mode 7, nonce | mode 8, subset | mode 4, locktime |
|---|---|---|---|
| `search_shani_cpu` before `cpu_wide.h` (the same as `--lanes 0`) | 5.8 | 1.6 | 6.3 |
| `search_shani_cpu` (16 lanes) | 33 | 7.2 | 42 |
| `search_shani_cpu --lanes 1` (SHA extensions) | 10 | 3.1 | 12 |
| `search_cpu` before `cpu_wide.h` | 2.1 | 0.46 | 2.4 |
| `search_cpu` (16 lanes) | 33 | 5.9 | 37 |
| `search_cpu --lanes 8` (AVX2) | 11 | 2.6 | 14 |
| `search_cpu --lanes 4` (SSE2) | 4.5 | 1.4 | 5.4 |
| Python, 4 processes (measured before `cpu_wide.h`) | 1.0 to 1.4 | 0.70 to 0.97 | |

The table predates the changes of "Nothing left to `-O3`". On another Xeon with AVX-512 and the SHA extensions, the
builds before and after them in turn, 4 threads, seven rounds, by the tries a CPU second: `search_shani_cpu --lanes 1`
1.42 times as fast in mode 4 and 1.31 times in mode 7; `search_cpu --lanes 8` 1.08 times in both; with 16 lanes and
in mode 8 nothing outside the spread, but for mode 7 in `search_shani_cpu`, 1.09 times. [measured:
[`../docs/opt-cpu.md`](../docs/opt-cpu.md), "`-O2` against `-O3`"]

`legacy rate --solver solver/search_shani_cpu` on the same machine: 30 to 35 million nonce tries and 5.5 to 7.5
million subset tries a second, over runs of a tenth of a second, and 43 to 45 s expected at level 124 [estimate: the
expected tries at these rates] where it gave 4 min. A spend at level 124 at its real lengths with `search_shani_cpu`:
2^29.0 tries, 54 s in the solver, accepted by the model (79 s for 2^28.4 tries before). [measured]

`search_armsha_cpu` takes the path of `--lanes 1`, with the mirror of `sha256_compress_kw_x4` in `sha256_armv8.h`,
whose rounds are written out as those of `sha256_x86.h` are. On an Apple M3 with Apple clang 14 its tests pass and it
makes 69.1 million tries a second on mode 4 (the lock with pins) and 52.7 million on the nonce with 8 threads, 2.11
and 1.98 times what it made before the two headers were written out; `-O3` adds 2.5 to 5% there, and `build.sh` keeps
`-O2` [measured: `benchmarks/macbook-m3-hybrid.md`]. Not measured: any other ARM core, and Apple clang 21, where the
old header was reported 5.5 times slower at `-O3`. `tests/run.py` checks every width of a CPU build against Python on
the machine it runs on. On Apple silicon `default_solver` takes `search_metal` first, and the legacy commands search
with it. On that M3 `search_armsha_cpu` is now the faster of the two on SegWit, so the SegWit commands do not take
`default_solver` blindly: where a GPU build and a CPU build with the SHA-256 instructions are both built,
`solver.segwit_solver` runs each on the lock for about half a second and takes the faster one, for a search expected
to take 2^30 tries or more (a shorter one is over in seconds on either, and takes `default_solver`). `p2wsh rate`
measures the build chosen that way and prints the two rates it compared. `--solver` names a build as before, and
`--hybrid` runs both at once. The choice is checked by `tests/run.py` with scripted rates and with two copies of a CPU
build; on a Mac it has not been run.

## The Metal build, Apple silicon

`build.sh` on an Apple silicon Mac also builds `search_metal`: the same arguments, job files and records as `search.cu`,
on the Mac's GPU, for every mode. Its host code is `search.cu`'s, compiled as for the CPU build, so it reads the jobs as
`search.cu` does; `metal_shim.h` takes the place of `host_shim.h`, with buffers in shared memory and each launch sent to
the kernel of the same name in `search.metal`, whose kernels are `search.cu`'s with the address spaces Metal asks for.
Before a kernel's first launch the GPU's layout of its job is compared with the host's. `shared.h` holds what the two
sources share: the job layouts, the round constants and the SHA-256 round. Without Xcode the kernels are compiled when
the program starts; with Xcode, `build.sh` compiles them ahead into `search.metallib`. Without `--run`, a thread of modes
6 and 8 tries 64 consecutive ranks, the best on an M3. `default_solver` picks `search_metal` where it is built (the SegWit commands may take `search_armsha_cpu`: above). Rates
and spends on an M3: [`../docs/bench-macbook-metal.md`](../docs/bench-macbook-metal.md).
