# Practical Quantum Safe Bitcoin

This checkout is the `legacy-optimized` branch. Legacy signing defaults to the compact CPU implementation in
[`qsb2/legacy_optimized.py`](pqai-btc-everything/implementation-app/qsb2/legacy_optimized.py).
See its [build, API, validation and migration guide](pqai-btc-everything/implementation-app/README.md#legacy-optimized-branch).
The benchmark tables below are inherited reference measurements, not measurements of this branch.

This repository holds the paper *Practical Quantum Safe Bitcoin*, its implementation and benchmark records, and a Lean
formalization of its mathematical results. The paper builds two instances of practical quantum safe Bitcoin
(PQSB): **Legacy PQSB** (PQSB-legacy in the paper), which depends on legacy Bitcoin Script, and **SegWit PQSB**
(PQSB-segwit), which supports SegWit v0. They give three improvements:

* **Faster signing.** At a 124-bit classical forgery target, Legacy PQSB requires about 2^28.7 expected signing
  trials. Thirty spends at that level took 0.76 s on average in the solver on one RTX 5090. With the optimised
  solvers the estimate is about 24 s on a MacBook M3's GPU, where five spends on the build before took 10 to 23 s
  (about 9 to 21 s at the faster build's rates), and about 41 s on four x86 cores with the SHA extensions. A spend at
  that level was mined on mainnet in block 978,560.
* **A tradeoff between signing time and forgery resistance.** Raising Legacy PQSB's forgery target to about 132 bits
  requires about 2^35.2 signing trials: about 9 s expected on one RTX 5090, where three spends on the build before
  took 8 to 20 s, and about 12 minutes on the M3's GPU. SegWit PQSB makes the same trade: at 88 bits it requires
  about 2^35.5 trials, about 9 s on one RTX 5090 and about 6 minutes on the M3. Legacy PQSB comes at seven levels,
  from 92 to 140 bits, and SegWit PQSB at ten, from 64 to 95.
* **SegWit compatibility with mempool propagation.** SegWit PQSB fits the standard P2WSH relay limits, so any node
  relays its spends. At an 80-bit classical forgery target it requires about 2^27.5 signing trials: about 0.03 s
  expected on one RTX 5090, at 5.4 billion tries a second, and about 1.3 s on a MacBook M3 running its GPU and CPU
  cores together (`--hybrid`, 141 million tries a second), where three regtest spends took 1 to 2 s. Spends of the
  earlier SegWit locks were mined on mainnet: one at 91 bits in block 978,653, one at 88 bits in block 978,542 and
  one at 80 bits in block 978,456.

The level tables below give each setting's figures, and [`BENCHMARKS.md`](pqai-btc-everything/BENCHMARKS.md) what was
measured and what is estimated. Computation costs are separate from Bitcoin transaction fees.

## Getting started: the PQSB builder

The builder walks through a spend in either mode: pick SegWit or Legacy PQSB, mainnet or regtest, and a security level
with its expected time to sign on your hardware; then set up the vault's secrets, fund the vault, and spend it. Each
payment requires a new set of secrets, so the builder makes a new vault for each and keeps a list of them. It comes as a page in your browser and as the same
steps in the terminal, and both run the commands of
[`pqai-btc-everything/implementation-app/`](pqai-btc-everything/implementation-app) on your own machine.

You need Python 3.12 or later (no packages), a C compiler for the solver, and Rust for the consensus library that
checks every transaction. On Windows, run everything in [WSL2](https://learn.microsoft.com/windows/wsl/install)
(Ubuntu 24.04 or later): the build script and the tools expect Linux or macOS. On Ubuntu (or WSL2),
`sudo apt install git build-essential` gives git and the C compiler, and [rustup](https://rustup.rs/) installs Rust.
Build once, then run everything below from `implementation-app`:

```sh
cd /path/to/checkout/pqai-btc-everything/implementation-app
solver/build.sh                           # the solver: CPU builds, Metal on Apple silicon, CUDA where nvcc is found
(cd verifier && cargo build --release)    # Bitcoin Core's consensus library
```
**With an NVIDIA GPU**, `solver/build.sh` also builds the GPU solver, `search`, once `nvcc` (the CUDA compiler) is on
the PATH, and SegWit uses it automatically. For Legacy, select it explicitly with `--solver solver/search`. On Linux, install NVIDIA's
[CUDA toolkit](https://developer.nvidia.com/cuda-downloads). On Windows, the NVIDIA driver you have already serves
WSL2: install only the toolkit inside WSL2, from NVIDIA's WSL-Ubuntu repository (`sudo apt install cuda-toolkit`
after adding it), and never a Linux driver. Then put `/usr/local/cuda/bin` on the PATH and run `solver/build.sh`
again. `nvidia-smi` shows the GPU and the newest CUDA version its driver takes; the toolkit must not be newer.

**In the browser:**

```sh
python3 tools/pqsb_app.py                 # opens the page on 127.0.0.1 and prints its address
```

**In the terminal:**

```sh
python3 tools/pqsb_cli.py                 # asks each step in turn; q quits, and running it again goes on where it stopped
```

**Try it on regtest first.** With [Bitcoin Core](https://bitcoincore.org/en/download/) installed, choose Regtest on the
page, give it the folder that holds `bitcoind`, and start the regtest node: its wallet of play coins pays the vault and
mines the transactions for you. In the terminal:

```sh
BITCOIN_BIN=/path/to/bitcoin/bin python3 tools/pqsb_cli.py --regtest
```

New vaults start at 80 bits for SegWit and 124 for Legacy, and any level of the tables can be chosen; for SegWit with
real value choose 80 bits or more. [`docs/pqsb-app.md`](pqai-btc-everything/implementation-app/docs/pqsb-app.md)
describes both in full.

## Explorer

The explorer finds every PQSB transaction on Bitcoin mainnet in the blocks of your own Bitcoin Core node, checks each
spend (the script model, Bitcoin Core's consensus library, the relay limits, T's lengths, the pins), and shows them on
a static page that reads only a JSON index. The node's RPC stays on localhost; the page never talks to it.

```sh
cd pqai-btc-everything/implementation-app
python3 -m qsb2 scan --follow --mempool       # from block 978,243 to the tip, then each new block; writes explorer/index.json
python3 -m http.server -d explorer 8000       # the page, explorer/index.html, at http://127.0.0.1:8000/
```

[`docs/explorer.md`](pqai-btc-everything/implementation-app/docs/explorer.md) covers the node's setup, running the
scanner as a service, and publishing the page.

## What is here

| path | what it is |
|---|---|
| [`Paper/introspection-pqsb.pdf`](Paper/introspection-pqsb.pdf) | the paper, *Practical Quantum Safe Bitcoin*; its LaTeX source is [`Paper/introspection-pqsb.tex`](Paper/introspection-pqsb.tex), with [`Paper/references.bib`](Paper/references.bib) |
| [`Paper/introspection-lean/`](Paper/introspection-lean/README.md) | the Lean 4 development of the paper's introspection-signature framework |
| [`pqsb-lean/`](pqsb-lean/README.md) | the Lean 4 formalization: machine-checked proofs of the paper's counting, work and forgery bounds, and its parameter figures |
| [`pqai-btc-everything/`](pqai-btc-everything/README.md) | the implementation and benchmark archive |
| [`pqai-btc-everything/BENCHMARKS.md`](pqai-btc-everything/BENCHMARKS.md) | the benchmarks against the paper's figures, each marked measured, estimated or the paper's |
| [`pqai-btc-everything/benchmarks/`](pqai-btc-everything/benchmarks) | the RTX 5090 and MacBook M3 reports, and every setting of the paper at each machine's rates |
| [`pqai-btc-everything/implementation-app/`](pqai-btc-everything/implementation-app/README.md) | the implementation with the builder: both locks (SegWit PQSB with pins), the solver with the GPU searches of both, the page and the CLI |
| [`pqai-btc-everything/implementation-main/`](pqai-btc-everything/implementation-main/README.md) | an earlier snapshot: both locks, with SegWit PQSB's lock without pins, the P2WSH solver, the tests, and that lock's mainnet spend |
| `pqai-btc-everything/implementation-cuda/` | a snapshot with the GPU search of Legacy PQSB for NVIDIA GPUs |
| `pqai-btc-everything/implementation-metal/` | a snapshot with an earlier Metal build for Apple silicon; the M3 GPU figures come from the later build in `implementation-app/` |

## Experimental software

**This is experimental software. Do not trust it with coins you cannot afford to lose.**

* Nothing here has been audited. The PQSB implementation and Lean formalizations are unaudited research code
  provided "as is", without warranty, under the [MIT license](LICENSE), subject to its scope and exclusions.
* The forgery figures rest on our security arguments and on the assumptions in
  [`docs/security.md`](pqai-btc-everything/implementation-app/docs/security.md). `pqsb-lean/` checks the paper's
  mathematics, not the scripts: no proof has been machine-checked for the scripts themselves.
* Legacy PQSB's list selections have no clamp; that every accepted spend selects the disclosed entries is an
  argument, tried by the tests, not a proof.
* A mistake in a script, in key generation, or in the handling of `lock.json` can lose the coins for good.
* Secrets are stored in plaintext in this demo, so it should not be used to secure large sums.

Run every step on regtest first, then lock a small amount.

## License

The PQSB implementation in `pqai-btc-everything/` and both Lean formalizations in `pqsb-lean/` and
`Paper/introspection-lean/` are licensed under the [MIT license](LICENSE), with the explorer excluded.
The paper and explorer remain unlicensed. See [LICENSE](LICENSE) for the precise scope and the list of
excluded explorer files, including the scanner, its clients, tests and documentation.
Third-party dependencies retain their own licenses.

## The locks and their levels

A level is the classical forgery work, in bits: a forger who holds the openings of one spend succeeds with chance at
most 2^-level a try. The signer's tries are the expected tries to find a spend. The times are expected times at the
rates the optimised solvers of `implementation-app/` measured on each machine; [`BENCHMARKS.md`](pqai-btc-everything/BENCHMARKS.md)
gives the measured spends, most of which ran on the builds before.

**SegWit PQSB: the P2WSH lock with tags over groups**
([`docs/tags.md`](pqai-btc-everything/implementation-app/docs/tags.md)). The spend is standard: any node relays it.

A tag covers a group of two or three positions, and a spend is published only if it leaves a forger at most the cap
of arrangements. The table is a subset of the possible settings: for each level, the layout with the fewest signer's
tries within half a bit of the bound, from a search over 2 to 4 groups, 7 to 10 positions and caps 1 to 6.

| level | positions | commitments | cap | lengths of T | bytes | signer's tries | RTX 5090 | MacBook M3, GPU | MacBook M3, CPU build | 4 x86 cores |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 8 | 113 | 1 | 58, 7 × 59 | 2,686 | 2^11.46 | under a second | under a second | under a second | under a second |
| 72 | 8 | 113 | 1 | 57, 7 × 59 | 2,686 | 2^19.46 | under a second | under a second | under a second | under a second |
| 77 | 9 | 82 | 4 | 57, 8 × 59 | 2,036 | 2^24.90 | under a second | under a second | under a second | under a second |
| 79 | 8 | 113 | 2 | 56, 7 × 59 | 2,686 | 2^26.99 | under a second | 2 s | 2 s | 3 s |
| 80 | 8 | 113 | 1 | 56, 7 × 59 | 2,686 | 2^27.46 | under a second | 3 s | 2 s | 4 s |
| 85 | 9 | 82 | 4 | 56, 8 × 59 | 2,036 | 2^32.90 | 1 s | 2 min | 95 s | 3 min |
| 87 | 8 | 113 | 2 | 55, 7 × 59 | 2,686 | 2^34.99 | 6 s | 10 min | 7 min | 14 min |
| 88 | 8 | 113 | 1 | 55, 7 × 59 | 2,686 | 2^35.46 | 9 s | 14 min | 9 min | 19 min |
| 93 | 9 | 82 | 4 | 55, 8 × 59 | 2,036 | 2^40.90 | 6 min | 10 hours | 6.7 hours | 14 hours |
| 95 | 8 | 113 | 2 | 54, 7 × 59 | 2,686 | 2^42.99 | 27 min | 43 hours | 29 hours | 58 hours |

Every script has 201 operations and three groups, and the bound of level L is 2^-L.00. A spend is about 1,180 vB with
8 positions and about 1,065 vB with 9. The first three time columns take rates measured on this lock at level 80: 5.40
billion tries a second on the RTX 5090, the average of five runs of about 20 s
([`benchmarks/rtx5090-segwit-tags.md`](pqai-btc-everything/benchmarks/rtx5090-segwit-tags.md)), and on the M3 57.1
million on its GPU and 85.0 million on its 8 CPU cores with the SHA-256 instructions
([`benchmarks/macbook-m3-hybrid.md`](pqai-btc-everything/benchmarks/macbook-m3-hybrid.md)); with both of the M3's
builds at once the rate was 141.4 million. The last column takes 42.1 million on four cores of an Intel Xeon with the
SHA extensions and AVX-512, measured on an earlier lock (`docs/opt-cpu.md` in `implementation-app/`). No spend above
level 80 has run at its real lengths.

**Locks made before.** SegWit PQSB's earlier lock, with pins
([`docs/pins.md`](pqai-btc-everything/implementation-app/docs/pins.md)), is no longer made: it needs 6.9 to 20 times
more tries at the level of the same name. A lock with pins that is already funded is spent as before. The same holds
for the first SegWit PQSB, the P2WSH lock without pins
([`docs/p2wsh.md`](pqai-btc-everything/implementation-app/docs/p2wsh.md)).

**Legacy PQSB: the legacy lock with four components**
([`docs/legacy.md`](pqai-btc-everything/implementation-app/docs/legacy.md)). A nonce component and three subset
components over one list of secrets, each with its own vector of committed scalars. Both transactions are
nonstandard and go to a miner directly.

| level | D | list, openings | scalars | signer's tries | RTX 5090 | MacBook M3, GPU | 4 x86 cores |
|---|---|---|---|---|---|---|---|
| 92 | 57, 57, 57, 57 | 206; 4, 4, 4 | 30, 37, 40, 43 | 2^19.80 | under a second | under a second | under a second |
| 100 | 56, 57, 57, 57 | 206; 4, 4, 4 | 30, 37, 40, 43 | 2^26.11 | under a second | 1 s | 2 s |
| 108 | 56, 56, 57, 57 | 206; 4, 4, 4 | 30, 37, 40, 43 | 2^27.25 | under a second | 7 s | 11 s |
| 116 | 56, 56, 56, 57 | 206; 4, 4, 4 | 30, 37, 40, 43 | 2^28.05 | under a second | 14 s | 24 s |
| 124 | 56, 56, 56, 56 | 206; 4, 4, 4 | 30, 37, 40, 43 | 2^28.71 | under a second | 24 s | 41 s |
| 132 | 55, 56, 56, 56 | 222; 4, 4, 4 | 48, 26, 26, 27 | 2^35.15 | 9 s | 12 min | 20 min |
| 140 | 56, 56, 55, 55 | 230; 3, 4, 5 | 28, 29, 30, 28 | 2^41.27 | 14 min | 17 hours | 28 hours |

Every script has 198 or 199 operations and 9,987 to 10,000 bytes. Each column uses the component rates the optimised
build measured at level 124: on the RTX 5090 4.34 billion nonce tries a second and about 0.6 billion subset tries, on
the M3's GPU 53.3 million and about 12 million, on the x86 cores 33.4 million and about 7 million.

## Running the implementation by hand

The builder above runs these same commands for you. The commands below run in
[`pqai-btc-everything/implementation-app/`](pqai-btc-everything/implementation-app), after the build above:

```sh
cd pqai-btc-everything/implementation-app
python3 tests/run.py                      # the quick tests, about a minute
python3 tests/pins.py                     # SegWit PQSB's lock with pins, and its mainnet spend; about a minute
python3 -m qsb2 count                     # every lock: bytes, operations, figures, times
python3 -m qsb2 check-mainnet             # the spends of the first P2WSH lock on mainnet, rebuilt and checked from public data
```

The spend commands run Bitcoin Core's consensus library on every spend before they write it, when `verifier/` is
built. Build it.

**On regtest first.** With Bitcoin Core's `bitcoind` in `BITCOIN_BIN`, a demo builds a lock, funds it, finds the
spend, checks it and mines it on a private regtest node:

```sh
export BITCOIN_BIN=/path/to/bitcoin/bin
python3 -m qsb2 p2wsh demo --level 64 --real        # SegWit PQSB at its real lengths: a second on a CPU
python3 -m qsb2 legacy demo --level 124 --D 58     # Legacy PQSB at a low-work length: seconds
python3 -m qsb2 legacy demo --level 124 --D 56     # Legacy PQSB at its real lengths: seconds on a GPU
python3 tests/run.py --regtest                      # every demo the tests run
```

To lock real coins, follow "How to spend" in the
[implementation README](pqai-btc-everything/implementation-app/README.md).

**Secrets and one use.** `lock.json` holds the secrets. It is written with mode 600; never commit it or send it. A
lock is spent once. The tools refuse a second, different spend, which would show more openings.

## The Lean formalization

```sh
cd pqsb-lean
lake exe cache get    # prebuilt Mathlib
lake build
```

[`pqsb-lean/README.md`](pqsb-lean/README.md) maps each result of the paper to its Lean theorem.
