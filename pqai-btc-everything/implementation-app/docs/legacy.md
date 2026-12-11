# Legacy PQSB

Legacy PQSB is the legacy lock with four components, for a bare legacy output, at seven levels from 2^92 to 2^140 of classical forgery
work. Both of its transactions are nonstandard, so the funding and the spend go to a miner directly. Code:
`qsb2/legacy_four.py`, with its solver jobs in `qsb2/legacy_four_solver.py`.

## The levels

| level | D | openings | list K | scalars | script | signing trials: nonce, then the three subset searches | RTX 5090 | MacBook M3, GPU |
|---|---|---|---|---|---|---|---|---|
| 92 | 57, 57, 57, 57 | 4, 4, 4 | 206 | 30, 37, 40, 43 | 9,987 bytes, 199 ops | 2^19.80 = 2^18.10, 2^17.80, 2^17.68, 2^17.58 | under a second | under a second |
| 100 | 56, 57, 57, 57 | 4, 4, 4 | 206 | 30, 37, 40, 43 | 9,987 bytes, 199 ops | 2^26.11 = 2^26.10, 2^17.80, 2^17.68, 2^17.58 | under a second | 2 s |
| 108 | 56, 56, 57, 57 | 4, 4, 4 | 206 | 30, 37, 40, 43 | 9,987 bytes, 199 ops | 2^27.25 = 2^26.59, 2^25.80, 2^17.68, 2^17.58 | under a second | 8 s |
| 116 | 56, 56, 56, 57 | 4, 4, 4 | 206 | 30, 37, 40, 43 | 9,987 bytes, 199 ops | 2^28.05 = 2^27.07, 2^26.28, 2^25.68, 2^17.58 | under a second | 15 s |
| 124 | 56, 56, 56, 56 | 4, 4, 4 | 206 | 30, 37, 40, 43 | 9,987 bytes, 199 ops | 2^28.71 = 2^27.57, 2^26.78, 2^26.18, 2^25.58 | under a second | 26 s |
| 132 | 55, 56, 56, 56 | 4, 4, 4 | 222 | 48, 26, 26, 27 | 10,000 bytes, 199 ops | 2^35.15 = 2^35.14, 2^27.50, 2^26.92, 2^26.25 | 11 s | 19 min |
| 140 | 56, 56, 55, 55 | 3, 4, 5 | 230 | 28, 29, 30, 28 | 9,995 bytes, 198 ops | 2^41.27 = 2^41.18, 2^35.89, 2^36.42, 2^34.20 | 17 min | 25 hours |

The level is the classical forgery work: a forger with the openings of one spend passes one try with chance at most
prod over the four components of (p_D + Delta_D), 2^-124.00 at level 124. `python3 -m qsb2 count` prints the table.

**The times are estimates**: the expected tries at measured rates. The RTX 5090 column takes the rates of the
solver's modes 7 and 8 measured at level 124 on that card (below): 3.77 billion nonce tries a second, and 516, 505 and
502 million subset tries a second for components 1, 2 and 3. It leaves out starting the solver and writing its jobs;
the spends found on regtest (below) took longer at levels 124 and 140 for that reason. The M3 column is the
10-core GPU of a MacBook Pro M3, with the solver's Metal build (`search_metal`), at the rates `legacy rate --solver
solver/search_metal` measured there: 33.4 million nonce tries a second, and 12.0, 12.2 and 11.7 million subset tries a
second. Five spends at level 124 took 16.7 s on average in the solver, at 2^28.05 tries against 2^28.71 expected
([`bench-macbook-metal.md`](bench-macbook-metal.md)). The
Python search on the same machine's 8 cores is about 8 times slower: level 124 in about 4 minutes. `qsb2/estimates.py`
holds the rates.

## How it works

Four components, each with one position and its own vector of secret scalars, committed in the script as SHA1(Sigma)
with Sigma = (r, s) and type ALL. Each runs the four checks of SegWit PQSB with its opening and a short signature T
of exactly D bytes.

* **Component 0** opens one of its N_0 scalars. The signer varies the nonce of the transaction, the sequence number
  and the locktime, until some scalar of the vector lets T be short.
* **Components 1, 2 and 3** each open one of their own scalars and t_i entries of one list of K auxiliary secrets.
  Each list entry is a nine-byte dummy signature J_e pushed directly before its commitment C_e = HASH160(SHA256(x_e)).
  OP_CHECKMULTISIG checks the component's opening, its t_i dummy signatures and T, and deletes every signature it
  checks from the script it hashes. So the entries chosen set the component's first digest: C(K, t_i) choices at one
  nonce, searched without disturbing the components already solved.
* **One list, three openings.** Component 1 opens x_e (OP_SHA256 OP_HASH160), component 2 opens SHA256(x_e)
  (OP_HASH160), component 3 opens SHA256(SHA256(x_e)) (OP_RIPEMD160). A selected entry's dummy signature is consumed.
  So a later component can hash an earlier opening forward but cannot select that entry again, and an earlier
  component cannot use a later opening without inverting SHA-256. After a spend, each component has one subset.
* **Separate scalar vectors.** A forger cannot move a revealed scalar to another component, so the bound has no factor
  for assignments.

**Why four components.** The forgery bound multiplies over the components, and the signer's work adds up. Four
factors of about 2^-31 reach 124 bits, so each component needs about 2^26 tries. Each subset search draws from
C(206, 4), about 2^26 subsets, so it finds a passing one at about 71% of the nonces that reach it; the expected
tries include the restarts.

**The digests.**

| script code | checks |
|---|---|
| W, the whole script | the co-signature; (Sigma_0, A_0) and (T_0, B_0) |
| V, after the first separator | (T_0, A_0) and (Sigma_0, B_0) |
| V with component i's t_i dummy signatures deleted | (Sigma_i, A_i) and (T_i, B_i) in OP_CHECKMULTISIG |
| Y_i, after component i's own separator | (Sigma_i, B_i) and (T_i, A_i) |

All three OP_CHECKMULTISIGs run before the last three separators, so every component's first digest holds the whole
list. The eight digests of a spend are distinct.

**The selections.** A scalar selection is clamped: `<i> OP_ROLL <c> OP_MIN OP_ROLL <b> OP_PICK OP_SHA1 OP_EQUALVERIFY`.
A list selection is not: `<i> OP_ROLL OP_DUP OP_PICK <o> OP_ROLL <hash> OP_EQUALVERIFY OP_ROLL`, seven operations,
eight in component 1. The script opens with `OP_DEPTH <57> OP_EQUALVERIFY`, which fixes the number of scriptSig items.
Each component leaves its checked signature, keys and T in place, and these items bound what a list index can reach:
an index that reaches past the list names a checked signature or key, whose neighbour is no 20-byte commitment, or it
ends the selection with a key handed to OP_CHECKMULTISIG as a signature. So every accepted execution selects genuine,
distinct list entries. That is an argument, tried by the tests below, not a machine-checked proof.

**A co-signature.** The script also checks an ordinary ECDSA signature under a fresh key, first. It holds against a
classical attacker as any Bitcoin key does.

## The script

Built from a model of the stack, which reads every depth: `python3 -c "from qsb2 import legacy_four as f; print(f.Lock.level(124).consts)"`.
The depths equal their closed forms, which `tests/run.py` checks: with U = 2K + sum N_i, G_i the entries taken before
component i, and H_i = U + 2 + 3(i - 1) - G_i, the scalar fetches are a_i = H_i + 3t_i + 4 and b_i = H_i + 3t_i + 3, the
clamp c_i = 2K + sum_(j <= i) N_j - G_i - (i - 1), the list index fetches H_i + t_i - j, the opening fetches
H_i + 2t_i + 1 - 2j, and the late rolls U - 11 and U - 10.

* Operations: 21 + sum over the three subset components of (22 + 9 t_i) + t_1: 199 for (4, 4, 4), 198 for (3, 4, 5).
* Bytes: 447 + t_1 + 31 K + 21 sum N_i: 9,987 at level 124.
* The scriptSig: 57 items, about 1,670 bytes. The stack peaks at 617 items.

## Signing

`legacy spend` and `legacy demo` default to `qsb2/legacy_optimized.py`; see the
[branch guide](../README.md#legacy-optimized-branch). `--solver PATH` selects a reference CPU or GPU solver, and
`--python` selects Python on every core. The nonce is checked first, then the first passing, disjoint subsets in
component order. Compatible components share a digest computation. When a component has no eligible subset, the
search proceeds to the next nonce. The reference search's
expected tries, with p_i = N_i (p_(D_i) - p_(D_i - 1)), m_i = C(K - G_i, t_i) and theta_i = 1 - (1 - p_i)^(m_i):
Q_0 = 1 / (p_0 theta_1 theta_2 theta_3) nonce tries, and Q_i = 1 / (p_i theta_(i+1) .. theta_3) subset tries. A later
component can try a subset an earlier one rejected, which the count ignores; a bound for that, worked out for these
settings, is a factor below 1.0001 [not recomputed here].

**The GPU search.** `qsb2/legacy_four_solver.py` writes the jobs; `solver/search.cu` runs them (`solver/README.md`).

* *Mode 7, component 0.* A try is a sequence number at one locktime. Both digests take it, z1 over the whole script
  and z0 after the first separator, and each preimage is cut so that a try hashes only its end.
* *Mode 8, components 1, 2 and 3.* A try is a subset of t_i of the K - G_i free list entries, by its rank in
  lexicographic order of their positions in the script. z1 hashes the script code after the first separator with
  those dummy-signature pushes deleted; z0, after the component's own separator, is fixed for the transaction. A try
  hashes from the block of its first deleted push to the end; a thread tries 8 consecutive ranks and hashes each from
  its first deletion that differs from the rank before, so mostly from its last. The list lies near the end of the
  script, and the blocks after the last deletion are the same for every subset: their schedules are made once.
* *The test.* d = 2 (z0 - z1), looked up among the component's signed scalars, sorted: only the two neighbours of
  n - d can give T of exactly D bytes. A hit names the scalar and its sign, and Python checks it again.
* *Restarts, in few runs.* Component 0 finds as many nonces in one run as a spend is expected to need (at most 256,
  and while their tries stay under 2 x 10^10): 3 at level 124, 1 at 132, 256 at 140. Component 1 then runs over all of
  them in one run, in order, up to its first hit. At level 140 a nonce passes component 1 with chance 0.0266 only, so
  this saves starting the solver about 30,000 times a spend.

**Rates on one RTX 5090. [measured]** The GPU build of the legacy search (`solver/build.sh`, CUDA 12.9), over fixed
tries at one transaction (`legacy_four_solver.rates`): every rank of a component, as often as it takes; two rounds
after a warm-up, which agreed within 3%.

| sizes | nonce tries a second | component 1 | component 2 | component 3 |
|---|---|---|---|---|
| level 124: t = 4, 4, 4; K = 206; N = 30, 37, 40, 43 | 3.77 billion | 516 million | 505 million | 502 million |
| level 140: t = 3, 4, 5; K = 230; N = 28, 29, 30, 28 | 4.30 billion | 385 million | 471 million | 437 million |

At level 140 a run of component 1 covers only C(230, 3) = 2,001,460 subsets, so starting each job weighs more.

**Spends at the real lengths on regtest. [run]** `legacy demo --level 124 --D 56 56 56 56` and `--level 132 --D 55 56
56 56`, three times each, with that GPU build on one RTX 5090 and Bitcoin Core 28.1, on 2 December 2026.
Each spend was found by the solver, checked in Python, accepted by the model and by Bitcoin Core's consensus library,
refused by both with one satoshi less, and mined with generateblock. The mempool refuses both transactions as
nonstandard, as expected. The search time is the solver's own count: its kernel loop, up to the end of the batch
with the hit, over every run of a spend. "In all" adds starting the solver, about 0.25 s a run (CUDA's set-up in each new
process; a run of the CPU build starts in under 0.01 s), four to seven runs a spend at level 124, and Python writing
the jobs and checking every hit, about 0.13 s. The tries run up to each hit; "nonces" counts those that passed
component 0 and were tried further.

| level | search, in the solver | in all | nonce tries | subset tries, components 1, 2, 3 | all tries | nonces | spend | txid |
|---|---|---|---|---|---|---|---|---|
| 124 | 0.6 s | 2.1 s | 232,484,617 | 66,101,808, 71,669,496, 265,091 | 2^28.46 | 2 | 1,748 bytes | `9c1b91d663a85b14...` |
| 124 | 0.4 s | 1.4 s | 143,757,542 | 26,192,294, 29,482,329, 36,356,587 | 2^27.81 | 1 | 1,744 bytes | `8252e75f51829014...` |
| 124 | 2.5 s | 7.2 s | 766,063,229 | 275,038,764, 328,458,796, 144,068,732 | 2^30.50 | 7 | 1,743 bytes | `2c2d625a7bb36b7a...` |
| 132 | 19.5 s | 27.6 s | 76,021,543,098 | 273,570,472, 284,906,772, 50,815,727 | 2^36.16 | 5 | 1,745 bytes | `648c607e6ab94f6d...` |
| 132 | 7.6 s | 10.9 s | 29,756,186,037 | 42,238,051, 147,286,061, 45,358,492 | 2^34.80 | 2 | 1,748 bytes | `62655f56d6ec9e7e...` |
| 132 | 10.7 s | 16.7 s | 38,411,926,069 | 340,004,578, 31,451,774, 232,303,262 | 2^35.18 | 5 | 1,745 bytes | `f16f48a9571870f3...` |

Thirty more spends at level 124, the same way on the same day: all found, accepted by the model and the library,
refused with one satoshi less, and mined. The search in the solver took 0.76 s on average (median 0.60 s, 0.4 to
2.2 s), 2.36 s in all; 2^28.78 tries on average, and 2.23 nonces.

Expected: 2^28.71 tries at level 124 and 2^35.15 at 132, about 0.5 s and 11 s at the rates above. At level 132 most of
the search is the nonce search, as expected. Level 140 was not spent: its expected 17 minutes a spend was stopped.

**Checked. [run]**

* `tests/run.py`:
  * the settings 124, 132 and 140: their bytes, operations, signing trials and forgery work;
  * every depth the model of the stack gives equals its closed form above;
  * a spend at D = 58 found in Python, accepted by the model and by Bitcoin Core's consensus library: 57 items, a peak
    stack of 617; the eight digests distinct;
  * the list selections without a clamp: for the first and the last selector of each component, about 160 index values,
    every value from just under the first retained signature to past the scriptSig items, a sample across the list, and
    values far out: only the honest index is accepted;
  * each scalar selection: of about 35 indices, past the clamp included, only the honest one is accepted;
  * openings moved between components, at the index of the entry they open and around it: component 2 or 3 with an
    entry of component 1, hashed forward; component 3 with an entry of component 2; component 1 or 2 with an entry of a
    later component, opened by what the spend showed: all refused;
  * component 2 given component 1's scalar: no scalar index is accepted;
  * one scriptSig item more or fewer, a wrong co-signature, one satoshi less: refused;
  * the solver's modes 7 and 8, every build there is (CPU, CPU with the SHA instructions, GPU, Metal), at D = 59 for the sizes of levels 124 and 140 (t = 4, 4, 4
    and 3, 4, 5): over 4,096 sequence numbers and three ranges of 1,024 ranks of each component, with runs of 1, 7 and
    16 ranks a thread, the hits, with their scalars and signs, are exactly those Python finds; and the first hit of each
    is the first find of the Python search's own functions;
  * spends at D = 58 found by the solver for the sizes of levels 124 and 140: accepted by the model and the consensus
    library, refused with one satoshi less.
* On regtest with Bitcoin Core 28.1, `legacy demo --level 124 --D 58` with the solver and with `--python`, and with the
  solver the spends at the real lengths above. Before the solver, `legacy demo --level 124 --D 56`, the
  124-bit setting at its real lengths: found in Python in 97.4 s on 4 cores (31,864,817 nonce tries and 974,136,
  31,201,673 and 28,869,042 subset tries; 2^26.5 against 2^28.7 expected), a spend of 1,744 bytes accepted by the
  model and the library, refused with one satoshi less, and mined with generateblock. The mempool refuses both
  transactions as nonstandard.

**Not done.**

* A spend at level 140's real lengths: the search was started on regtest and stopped before it finished.
* Several nonces in one subset try: every subset search runs at one nonce.
* One hash for components 1, 2 and 3 at once: with equal t_i they hash the same script copy for a subset, so one
  digest could be tested against all three vectors. Not written.
* A machine-checked proof of the selections and of the bound.
* A search for the best settings at each level: the levels below 124 keep the sizes of 124 and only lengthen T.

## Spending

Both transactions are nonstandard. The funding output is the whole script as a bare scriptPubKey: about 10,000 bytes,
so about 40,000 sats at 4 sat/vB before the rest of the funding transaction. The spend, about 1,750 bytes, uses
OP_CODESEPARATOR and FindAndDelete in a legacy script. Both go to a miner that takes nonstandard transactions. At
least about 4 sat/vB is what such a miner asked on 1 December 2026. A lock at level 124 was funded and spent on
mainnet in blocks 978,535 and 978,560, both mined by MARA Pool at 3.0 sat/vB ([`mainnet.md`](mainnet.md)).

```sh
python3 -m qsb2 legacy new lock.json --level 124
python3 -m qsb2 legacy fundtx lock.json --input TXID:VOUT --input-sats S --value V --change ADDRESS --fee F > fund.unsigned.hex
bitcoin-cli signrawtransactionwithwallet $(cat fund.unsigned.hex)          # save the signed hex as fund.hex
python3 -m qsb2 legacy spend lock.json --funding fund.hex --to ADDRESS --fee F
```

The spend is checked by the model and by Bitcoin Core's consensus library before it is written to
`lock.spend.hex`. The nonce is the sequence number and the locktime; the spend has one output.

**Without a node.** An ordinary wallet cannot pay a bare script, so the funding can come from a key of an ordinary
P2WPKH output that the signer holds: fund that address from any wallet, then sign the funding here.

```sh
python3 -m qsb2 legacy fundtx lock.json --input TXID:VOUT --input-sats S --value V --change ADDRESS --fee F \
    --key key.json --prev prev.hex > fund.hex           # key.json: {"network", "key"}, mode 600; prev.hex: the paying transaction
```

`--prev` checks that the output pays this key exactly S sats and runs the consensus library on the signed input.
