# A second order of nonces for a legacy spend

`--kernels --nonce-order locktime` on `legacy spend` and `legacy demo`; `order='locktime'` in `legacy_fused.search` and
`legacy_nonce.search`. **It changes what the signer publishes**: the spend is as valid, with another nonce than every
other search here finds. It is off unless asked for, and then nothing else changes: the rule for the subsets is the
same, and `tests/legacy_locktime.py` compares the search with that rule written out in Python.

## The order

A nonce is a sequence number and a locktime. Every other search takes the sequence numbers in ascending order at one
locktime, then the next locktime. This order takes the locktimes in ascending order at sequence number 0, 2^30 of
them from 500,000,000, then at sequence number 1. Every locktime tried is a time before 2020, so the transaction is
final in any block, as it is with the one locktime the other order uses.

The locktime lies later in the two preimages than the sequence number: at level 124 in the last 64-byte block of
both. A try hashes about four blocks instead of six.

## Rates [measured]

Nonce tries a second on every core, runs in turn of 2^28 tries, before this code was moved here
(github.com/syncyberg/PQSB, branches `speedup-legacy-locktime-nonce` and `ag/aliyun-legacy-three-points`).

| machine | level | solver | kernel, by sequence | kernel, by locktime | by locktime / by sequence |
|---|---|---|---|---|---|
| Apple M4 Pro, a macOS VM, medians of 8 | 124 | 73.9 M | 99.1 M | 138.1 M | 1.39 |
| | 132 | 88.2 M | 115.5 M | 142.4 M | 1.23 |
| | 140 | 79.8 M | 111.3 M | 136.1 M | 1.22 |
| Arm Neoverse N2, 16 cores, medians of 5 | 124 | 51.6 M | 135.5 M | 158.3 M | 1.17 |
| | 132 | 58.4 M | 147.0 M | 163.8 M | 1.11 |
| | 140 | 59.6 M | 148.4 M | 160.9 M | 1.08 |

## Whole searches [measured]

The two orders find different nonces, so one spend may need more of them in one order and fewer in the other: a
paired run shows the order's gain only over many spends.

* Level 124, 24 spends, Neoverse N2: 1.04 times as fast from nothing (the paired bootstrap interval is 0.81 to 1.32),
  1.05 on the checkpoint with the level-140 kernels.
* Level 124, 24 spends, Apple VM: 171.1 s by locktime against 165.2 s by sequence; the spends needed 69 nonces in
  this order and 58 in the other.
* Level 132, 6 spends, Neoverse N2, each stopped after 90 s: 4 of 6 finished by locktime, 2 of 6 by sequence. Too few
  to say more.

No run shows a gain in whole searches beyond chance. From the rates and the nonce's share of a search, the order
should give 1.05 to 1.2 times [estimate]. Whether that is worth publishing another nonce is for the signer to decide.
