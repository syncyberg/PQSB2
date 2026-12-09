# The search kernels on x86-64 with the SHA extensions

`solver/sha256_lanes.h`. The kernels of `docs/opt-legacy-cpu.md` hashed four states side by side on the SHA-256
instructions of 64-bit ARM and were plain C++ everywhere else. The lane functions are now written once on the few
operations an instruction set gives (a vector of four words, a state as two of them, four rounds, the next four
schedule words), with those operations for 64-bit ARM and for the SHA extensions of x86-64. `solver/build.sh` builds
the kernels with `-msha -msse4.1` where it finds the extensions on the CPU, as it does for `search_shani_cpu`.
`docs/opt-legacy-cpu.md` and `docs/opt-legacy-nonce-kernel.md` say that `--kernels` is for 64-bit ARM: that is still what
is measured.

## Checked

* 64-bit ARM is as fast as before [measured]: on an Apple M4 Pro VM, five runs in turn of the kernels with the header
  before and after, 108.9 M and 109.0 M nonce tries a second, 18.9 M and 18.9 M subsets a second with their states
  computed, 202.9 M and 203.6 M on kept states.
* The code for the extensions computes the right hashes: `lib<name>_emulated` is that code with its three SHA
  instructions in plain C++ as the Intel manual defines them (`solver/sha_ni_emulated.h`), built on x86-64 with
  `QSB_SHA_NI_EMULATED=1` to load it. `tests/legacy_nonce.py` and `tests/legacy_fused.py` pass on it, run as x86-64
  code under Rosetta 2 on Apple silicon.
* The build with the real instructions compiles, and holds them (`sha256rnds2`, `sha256msg1`, `sha256msg2`).

## Not measured, not run

No x86-64 CPU with the SHA extensions was at hand (Rosetta 2 does not have them): the build with the real
instructions never ran, and nothing is known of its speed. The solver's own CPU builds have 16-lane AVX-512 code for
the nonce search on such machines (`docs/opt-cpu.md`), which four lanes of SHA extensions may or may not beat; the
subset kernel's gain is in the blocks it does not hash, and should carry over [estimate].

## To measure

On an x86-64 machine with the extensions: `sh solver/build.sh`, the two test files above without the emulation, then
`python3 tests/legacy_bench.py`.
