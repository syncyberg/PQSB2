// The three SHA-256 instructions of x86-64 (SHA-NI) in plain C++, as the Intel manual defines them: for testing the
// code written for them (sha256_lanes.h, PQSB_SHA_NI_EMULATED) on a CPU that does not have them. Lanes are numbered
// from the lowest 32 bits of the register.
#ifndef PQSB_SHA_NI_EMULATED_H
#define PQSB_SHA_NI_EMULATED_H

#include <emmintrin.h>
#include <cstdint>

namespace pqsb {

inline uint32_t ni_rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

// SHA256RNDS2. cdgh: lanes h g d c. abef: lanes f e b a. wk: two schedule words with their constants in lanes 0
// and 1. Two rounds; returns the new f e b a (the new h g d c is the old abef).
inline __m128i emulated_sha256rnds2(__m128i cdgh, __m128i abef, __m128i wk) {
    uint32_t x[4], y[4], k[4];
    _mm_storeu_si128((__m128i*)x, cdgh); _mm_storeu_si128((__m128i*)y, abef); _mm_storeu_si128((__m128i*)k, wk);
    uint32_t a = y[3], b = y[2], e = y[1], f = y[0], c = x[3], d = x[2], g = x[1], h = x[0];
    for (int i = 0; i < 2; i++) {
        const uint32_t t1 = h + (ni_rotr(e, 6) ^ ni_rotr(e, 11) ^ ni_rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i];
        const uint32_t t2 = (ni_rotr(a, 2) ^ ni_rotr(a, 13) ^ ni_rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    const uint32_t out[4] = {f, e, b, a};
    return _mm_loadu_si128((const __m128i*)out);
}

// SHA256MSG1. w: W0 .. W3 in lanes 0 .. 3. next: W4 in lane 0. Returns W_i + s0(W_i+1) for i = 0 .. 3.
inline __m128i emulated_sha256msg1(__m128i w, __m128i next) {
    uint32_t x[5], y[4];
    _mm_storeu_si128((__m128i*)x, w); _mm_storeu_si128((__m128i*)y, next);
    x[4] = y[0];
    uint32_t out[4];
    for (int i = 0; i < 4; i++) out[i] = x[i] + (ni_rotr(x[i + 1], 7) ^ ni_rotr(x[i + 1], 18) ^ (x[i + 1] >> 3));
    return _mm_loadu_si128((const __m128i*)out);
}

// SHA256MSG2. sum: what SHA256MSG1 returned with W9 .. W12 added, in lanes 0 .. 3. last: W14 and W15 in lanes 2
// and 3. Returns W16 .. W19: each needs s1 of the word two before it, and the last two of those are made here.
inline __m128i emulated_sha256msg2(__m128i sum, __m128i last) {
    uint32_t x[4], y[4], w[6];
    _mm_storeu_si128((__m128i*)x, sum); _mm_storeu_si128((__m128i*)y, last);
    w[0] = y[2]; w[1] = y[3];
    for (int i = 0; i < 4; i++) w[i + 2] = x[i] + (ni_rotr(w[i], 17) ^ ni_rotr(w[i], 19) ^ (w[i] >> 10));
    return _mm_loadu_si128((const __m128i*)(w + 2));
}

}  // namespace pqsb

#endif
