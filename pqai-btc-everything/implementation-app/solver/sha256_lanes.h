// SHA-256 compressions for the search kernels: one at a time, and four independent ones side by side.
//
// With the SHA-256 instructions of 64-bit ARM, or of x86-64 (SHA-NI), a compression is a chain of sixteen steps,
// each waiting for the one before; a core runs several such chains at once, so the functions named _x4 advance
// four states together. Elsewhere the same functions are plain C++.
//
// The two instruction sets differ in how they hold a state and in what one instruction does, and in nothing the
// functions here need to know: each gives a vector of four words, a state as two such vectors, four rounds on a
// state from four schedule words with their constants added, and the next four schedule words from the last
// sixteen. The functions are written once on those.
#ifndef PQSB_SHA256_LANES_H
#define PQSB_SHA256_LANES_H

#include <cstdint>
#include <cstring>

// PQSB_PLAIN_SHA leaves the instructions out where they exist, so that the plain C++ can be tested there.
// PQSB_SHA_NI_EMULATED, on x86-64: the code for SHA-NI with its three instructions in plain C++
// (sha_ni_emulated.h), so that it can be tested on a CPU without them.
#if defined(PQSB_PLAIN_SHA)
#elif defined(__aarch64__) && (defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_CRYPTO))
#include <arm_neon.h>
#define FK_ARM_SHA 1
#define FK_LANES 1
#elif defined(__x86_64__) && ((defined(__SHA__) && defined(__SSE4_1__)) || defined(PQSB_SHA_NI_EMULATED))
#include <immintrin.h>
#ifdef PQSB_SHA_NI_EMULATED
#include "sha_ni_emulated.h"
#endif
#define FK_X86_SHA 1
#define FK_LANES 1
#endif

namespace pqsb {


inline const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
inline const uint32_t IV[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
inline uint32_t load_be(const uint8_t* p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

// The whole schedule of a block with the round constants added: kw[i] = K[i] + W[i].
inline void make_kw(const uint32_t w16[16], uint32_t kw[64]) {
    uint32_t w[64];
    memcpy(w, w16, 64);
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    for (int i = 0; i < 64; i++) kw[i] = w[i] + K256[i];
}

// Rounds `from` .. `to` - 1 of a block on the working variables v, from the block's schedule. Plain C++.
inline void rounds(uint32_t v[8], const uint32_t* kw, int from, int to) {
    uint32_t a = v[0], b = v[1], c = v[2], d = v[3], e = v[4], f = v[5], g = v[6], h = v[7];
    for (int i = from; i < to; i++) {
        uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + kw[i];
        uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    v[0] = a; v[1] = b; v[2] = c; v[3] = d; v[4] = e; v[5] = f; v[6] = g; v[7] = h;
}

#define FK_INLINE __attribute__((always_inline)) inline

#ifdef FK_ARM_SHA
// A state is (a b c d) and (e f g h). One instruction advances each half by four rounds.
typedef uint32x4_t vec;
FK_INLINE vec vload(const uint32_t* p) { return vld1q_u32(p); }
FK_INLINE vec vadd(vec x, vec y) { return vaddq_u32(x, y); }
FK_INLINE vec vset(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) { const uint32_t w[4] = {w0, w1, w2, w3}; return vld1q_u32(w); }
FK_INLINE void state_in(const uint32_t* s, vec& a, vec& e) { a = vld1q_u32(s); e = vld1q_u32(s + 4); }
FK_INLINE void state_out(uint32_t* s, vec a, vec e) { vst1q_u32(s, a); vst1q_u32(s + 4, e); }
FK_INLINE void rounds4(vec& a, vec& e, vec wk) { const vec t = a; a = vsha256hq_u32(a, e, wk); e = vsha256h2q_u32(e, t, wk); }
FK_INLINE vec schedule(vec m0, vec m1, vec m2, vec m3) { return vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3); }
#endif

#ifdef FK_X86_SHA
// A state is (f e b a) and (h g d c), the first word in the lowest lane: the order SHA256RNDS2 takes. One
// instruction is two rounds: it takes the half with c d g h, the half with a b e f and two schedule words, and
// gives the new a b e f; the old a b e f is the new c d g h. So four rounds are two of them, the halves changing
// places twice.
typedef __m128i vec;
#ifdef PQSB_SHA_NI_EMULATED
#define FK_RNDS2 emulated_sha256rnds2
#define FK_MSG1 emulated_sha256msg1
#define FK_MSG2 emulated_sha256msg2
#else
#define FK_RNDS2 _mm_sha256rnds2_epu32
#define FK_MSG1 _mm_sha256msg1_epu32
#define FK_MSG2 _mm_sha256msg2_epu32
#endif
FK_INLINE vec vload(const uint32_t* p) { return _mm_loadu_si128((const __m128i*)p); }
FK_INLINE vec vadd(vec x, vec y) { return _mm_add_epi32(x, y); }
FK_INLINE vec vset(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) { return _mm_set_epi32((int)w3, (int)w2, (int)w1, (int)w0); }
FK_INLINE void state_in(const uint32_t* s, vec& a, vec& e) {
    const vec abcd = _mm_shuffle_epi32(vload(s), 0xB1), efgh = _mm_shuffle_epi32(vload(s + 4), 0x1B);    // b a d c, h g f e
    a = _mm_alignr_epi8(abcd, efgh, 8);                     // f e b a
    e = _mm_blend_epi16(efgh, abcd, 0xF0);                  // h g d c
}
FK_INLINE void state_out(uint32_t* s, vec a, vec e) {
    const vec abef = _mm_shuffle_epi32(a, 0x1B), cdgh = _mm_shuffle_epi32(e, 0xB1);                      // a b e f, g h c d
    _mm_storeu_si128((__m128i*)s, _mm_blend_epi16(abef, cdgh, 0xF0));                                    // a b c d
    _mm_storeu_si128((__m128i*)(s + 4), _mm_alignr_epi8(cdgh, abef, 8));                                 // e f g h
}
FK_INLINE void rounds4(vec& a, vec& e, vec wk) {
    e = FK_RNDS2(e, a, wk);
    a = FK_RNDS2(a, e, _mm_shuffle_epi32(wk, 0x0E));
}
FK_INLINE vec schedule(vec m0, vec m1, vec m2, vec m3) {
    return FK_MSG2(_mm_add_epi32(FK_MSG1(m0, m1), _mm_alignr_epi8(m3, m2, 4)), m3);
}
#endif

#ifdef FK_LANES
// One compression from a block's schedule: only the rounds.
inline void compress_kw(uint32_t s[8], const uint32_t* kw) {
    vec a, e;
    state_in(s, a, e);
    const vec a0 = a, e0 = e;
    for (int i = 0; i < 16; i++) rounds4(a, e, vload(kw + 4 * i));
    state_out(s, vadd(a, a0), vadd(e, e0));
}

// One compression of a block of 16 big-endian words.
inline void compress(uint32_t s[8], const uint32_t* w) {
    vec a, e;
    state_in(s, a, e);
    const vec a0 = a, e0 = e;
    vec m[4] = {vload(w), vload(w + 4), vload(w + 8), vload(w + 12)};
    for (int i = 0; i < 16; i++) {
        rounds4(a, e, vadd(m[i & 3], vload(K256 + 4 * i)));
        if (i < 12) m[i & 3] = schedule(m[i & 3], m[(i + 1) & 3], m[(i + 2) & 3], m[(i + 3) & 3]);
    }
    state_out(s, vadd(a, a0), vadd(e, e0));
}

// Four hashes side by side. One hash is a chain in which every step waits for the one before, and a core has room
// for several such chains at once, so four states advance in about the time of one. The states are named
// variables so that they stay in registers.
#define FK_STEP(L) rounds4(a##L, e##L, vload(p##L + 4 * q));

// n compressions of each of four states: state i takes the schedules at kw[i], kw[i] + 64, ...
inline void compress_kw_x4(uint32_t (*s)[8], const uint32_t* const kw[4], uint32_t n) {
    vec a0, e0, a1, e1, a2, e2, a3, e3;
    state_in(s[0], a0, e0); state_in(s[1], a1, e1); state_in(s[2], a2, e2); state_in(s[3], a3, e3);
    const uint32_t *p0 = kw[0], *p1 = kw[1], *p2 = kw[2], *p3 = kw[3];
    for (; n; n--, p0 += 64, p1 += 64, p2 += 64, p3 += 64) {
        const vec A0 = a0, E0 = e0, A1 = a1, E1 = e1, A2 = a2, E2 = e2, A3 = a3, E3 = e3;
        for (int q = 0; q < 16; q++) { FK_STEP(0) FK_STEP(1) FK_STEP(2) FK_STEP(3) }
        a0 = vadd(a0, A0); e0 = vadd(e0, E0); a1 = vadd(a1, A1); e1 = vadd(e1, E1);
        a2 = vadd(a2, A2); e2 = vadd(e2, E2); a3 = vadd(a3, A3); e3 = vadd(e3, E3);
    }
    state_out(s[0], a0, e0); state_out(s[1], a1, e1); state_out(s[2], a2, e2); state_out(s[3], a3, e3);
}

#define FK_QUAD(L, w0, w1, w2, w3)                                                    \
    {                                                                                 \
        if (go) rounds4(a##L, e##L, vadd(m##L[w0], kq));                              \
        if (more) m##L[w0] = schedule(m##L[w0], m##L[w1], m##L[w2], m##L[w3]);        \
    }
#define FK_QUAD4(q, w0, w1, w2, w3)                                                   \
    {                                                                                 \
        const vec kq = vload(K256 + 16 * r + 4 * (q));                                \
        const bool go = 4 * r + (q) >= skip;                                          \
        FK_QUAD(0, w0, w1, w2, w3) FK_QUAD(1, w0, w1, w2, w3) FK_QUAD(2, w0, w1, w2, w3) FK_QUAD(3, w0, w1, w2, w3) \
    }
#define FK_BLOCKS(w)                                                                              \
    vec m0[4] = {vload(w[0]), vload(w[0] + 4), vload(w[0] + 8), vload(w[0] + 12)};                \
    vec m1[4] = {vload(w[1]), vload(w[1] + 4), vload(w[1] + 8), vload(w[1] + 12)};                \
    vec m2[4] = {vload(w[2]), vload(w[2] + 4), vload(w[2] + 8), vload(w[2] + 12)};                \
    vec m3[4] = {vload(w[3]), vload(w[3] + 4), vload(w[3] + 8), vload(w[3] + 12)};
#define FK_SIXTEEN_QUADS                                                                          \
    for (int r = 0; r < 4; r++) {                                                                 \
        const bool more = r < 3;                                                                  \
        FK_QUAD4(0, 0, 1, 2, 3) FK_QUAD4(1, 1, 2, 3, 0) FK_QUAD4(2, 2, 3, 0, 1) FK_QUAD4(3, 3, 0, 1, 2) \
    }

// One compression of each of four states, state i with the block of 16 big-endian words at w[i].
inline void compress_x4(uint32_t (*s)[8], const uint32_t* const w[4]) {
    FK_BLOCKS(w)
    vec a0, e0, a1, e1, a2, e2, a3, e3;
    state_in(s[0], a0, e0); state_in(s[1], a1, e1); state_in(s[2], a2, e2); state_in(s[3], a3, e3);
    const vec A0 = a0, E0 = e0, A1 = a1, E1 = e1, A2 = a2, E2 = e2, A3 = a3, E3 = e3;
    const int skip = 0;
    FK_SIXTEEN_QUADS
    state_out(s[0], vadd(a0, A0), vadd(e0, E0)); state_out(s[1], vadd(a1, A1), vadd(e1, E1));
    state_out(s[2], vadd(a2, A2), vadd(e2, E2)); state_out(s[3], vadd(a3, A3), vadd(e3, E3));
}

// One compression of four blocks from one state, when the blocks agree in their first 4 * skip words: the
// rounds of those words are the same for the four and are not done again. working: the working variables after
// those 4 * skip rounds (rounds()). out[i]: the state after block w[i].
inline void compress_x4_from(const uint32_t state[8], const uint32_t working[8], int skip, const uint32_t* const w[4],
                             uint32_t (*out)[8]) {
    FK_BLOCKS(w)
    vec A, E, a0, e0;
    state_in(state, A, E);
    state_in(working, a0, e0);
    vec a1 = a0, e1 = e0, a2 = a0, e2 = e0, a3 = a0, e3 = e0;
    FK_SIXTEEN_QUADS
    state_out(out[0], vadd(a0, A), vadd(e0, E)); state_out(out[1], vadd(a1, A), vadd(e1, E));
    state_out(out[2], vadd(a2, A), vadd(e2, E)); state_out(out[3], vadd(a3, A), vadd(e3, E));
}

// SHA-256 of each of four digests, given and returned as eight words.
inline void hash_digests_x4(const uint32_t (*in)[8], uint32_t (*out)[8]) {
    const vec pad = vset(0x80000000u, 0, 0, 0), bits = vset(0, 0, 0, 256);
    vec A, E;
    state_in(IV, A, E);
    vec m0[4] = {vload(in[0]), vload(in[0] + 4), pad, bits}, m1[4] = {vload(in[1]), vload(in[1] + 4), pad, bits};
    vec m2[4] = {vload(in[2]), vload(in[2] + 4), pad, bits}, m3[4] = {vload(in[3]), vload(in[3] + 4), pad, bits};
    vec a0 = A, e0 = E, a1 = A, e1 = E, a2 = A, e2 = E, a3 = A, e3 = E;
    const int skip = 0;
    FK_SIXTEEN_QUADS
    state_out(out[0], vadd(a0, A), vadd(e0, E)); state_out(out[1], vadd(a1, A), vadd(e1, E));
    state_out(out[2], vadd(a2, A), vadd(e2, E)); state_out(out[3], vadd(a3, A), vadd(e3, E));
}
#else
inline void compress_kw(uint32_t s[8], const uint32_t* kw) {
    uint32_t v[8];
    memcpy(v, s, 32);
    rounds(v, kw, 0, 64);
    for (int i = 0; i < 8; i++) s[i] += v[i];
}

inline void compress(uint32_t s[8], const uint32_t* w) {
    uint32_t kw[64];
    make_kw(w, kw);
    compress_kw(s, kw);
}

inline void compress_kw_x4(uint32_t (*s)[8], const uint32_t* const kw[4], uint32_t n) {
    for (int i = 0; i < 4; i++)
        for (uint32_t b = 0; b < n; b++) compress_kw(s[i], kw[i] + 64 * b);
}

inline void compress_x4(uint32_t (*s)[8], const uint32_t* const w[4]) {
    for (int i = 0; i < 4; i++) compress(s[i], w[i]);
}

inline void compress_x4_from(const uint32_t state[8], const uint32_t working[8], int skip, const uint32_t* const w[4],
                             uint32_t (*out)[8]) {
    for (int l = 0; l < 4; l++) {
        uint32_t kw[64];
        make_kw(w[l], kw);
        memcpy(out[l], working, 32);
        rounds(out[l], kw, 4 * skip, 64);
        for (int i = 0; i < 8; i++) out[l][i] += state[i];
    }
}

inline void hash_digests_x4(const uint32_t (*in)[8], uint32_t (*out)[8]) {
    for (int i = 0; i < 4; i++) {
        uint32_t w[16] = {};
        memcpy(w, in[i], 32);
        w[8] = 0x80000000u;
        w[15] = 256;
        memcpy(out[i], IV, 32);
        compress(out[i], w);
    }
}
#endif


}  // namespace pqsb

#endif
