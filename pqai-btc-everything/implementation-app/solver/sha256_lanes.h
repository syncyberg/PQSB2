// SHA-256 compressions for the search kernels: one at a time, and four independent ones side by side.
//
// With the SHA-256 instructions of 64-bit ARM a compression is a chain of sixteen steps, each waiting for the one
// before; a core runs several such chains at once, so the functions named _x4 advance four states together.
// Elsewhere the same functions are plain C++.
#ifndef PQSB_SHA256_LANES_H
#define PQSB_SHA256_LANES_H

#include <cstdint>
#include <cstring>

// PQSB_PLAIN_SHA leaves the instructions out where they exist, so that the plain C++ can be tested there.
#if defined(__aarch64__) && (defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_CRYPTO)) && !defined(PQSB_PLAIN_SHA)
#include <arm_neon.h>
#define FK_ARM_SHA 1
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

#ifdef FK_ARM_SHA
// One compression from a block's schedule: only the rounds.
inline void compress_kw(uint32_t s[8], const uint32_t* kw) {
    uint32x4_t abcd = vld1q_u32(s), efgh = vld1q_u32(s + 4);
    const uint32x4_t a0 = abcd, e0 = efgh;
    for (int i = 0; i < 16; i++) {
        uint32x4_t wk = vld1q_u32(kw + 4 * i), before = abcd;
        abcd = vsha256hq_u32(abcd, efgh, wk);
        efgh = vsha256h2q_u32(efgh, before, wk);
    }
    vst1q_u32(s, vaddq_u32(abcd, a0));
    vst1q_u32(s + 4, vaddq_u32(efgh, e0));
}

// One compression of a block of 16 big-endian words.
inline void compress(uint32_t s[8], const uint32_t* w) {
    uint32x4_t abcd = vld1q_u32(s), efgh = vld1q_u32(s + 4);
    const uint32x4_t a0 = abcd, e0 = efgh;
    uint32x4_t m[4] = {vld1q_u32(w), vld1q_u32(w + 4), vld1q_u32(w + 8), vld1q_u32(w + 12)};
    for (int i = 0; i < 16; i++) {
        uint32x4_t wk = vaddq_u32(m[i & 3], vld1q_u32(K256 + 4 * i)), before = abcd;
        abcd = vsha256hq_u32(abcd, efgh, wk);
        efgh = vsha256h2q_u32(efgh, before, wk);
        if (i < 12) m[i & 3] = vsha256su1q_u32(vsha256su0q_u32(m[i & 3], m[(i + 1) & 3]), m[(i + 2) & 3], m[(i + 3) & 3]);
    }
    vst1q_u32(s, vaddq_u32(abcd, a0));
    vst1q_u32(s + 4, vaddq_u32(efgh, e0));
}

// Four hashes side by side. One hash is a chain in which every step waits for the one before, and a core has room
// for several such chains at once, so four states advance in about the time of one. The states are named
// variables so that they stay in registers.
#define FK_STEP(L)                                                    \
    {                                                                 \
        const uint32x4_t wk = vld1q_u32(p##L + 4 * q), t = a##L;      \
        a##L = vsha256hq_u32(a##L, e##L, wk);                         \
        e##L = vsha256h2q_u32(e##L, t, wk);                           \
    }

// n compressions of each of four states: state i takes the schedules at kw[i], kw[i] + 64, ...
inline void compress_kw_x4(uint32_t (*s)[8], const uint32_t* const kw[4], uint32_t n) {
    uint32x4_t a0 = vld1q_u32(s[0]), e0 = vld1q_u32(s[0] + 4), a1 = vld1q_u32(s[1]), e1 = vld1q_u32(s[1] + 4);
    uint32x4_t a2 = vld1q_u32(s[2]), e2 = vld1q_u32(s[2] + 4), a3 = vld1q_u32(s[3]), e3 = vld1q_u32(s[3] + 4);
    const uint32_t *p0 = kw[0], *p1 = kw[1], *p2 = kw[2], *p3 = kw[3];
    for (; n; n--, p0 += 64, p1 += 64, p2 += 64, p3 += 64) {
        const uint32x4_t A0 = a0, E0 = e0, A1 = a1, E1 = e1, A2 = a2, E2 = e2, A3 = a3, E3 = e3;
        for (int q = 0; q < 16; q++) { FK_STEP(0) FK_STEP(1) FK_STEP(2) FK_STEP(3) }
        a0 = vaddq_u32(a0, A0); e0 = vaddq_u32(e0, E0); a1 = vaddq_u32(a1, A1); e1 = vaddq_u32(e1, E1);
        a2 = vaddq_u32(a2, A2); e2 = vaddq_u32(e2, E2); a3 = vaddq_u32(a3, A3); e3 = vaddq_u32(e3, E3);
    }
    vst1q_u32(s[0], a0); vst1q_u32(s[0] + 4, e0); vst1q_u32(s[1], a1); vst1q_u32(s[1] + 4, e1);
    vst1q_u32(s[2], a2); vst1q_u32(s[2] + 4, e2); vst1q_u32(s[3], a3); vst1q_u32(s[3] + 4, e3);
}

#define FK_QUAD(L, w0, w1, w2, w3)                                                    \
    {                                                                                 \
        if (go) {                                                                     \
            const uint32x4_t wk = vaddq_u32(m##L[w0], kq), t = a##L;                  \
            a##L = vsha256hq_u32(a##L, e##L, wk);                                     \
            e##L = vsha256h2q_u32(e##L, t, wk);                                       \
        }                                                                             \
        if (more) m##L[w0] = vsha256su1q_u32(vsha256su0q_u32(m##L[w0], m##L[w1]), m##L[w2], m##L[w3]); \
    }
#define FK_QUAD4(q, w0, w1, w2, w3)                                                   \
    {                                                                                 \
        const uint32x4_t kq = vld1q_u32(K256 + 16 * r + 4 * (q));                     \
        const bool go = 4 * r + (q) >= skip;                                          \
        FK_QUAD(0, w0, w1, w2, w3) FK_QUAD(1, w0, w1, w2, w3) FK_QUAD(2, w0, w1, w2, w3) FK_QUAD(3, w0, w1, w2, w3) \
    }

// One compression of each of four states, state i with the block of 16 big-endian words at w[i].
inline void compress_x4(uint32_t (*s)[8], const uint32_t* const w[4]) {
    uint32x4_t m0[4] = {vld1q_u32(w[0]), vld1q_u32(w[0] + 4), vld1q_u32(w[0] + 8), vld1q_u32(w[0] + 12)};
    uint32x4_t m1[4] = {vld1q_u32(w[1]), vld1q_u32(w[1] + 4), vld1q_u32(w[1] + 8), vld1q_u32(w[1] + 12)};
    uint32x4_t m2[4] = {vld1q_u32(w[2]), vld1q_u32(w[2] + 4), vld1q_u32(w[2] + 8), vld1q_u32(w[2] + 12)};
    uint32x4_t m3[4] = {vld1q_u32(w[3]), vld1q_u32(w[3] + 4), vld1q_u32(w[3] + 8), vld1q_u32(w[3] + 12)};
    uint32x4_t a0 = vld1q_u32(s[0]), e0 = vld1q_u32(s[0] + 4), a1 = vld1q_u32(s[1]), e1 = vld1q_u32(s[1] + 4);
    uint32x4_t a2 = vld1q_u32(s[2]), e2 = vld1q_u32(s[2] + 4), a3 = vld1q_u32(s[3]), e3 = vld1q_u32(s[3] + 4);
    const uint32x4_t A0 = a0, E0 = e0, A1 = a1, E1 = e1, A2 = a2, E2 = e2, A3 = a3, E3 = e3;
    const int skip = 0;
    for (int r = 0; r < 4; r++) {
        const bool more = r < 3;
        FK_QUAD4(0, 0, 1, 2, 3) FK_QUAD4(1, 1, 2, 3, 0) FK_QUAD4(2, 2, 3, 0, 1) FK_QUAD4(3, 3, 0, 1, 2)
    }
    vst1q_u32(s[0], vaddq_u32(a0, A0)); vst1q_u32(s[0] + 4, vaddq_u32(e0, E0));
    vst1q_u32(s[1], vaddq_u32(a1, A1)); vst1q_u32(s[1] + 4, vaddq_u32(e1, E1));
    vst1q_u32(s[2], vaddq_u32(a2, A2)); vst1q_u32(s[2] + 4, vaddq_u32(e2, E2));
    vst1q_u32(s[3], vaddq_u32(a3, A3)); vst1q_u32(s[3] + 4, vaddq_u32(e3, E3));
}

// One compression of four blocks from one state, when the blocks agree in their first 4 * skip words: the
// rounds of those words are the same for the four and are not done again. working: the working variables after
// those 4 * skip rounds (rounds()). out[i]: the state after block w[i].
inline void compress_x4_from(const uint32_t state[8], const uint32_t working[8], int skip, const uint32_t* const w[4],
                             uint32_t (*out)[8]) {
    uint32x4_t m0[4] = {vld1q_u32(w[0]), vld1q_u32(w[0] + 4), vld1q_u32(w[0] + 8), vld1q_u32(w[0] + 12)};
    uint32x4_t m1[4] = {vld1q_u32(w[1]), vld1q_u32(w[1] + 4), vld1q_u32(w[1] + 8), vld1q_u32(w[1] + 12)};
    uint32x4_t m2[4] = {vld1q_u32(w[2]), vld1q_u32(w[2] + 4), vld1q_u32(w[2] + 8), vld1q_u32(w[2] + 12)};
    uint32x4_t m3[4] = {vld1q_u32(w[3]), vld1q_u32(w[3] + 4), vld1q_u32(w[3] + 8), vld1q_u32(w[3] + 12)};
    const uint32x4_t A = vld1q_u32(state), E = vld1q_u32(state + 4);
    uint32x4_t a0 = vld1q_u32(working), e0 = vld1q_u32(working + 4), a1 = a0, e1 = e0, a2 = a0, e2 = e0, a3 = a0, e3 = e0;
    for (int r = 0; r < 4; r++) {
        const bool more = r < 3;
        FK_QUAD4(0, 0, 1, 2, 3) FK_QUAD4(1, 1, 2, 3, 0) FK_QUAD4(2, 2, 3, 0, 1) FK_QUAD4(3, 3, 0, 1, 2)
    }
    vst1q_u32(out[0], vaddq_u32(a0, A)); vst1q_u32(out[0] + 4, vaddq_u32(e0, E));
    vst1q_u32(out[1], vaddq_u32(a1, A)); vst1q_u32(out[1] + 4, vaddq_u32(e1, E));
    vst1q_u32(out[2], vaddq_u32(a2, A)); vst1q_u32(out[2] + 4, vaddq_u32(e2, E));
    vst1q_u32(out[3], vaddq_u32(a3, A)); vst1q_u32(out[3] + 4, vaddq_u32(e3, E));
}

// SHA-256 of each of four digests, given and returned as eight words.
inline void hash_digests_x4(const uint32_t (*in)[8], uint32_t (*out)[8]) {
    const uint32x4_t pad = {0x80000000u, 0, 0, 0}, bits = {0, 0, 0, 256}, A = vld1q_u32(IV), E = vld1q_u32(IV + 4);
    uint32x4_t m0[4] = {vld1q_u32(in[0]), vld1q_u32(in[0] + 4), pad, bits}, m1[4] = {vld1q_u32(in[1]), vld1q_u32(in[1] + 4), pad, bits};
    uint32x4_t m2[4] = {vld1q_u32(in[2]), vld1q_u32(in[2] + 4), pad, bits}, m3[4] = {vld1q_u32(in[3]), vld1q_u32(in[3] + 4), pad, bits};
    uint32x4_t a0 = A, e0 = E, a1 = A, e1 = E, a2 = A, e2 = E, a3 = A, e3 = E;
    const int skip = 0;
    for (int r = 0; r < 4; r++) {
        const bool more = r < 3;
        FK_QUAD4(0, 0, 1, 2, 3) FK_QUAD4(1, 1, 2, 3, 0) FK_QUAD4(2, 2, 3, 0, 1) FK_QUAD4(3, 3, 0, 1, 2)
    }
    vst1q_u32(out[0], vaddq_u32(a0, A)); vst1q_u32(out[0] + 4, vaddq_u32(e0, E));
    vst1q_u32(out[1], vaddq_u32(a1, A)); vst1q_u32(out[1] + 4, vaddq_u32(e1, E));
    vst1q_u32(out[2], vaddq_u32(a2, A)); vst1q_u32(out[2] + 4, vaddq_u32(e2, E));
    vst1q_u32(out[3], vaddq_u32(a3, A)); vst1q_u32(out[3] + 4, vaddq_u32(e3, E));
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
