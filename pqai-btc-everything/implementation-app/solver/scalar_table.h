// Numbers modulo the group order, and the lookup that decides whether a digest passes a component.
//
// The lookup is that of qsb2/legacy.py (_lookup): a number x passes when a key next to it in the component's
// sorted table of signed scalars lies at a distance between a and L from it, modulo n.
#ifndef PQSB_SCALAR_TABLE_H
#define PQSB_SCALAR_TABLE_H

#include <cstdint>
#include <vector>

namespace pqsb {

// ---- numbers modulo the group order n, four 64-bit limbs, the least significant first
struct U256 { uint64_t w[4]; };
const U256 ORDER = {{0xBFD25E8CD0364141ull, 0xBAAEDCE6AF48A03Bull, 0xFFFFFFFFFFFFFFFEull, 0xFFFFFFFFFFFFFFFFull}};

inline bool less(const U256& a, const U256& b) {
    for (int i = 3; i >= 0; i--) if (a.w[i] != b.w[i]) return a.w[i] < b.w[i];
    return false;
}
inline uint64_t add(U256& r, const U256& a, const U256& b) {      // returns the carry out
    unsigned __int128 c = 0;
    for (int i = 0; i < 4; i++) { c += (unsigned __int128)a.w[i] + b.w[i]; r.w[i] = (uint64_t)c; c >>= 64; }
    return (uint64_t)c;
}
inline uint64_t sub(U256& r, const U256& a, const U256& b) {      // returns the borrow out
    unsigned __int128 br = 0;
    for (int i = 0; i < 4; i++) {
        unsigned __int128 d = (unsigned __int128)a.w[i] - b.w[i] - br;
        r.w[i] = (uint64_t)d; br = (d >> 64) & 1;
    }
    return (uint64_t)br;
}
inline U256 sub_mod(const U256& a, const U256& b) {                // a - b mod n, for a, b below n
    U256 r;
    if (sub(r, a, b)) add(r, r, ORDER);
    return r;
}
inline U256 add_mod(const U256& a, const U256& b) {                // a + b mod n, for a, b below n
    U256 r, t;
    uint64_t carry = add(r, a, b);
    if (carry || !less(r, ORDER)) { sub(t, r, ORDER); return t; }
    return r;
}
inline U256 half_mod(const U256& a) {                              // a / 2 mod n, for a below n
    U256 r = a;
    uint64_t top = 0;
    if (a.w[0] & 1) top = add(r, a, ORDER);
    for (int i = 0; i < 4; i++) r.w[i] = (r.w[i] >> 1) | ((i < 3 ? r.w[i + 1] : top) << 63);
    return r;
}
inline U256 from_be(const uint8_t* p) {
    U256 r;
    for (int i = 0; i < 4; i++) {
        uint64_t v = 0;
        for (int j = 0; j < 8; j++) v = v << 8 | p[8 * (3 - i) + j];
        r.w[i] = v;
    }
    return r;
}
inline U256 reduced(const U256& a) {                               // a mod n, for a below 2^256
    U256 r;
    if (less(a, ORDER)) return a;
    sub(r, a, ORDER);
    return r;
}

struct Table {
    std::vector<U256> keys;       // the signed scalars of a component, ascending
    std::vector<uint32_t> ids;    // the id of each, as in a job file: 2 j, or 2 j + 1 for the negative
    U256 a, L;

    // count keys of 32 big-endian bytes, ascending, each with its id, and the bounds as 32 big-endian bytes.
    void set(const uint8_t* key_bytes, const uint32_t* key_ids, uint32_t count, const uint8_t* a_bytes, const uint8_t* L_bytes) {
        keys.resize(count);
        for (uint32_t i = 0; i < count; i++) keys[i] = from_be(key_bytes + 32 * i);
        ids.assign(key_ids, key_ids + count);
        a = from_be(a_bytes);
        L = from_be(L_bytes);
    }
};

inline int test_table(const Table& tb, const U256& x) {              // the id of the scalar that passes, or -1
    if (tb.keys.empty()) return -1;                                   // a component the kernel does not serve
    size_t lo = 0, hi = tb.keys.size();
    while (lo < hi) { size_t mid = (lo + hi) / 2; if (less(tb.keys[mid], x)) lo = mid + 1; else hi = mid; }
    size_t count = tb.keys.size(), tries[2] = {lo ? lo - 1 : count - 1, lo < count ? lo : 0};
    for (size_t k : tries) {
        U256 u = sub_mod(tb.keys[k], x), v;
        sub(v, ORDER, u);
        const U256& d = less(u, v) ? u : v;
        if (!less(d, tb.a) && !less(tb.L, d)) return (int)tb.ids[k];
    }
    return -1;
}

// A cheap test to run before a lookup. `near` is a set of 2^16 bits; this marks the leading 16 bits of every
// number within `reach` of `centre` modulo n, and one more value on each side, which covers a digest of n or
// above that is tested before it is reduced. With a reach of 2^248 or more every value is marked.
inline void mark_near(std::vector<uint8_t>& near, const U256& centre, const U256& reach) {
    if (reach.w[3] >> 56) { near.assign(near.size(), 0xff); return; }
    uint32_t lo = (uint32_t)(sub_mod(centre, reach).w[3] >> 48), hi = (uint32_t)(add_mod(centre, reach).w[3] >> 48);
    for (uint32_t v = (lo - 1) & 0xffff;; v = (v + 1) & 0xffff) {
        near[v >> 3] |= (uint8_t)(1 << (v & 7));
        if (v == ((hi + 1) & 0xffff)) break;
    }
}

}  // namespace pqsb

#endif
