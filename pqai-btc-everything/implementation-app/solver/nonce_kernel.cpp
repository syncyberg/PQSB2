// The nonce search of the legacy lock with four components (component 0), four tries side by side.
//
// A try is one sequence number at a locktime. Component 0 compares two digests of the spending transaction: one
// over the whole script code, one over the code after the first separator. Both preimages end with the sequence
// number, the outputs, the locktime and the hash type, so everything before the block that holds the sequence
// number is hashed once, and a try hashes what is left of each preimage and then each digest again.
//
// The kernel reports every sequence number of a range that passes, in ascending order. That is the order in which
// the search on the solver (qsb2/legacy_four_solver.py, mode 7) takes its nonces, so a caller that takes them in
// turn uses the same nonces.
//
// The lookup is that of qsb2/legacy.py (_lookup): with x = 2 (z1 - z0) mod n, z1 the digest over the whole
// code, a key next to x in the sorted table passes when its distance from x lies between a and L.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "scalar_table.h"
#include "sha256_lanes.h"

namespace {

using namespace pqsb;

const uint64_t PIECE = 1 << 12;           // the tries a thread takes at a time

// One of the two digests, from the block with the sequence number on.
struct Digest {
    uint32_t state[8];                    // the hash state before that block
    uint32_t working[8];                  // that block's working variables after the rounds of its first 4 * skip
    int skip;                             // words, which lie before the number: the same for every try
    std::vector<uint32_t> words;          // the padded blocks from there on, 16 words each, the sequence number zero
    std::vector<uint32_t> kw;             // their schedules: used for the blocks without a byte of the number
    uint32_t blocks, varying;             // how many blocks, and how many of them hold a byte of the number
    uint32_t word[4], shift[4];           // where byte i of the number goes: the word and the shift within it

    void build(const uint8_t* prefix, uint32_t prefix_len, const uint8_t* rest, uint32_t rest_len) {
        const uint32_t cut = prefix_len / 64 * 64, at = prefix_len - cut;
        memcpy(state, IV, 32);
        for (uint32_t b = 0; b < cut / 64; b++) {
            uint32_t w[16];
            for (int i = 0; i < 16; i++) w[i] = load_be(prefix + 64 * b + 4 * i);
            compress(state, w);
        }
        std::vector<uint8_t> end(prefix + cut, prefix + prefix_len);
        end.insert(end.end(), 4, 0);
        end.insert(end.end(), rest, rest + rest_len);
        const uint64_t bits = 8 * ((uint64_t)prefix_len + 4 + rest_len);
        end.push_back(0x80);
        while (end.size() % 64 != 56) end.push_back(0);
        for (int i = 7; i >= 0; i--) end.push_back((uint8_t)(bits >> (8 * i)));
        blocks = (uint32_t)(end.size() / 64);
        varying = (at + 3) / 64 + 1;
        words.resize(16 * blocks);
        kw.resize(64 * blocks);
        for (uint32_t i = 0; i < 16 * blocks; i++) words[i] = load_be(end.data() + 4 * i);
        for (uint32_t b = 0; b < blocks; b++) make_kw(words.data() + 16 * b, kw.data() + 64 * b);
        for (uint32_t i = 0; i < 4; i++) {
            word[i] = (at + i) / 4;
            shift[i] = 24 - 8 * ((at + i) % 4);
        }
        skip = (int)(at / 16);            // the groups of four words that end before the number
        memcpy(working, state, 32);
        rounds(working, kw.data(), 0, 4 * skip);
    }

    // The digests of four sequence numbers, hashed again: out[i] for seq[i].
    inline void run(const uint32_t seq[4], uint32_t (*out)[8]) const {
        uint32_t s[4][8], w[4][32];
        for (int l = 0; l < 4; l++) {
            memcpy(w[l], words.data(), 64 * varying);
            for (int i = 0; i < 4; i++) w[l][word[i]] |= ((seq[l] >> (8 * i)) & 0xff) << shift[i];
        }
        const uint32_t* const first[4] = {w[0], w[1], w[2], w[3]};
        compress_x4_from(state, working, skip, first, s);
        if (varying == 2) {
            const uint32_t* const second[4] = {w[0] + 16, w[1] + 16, w[2] + 16, w[3] + 16};
            compress_x4(s, second);
        }
        if (blocks > varying) {
            const uint32_t* later = kw.data() + 64 * varying;
            const uint32_t* const same[4] = {later, later, later, later};
            compress_kw_x4(s, same, blocks - varying);
        }
        hash_digests_x4(s, out);
    }
};

struct Hit { uint32_t sequence; uint32_t id; };

struct Kernel {
    Digest whole, after;                  // over the whole script code (z1), and over the code after the separator (z0)
    Table table;
    std::vector<uint8_t> near;            // 2^16 bits: the leading 16 bits of the numbers within L of a key
    unsigned threads;
};

inline U256 number(const uint32_t d[8]) {
    U256 z = {{(uint64_t)d[6] << 32 | d[7], (uint64_t)d[4] << 32 | d[5], (uint64_t)d[2] << 32 | d[3], (uint64_t)d[0] << 32 | d[1]}};
    return reduced(z);
}

void work(const Kernel& k, uint64_t begin, uint64_t end, std::vector<Hit>& hits) {
    for (uint64_t at = begin; at < end; at += 4) {
        const uint32_t seq[4] = {(uint32_t)at, (uint32_t)(at + 1), (uint32_t)(at + 2), (uint32_t)(at + 3)};
        uint32_t z1[4][8], z0[4][8];
        k.whole.run(seq, z1);
        k.after.run(seq, z0);
        for (int l = 0; l < 4 && at + l < end; l++) {
            // A test on the leading 64 bits before the arithmetic on whole numbers. For digests below n, the
            // leading 64 bits of x = 2 (z1 - z0) mod n are 2 (t1 - t0) + c modulo 2^64 with c from -4 to 2: the
            // borrow of the subtraction, the borrow of adding n = 2^256 - (a number below 2^129) when z1 < z0,
            // both doubled, then the bit shifted in and the carry of taking n away again. Numbers that close
            // have at most two leading 16-bit values, those of the two ends.
            const uint64_t t1 = (uint64_t)z1[l][0] << 32 | z1[l][1], t0 = (uint64_t)z0[l][0] << 32 | z0[l][1];
            if (t1 != ~0ull && t0 != ~0ull) {
                const uint64_t twice = 2 * (t1 - t0);
                const uint32_t low = (uint32_t)((twice - 4) >> 48), high = (uint32_t)((twice + 2) >> 48);
                if (!((k.near[low >> 3] >> (low & 7) | k.near[high >> 3] >> (high & 7)) & 1)) continue;
            }
            U256 diff = sub_mod(number(z1[l]), number(z0[l])), x = add_mod(diff, diff);
            uint32_t lead = (uint32_t)(x.w[3] >> 48);
            if (!(k.near[lead >> 3] >> (lead & 7) & 1)) continue;
            int id = test_table(k.table, x);
            if (id >= 0) hits.push_back({seq[l], (uint32_t)id});
        }
    }
}

}  // namespace

extern "C" {

// whole, after: the two preimages up to the sequence number. rest: what follows the number in both (the outputs,
// the locktime, the hash type). keys: count keys of 32 big-endian bytes, ascending, each with its id (2 j, or
// 2 j + 1 for the negative); a and L: the bounds of component 0's length.
void* nk_create(const uint8_t* whole, uint32_t whole_len, const uint8_t* after, uint32_t after_len,
                const uint8_t* rest, uint32_t rest_len, const uint8_t* keys, const uint32_t* ids, uint32_t count,
                const uint8_t* a, const uint8_t* L, uint32_t threads) {
    Kernel* k = new Kernel;
    k->whole.build(whole, whole_len, rest, rest_len);
    k->after.build(after, after_len, rest, rest_len);
    k->table.set(keys, ids, count, a, L);
    k->near.assign(1 << 13, 0);
    for (const U256& key : k->table.keys) mark_near(k->near, key, k->table.L);
    k->threads = threads ? threads : std::max(1u, std::thread::hardware_concurrency());
    return k;
}

// The sequence numbers start .. start + count - 1 that pass, ascending: at most max_hits are written, and the
// number there were is returned.
uint64_t nk_search(void* handle, uint64_t start, uint64_t count, Hit* out, uint64_t max_hits) {
    const Kernel& k = *(Kernel*)handle;
    if (!count) return 0;
    const uint64_t stop = start + count, pieces = (count + PIECE - 1) / PIECE;
    unsigned threads = (unsigned)std::min<uint64_t>(k.threads, pieces);
    std::atomic<uint64_t> next(0);
    std::vector<std::vector<Hit>> found(threads);
    auto worker = [&](unsigned i) {
        for (uint64_t index; (index = next.fetch_add(1)) < pieces;)
            work(k, start + index * PIECE, std::min(stop, start + (index + 1) * PIECE), found[i]);
    };
    std::vector<std::thread> pool;
    for (unsigned i = 1; i < threads; i++) pool.emplace_back(worker, i);
    worker(0);
    for (auto& th : pool) th.join();
    std::vector<Hit> all;
    for (auto& v : found) all.insert(all.end(), v.begin(), v.end());
    std::sort(all.begin(), all.end(), [](const Hit& x, const Hit& y) { return x.sequence < y.sequence; });
    for (uint64_t i = 0; i < all.size() && i < max_hits; i++) out[i] = all[i];
    return all.size();
}

void nk_destroy(void* handle) { delete (Kernel*)handle; }

}  // extern "C"
