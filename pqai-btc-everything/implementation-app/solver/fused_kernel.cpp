// The subset search of the legacy lock with four components (components 1, 2 and 3) with its hashes shared.
//
// A subset try hashes one message: the script code with t of the list's dummy-signature
// pushes deleted, then the end of the transaction. Two facts make most of that work
// reusable when components 1, 2 and 3 open the same number of entries:
//
//   * the message is the same for the three components, which differ only in the number
//     the digest is compared with, so one hash serves all three;
//   * every full block before the end of the script code is the same at every nonce, so
//     the hash state after those blocks (the "midstate") is a function of the subset alone.
//
// The kernel computes midstates in rank order (lexicographic in script positions), keeps
// them in memory up to a given number, and for one nonce finishes each with the blocks
// that hold the end of the transaction, hashes the digest again and looks the result up in
// the three components' tables. It reports every hit; the caller applies the rule of
// the search on the solver (qsb2/legacy_four_solver.py, mode 8) to them, so the
// signature found is the one that search finds.
//
// The lookup is that of qsb2/legacy.py (_lookup): with x = 2 (z1 - z0) mod n, a key
// next to x in the sorted table passes when its distance from x lies between a and L.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "scalar_table.h"
#include "sha256_lanes.h"

namespace {

using namespace pqsb;

struct Hit { uint64_t rank; uint32_t comp; uint32_t id; };

const int MAX_T = 5;

struct Kernel {
    std::vector<uint8_t> code;            // the preimage up to the end of the script code, nothing deleted
    std::vector<uint32_t> pos;            // the offset in `code` of each free dummy-signature push, ascending
    uint32_t n, t, full, rem;             // entries, deletions a subset, full nonce-free blocks, code bytes after them
    std::vector<uint32_t> state0;         // the hash state before each block of `code`
    std::vector<uint32_t> kw[MAX_T + 1];  // kw[j]: the schedule of every block of the code moved up by 10 j bytes
    std::vector<std::vector<uint64_t>> choose;
    Table table[3];
    uint64_t subsets;
    // The ranks are cut into pieces of `piece`, which the threads take one at a time. The midstates of a piece are
    // kept once a thread has computed them all: kept[i] says so for piece i, and only the first `room` pieces
    // have a place in `cache`.
    uint64_t piece, room;
    std::vector<uint8_t> kept;
    uint32_t* cache;
    unsigned threads;
};

// The state of one nonce's search, shared by the threads.
struct Nonce {
    std::vector<uint32_t> fin_kw;         // the schedules of the blocks after the midstate, 64 words each
    int fin_blocks;
    U256 z0[3];
    std::vector<uint8_t> near;            // 2^16 bits: the leading 16 bits a passing digest can have
};

// Finishes midstates at a nonce, four at a time, and records the hits of the three components. Without a nonce it
// does nothing: the midstates are only being kept.
struct Finisher {
    const Kernel& k;
    const Nonce* nc;
    std::vector<Hit>& hits;
    uint32_t s[4][8];
    uint64_t rank[4];
    int held = 0;

    Finisher(const Kernel& kernel, const Nonce* nonce, std::vector<Hit>& out) : k(kernel), nc(nonce), hits(out) {}

    void push(const uint32_t* mid, uint64_t r) {
        if (!nc) return;
        memcpy(s[held], mid, 32);
        rank[held] = r;
        if (++held == 4) run();
    }

    void flush() {
        if (!held) return;
        for (int i = held; i < 4; i++) memcpy(s[i], s[0], 32);     // the lanes left over hash a copy, unread
        run();
    }

    void run() {
        const uint32_t* fin = nc->fin_kw.data();
        const uint32_t* const kw[4] = {fin, fin, fin, fin};
        uint32_t d[4][8];
        compress_kw_x4(s, kw, nc->fin_blocks);
        hash_digests_x4(s, d);
        for (int i = 0; i < held; i++) {
            uint32_t lead = d[i][0] >> 16;
            if (!(nc->near[lead >> 3] >> (lead & 7) & 1)) continue;
            U256 z1 = {{(uint64_t)d[i][6] << 32 | d[i][7], (uint64_t)d[i][4] << 32 | d[i][5],
                        (uint64_t)d[i][2] << 32 | d[i][3], (uint64_t)d[i][0] << 32 | d[i][1]}};
            z1 = reduced(z1);
            for (uint32_t c = 0; c < 3; c++) {
                U256 diff = sub_mod(z1, nc->z0[c]);
                int id = test_table(k.table[c], add_mod(diff, diff));
                if (id >= 0) hits.push_back({rank[i], c, (uint32_t)id});
            }
        }
        held = 0;
    }
};

// The midstates of consecutive ranks. Level j is the message with the subset's first j pushes deleted; run[j] is
// its hash state before block at[j], and it is only ever advanced, since a later subset deletes later pushes.
struct Walker {
    const Kernel& k;
    uint32_t c[MAX_T], off[MAX_T];        // the subset's positions; the message offset of each deletion
    uint32_t run[MAX_T][8], at[MAX_T];

    explicit Walker(const Kernel& kernel) : k(kernel) {}

    void unrank(uint64_t r) {
        uint32_t x = 0;
        for (uint32_t i = 0; i < k.t; i++) {
            uint32_t left = k.t - 1 - i;
            while (true) {
                uint64_t b = k.choose[k.n - 1 - x][left];
                if (r < b) break;
                r -= b; x++;
            }
            c[i] = x++;
        }
    }

    // The next subset in lexicographic order; returns the first position that changed.
    uint32_t next() {
        int i = k.t - 1;
        while (i > 0 && c[i] == k.n - k.t + i) i--;
        c[i]++;
        for (uint32_t j = i + 1; j < k.t; j++) c[j] = c[j - 1] + 1;
        return i;
    }

    // Block b of the message at level j (j deletions made), as 16 big-endian words.
    void mixed_block(uint32_t j, uint32_t b, uint32_t w[16]) const {
        uint8_t buf[64];
        uint32_t x = 64 * b, end = x + 64, d = 0;
        while (d < j && off[d] <= x) d++;
        while (x < end) {
            uint32_t stop = (d < j && off[d] < end) ? off[d] : end;
            memcpy(buf + (x - 64 * b), k.code.data() + x + 10 * d, stop - x);
            x = stop;
            if (x < end) d++;
        }
        for (int i = 0; i < 16; i++) w[i] = load_be(buf + 4 * i);
    }

    // One block of level j into s: from its schedule when every deletion lies before the block.
    inline void block(uint32_t j, uint32_t b, uint32_t s[8]) const {
        if (64 * b >= off[j - 1]) { compress_kw(s, k.kw[j].data() + 64 * b); return; }
        uint32_t w[16];
        mixed_block(j, b, w);
        compress(s, w);
    }

    // The current subset's hash state after the block of its last deletion, and the number of the block after it:
    // from there on every block comes from the schedules kw[t]. `from` is the first position that changed since
    // the last call (0 at first).
    uint32_t start(uint32_t from, uint32_t out[8]) {
        for (uint32_t j = from; j < k.t; j++) {
            off[j] = k.pos[c[j]] - 10 * j;
            uint32_t b = off[j] / 64;
            const uint32_t* before;
            if (j == 0) {
                before = k.state0.data() + 8 * b;
            } else {
                for (; at[j] < b; at[j]++) block(j, at[j], run[j]);
                before = run[j];
            }
            if (j + 1 < k.t) {
                memcpy(run[j + 1], before, 32);
                at[j + 1] = b;
            } else {
                memcpy(out, before, 32);
                block(k.t, b, out);
                return b + 1;
            }
        }
        return k.full;                    // not reached: the loop ends at the last position
    }
};

// Ranks begin .. end - 1 at one nonce, or at none: the kept midstates as they are, the others computed four at a time. Each of
// the four lanes holds one subset's state and runs it to the last nonce-free block; a lane that gets there hands
// its midstate over and takes the next subset. The hits are not in rank order.
void work(Kernel& k, const Nonce* nc, uint64_t begin, uint64_t end, std::vector<Hit>& hits) {
    Finisher fin(k, nc, hits);
    const uint64_t index = begin / k.piece;
    const bool whole = begin == index * k.piece && end == std::min(begin + k.piece, k.subsets);
    const bool keep = whole && index < k.room;
    uint64_t r = begin;
    if (k.kept[index]) {
        for (; r < end; r++) fin.push(k.cache + 8 * r, r);
    } else {
        Walker walker(k);
        walker.unrank(r);
        const uint32_t* table = k.kw[k.t].data();
        uint32_t s[4][8] = {}, at[4], from = 0;       // lane i: its subset's state before block at[i]; idle at k.full
        uint64_t rank[4];
        auto done = [&](int i) {
            if (keep) memcpy(k.cache + 8 * rank[i], s[i], 32);
            fin.push(s[i], rank[i]);
        };
        auto load = [&](int i) {                      // the next subset into lane i; false when none is left
            while (r < end) {
                at[i] = walker.start(from, s[i]);
                rank[i] = r++;
                if (r < end) from = walker.next();
                if (at[i] < k.full) return true;
                done(i);
            }
            at[i] = k.full;
            return false;
        };
        int live = 0;
        for (int i = 0; i < 4; i++) live += load(i);
        while (live) {
            uint32_t steps = k.full;                  // the blocks until the first lane gets to the end
            const uint32_t* kw[4];
            for (int i = 0; i < 4; i++) {
                bool idle = at[i] == k.full;
                if (!idle) steps = std::min(steps, k.full - at[i]);
                kw[i] = table + 64 * (idle ? 0 : at[i]);          // an idle lane hashes blocks to no use
            }
            compress_kw_x4(s, kw, steps);
            for (int i = 0; i < 4; i++) {
                if (at[i] == k.full) continue;
                at[i] += steps;
                if (at[i] == k.full) {
                    done(i);
                    live += (int)load(i) - 1;
                }
            }
        }
        if (keep) k.kept[index] = 1;
    }
    fin.flush();
}

}  // namespace

extern "C" {

// code: the preimage up to the end of the script code. pos: the offsets of the n free pushes in it, ascending.
// t: the pushes a subset deletes. cache_subsets: the midstates to keep in memory, 32 bytes each. piece: the ranks a
// thread takes at a time. Returns null when the layout is not one this kernel handles.
void* fk_create(const uint8_t* code, uint32_t code_len, const uint32_t* pos, uint32_t n, uint32_t t,
                uint64_t cache_subsets, uint32_t piece, uint32_t threads) {
    if (t < 1 || t > MAX_T || n < t || code_len < 10 * t || !piece) return nullptr;
    for (uint32_t i = 0; i < n; i++)
        if (pos[i] + 10 > code_len || (i && pos[i] < pos[i - 1] + 10)) return nullptr;
    Kernel* k = new Kernel;
    k->code.assign(code, code + code_len);
    k->pos.assign(pos, pos + n);
    k->n = n; k->t = t;
    k->full = (code_len - 10 * t) / 64;
    k->rem = (code_len - 10 * t) % 64;
    // Every deletion must lie in a full block, so that what follows the midstate is the same for every subset.
    if (pos[n - 1] - 10 * (t - 1) >= 64 * k->full) { delete k; return nullptr; }
    uint32_t blocks = code_len / 64;
    k->state0.resize(8 * (blocks + 1));
    memcpy(k->state0.data(), IV, 32);
    for (uint32_t b = 0; b < blocks; b++) {
        uint32_t w[16];
        for (int i = 0; i < 16; i++) w[i] = load_be(code + 64 * b + 4 * i);
        memcpy(k->state0.data() + 8 * (b + 1), k->state0.data() + 8 * b, 32);
        compress(k->state0.data() + 8 * (b + 1), w);
    }
    for (uint32_t j = 1; j <= t; j++) {
        k->kw[j].resize(64 * k->full);
        for (uint32_t b = 0; b < k->full; b++) {
            uint32_t w[16];
            for (int i = 0; i < 16; i++) w[i] = load_be(code + 64 * b + 10 * j + 4 * i);
            make_kw(w, k->kw[j].data() + 64 * b);
        }
    }
    k->choose.assign(n + 1, std::vector<uint64_t>(t + 1, 0));
    for (uint32_t i = 0; i <= n; i++) {
        k->choose[i][0] = 1;
        for (uint32_t j = 1; j <= std::min(i, t); j++) k->choose[i][j] = k->choose[i - 1][j - 1] + (j <= i - 1 ? k->choose[i - 1][j] : 0);
    }
    k->subsets = k->choose[n][t];
    k->piece = piece;
    const uint64_t pieces = (k->subsets + piece - 1) / piece;
    k->kept.assign(pieces, 0);
    k->room = std::min<uint64_t>(cache_subsets / piece, pieces);
    k->cache = k->room ? (uint32_t*)malloc(32 * std::min<uint64_t>(k->room * piece, k->subsets)) : nullptr;
    if (!k->cache) k->room = 0;
    k->threads = threads ? threads : std::max(1u, std::thread::hardware_concurrency());
    return k;
}

// The table of component comp (0, 1, 2 for the lock's components 1, 2, 3): count keys of 32 big-endian bytes,
// ascending, each with its id (2 j, or 2 j + 1 for the negative), and the bounds a and L of the component's length.
void fk_set_table(void* handle, uint32_t comp, const uint8_t* keys, const uint32_t* ids, uint32_t count,
                  const uint8_t* a, const uint8_t* L) {
    ((Kernel*)handle)->table[comp].set(keys, ids, count, a, L);
}

uint64_t fk_subsets(void* handle) { return ((Kernel*)handle)->subsets; }
// The number of midstates kept.
uint64_t fk_cached(void* handle) {
    const Kernel& k = *(Kernel*)handle;
    uint64_t total = 0;
    for (uint64_t i = 0; i < k.kept.size(); i++)
        if (k.kept[i]) total += std::min(k.piece, k.subsets - i * k.piece);
    return total;
}

// Searches ranks start .. start + count - 1 at one nonce. tail: the preimage after the script code. z0: the three
// components' other digests, 32 big-endian bytes each, below n. Writes the hits in rank order, at most max_hits of
// them, and returns how many there were: more than max_hits means the caller has to ask for fewer ranks.
uint64_t fk_search(void* handle, const uint8_t* tail, uint32_t tail_len, const uint8_t* z0, uint64_t start,
                   uint64_t count, Hit* out, uint64_t max_hits) {
    Kernel& k = *(Kernel*)handle;
    if (start >= k.subsets || !count) return 0;
    count = std::min(count, k.subsets - start);
    Nonce nc;
    // What follows the midstate: the last bytes of the code, the tail, and SHA-256's padding.
    std::vector<uint8_t> last(k.code.end() - k.rem, k.code.end());
    last.insert(last.end(), tail, tail + tail_len);
    uint64_t bits = 8 * ((uint64_t)k.code.size() - 10 * k.t + tail_len);
    last.push_back(0x80);
    while (last.size() % 64 != 56) last.push_back(0);
    for (int i = 7; i >= 0; i--) last.push_back((uint8_t)(bits >> (8 * i)));
    nc.fin_blocks = (int)(last.size() / 64);
    nc.fin_kw.resize(64 * nc.fin_blocks);
    for (int b = 0; b < nc.fin_blocks; b++) {
        uint32_t w[16];
        for (int i = 0; i < 16; i++) w[i] = load_be(last.data() + 64 * b + 4 * i);
        make_kw(w, nc.fin_kw.data() + 64 * b);
    }
    // A cheap test before the table lookups. A digest z1 passes component c with key s when 2 (z1 - z0) is within
    // L of s: z1 is then within L / 2 + 1 of z0 + s / 2, or of that plus (n + 1) / 2.
    nc.near.assign(1 << 13, 0);
    const U256 one = {{1, 0, 0, 0}}, two = {{2, 0, 0, 0}}, half_order = half_mod(one);
    for (int c = 0; c < 3; c++) {
        nc.z0[c] = reduced(from_be(z0 + 32 * c));
        const Table& tb = k.table[c];
        U256 reach = tb.L;
        for (int i = 0; i < 4; i++) reach.w[i] = (reach.w[i] >> 1) | (i < 3 ? reach.w[i + 1] << 63 : 0);
        add(reach, reach, two);
        for (const U256& key : tb.keys) {
            const U256 centre = add_mod(nc.z0[c], half_mod(key));
            mark_near(nc.near, centre, reach);
            mark_near(nc.near, add_mod(centre, half_order), reach);
        }
    }
    // The threads take the pieces as they come free: the cores are not equally fast, and early ranks cost more
    // than late ones. A piece is marked as kept by the one thread that has it, so the marks need no lock.
    const uint64_t stop = start + count, first_piece = start / k.piece, last_piece = (stop - 1) / k.piece;
    unsigned threads = (unsigned)std::min<uint64_t>(k.threads, last_piece - first_piece + 1);
    std::atomic<uint64_t> next(first_piece);
    std::vector<std::vector<Hit>> found(threads);
    auto worker = [&](unsigned i) {
        for (uint64_t index; (index = next.fetch_add(1)) <= last_piece;)
            work(k, &nc, std::max(start, index * k.piece), std::min(stop, (index + 1) * k.piece), found[i]);
    };
    std::vector<std::thread> pool;
    for (unsigned i = 1; i < threads; i++) pool.emplace_back(worker, i);
    worker(0);
    for (auto& th : pool) th.join();
    std::vector<Hit> all;
    for (auto& v : found) all.insert(all.end(), v.begin(), v.end());
    std::sort(all.begin(), all.end(), [](const Hit& x, const Hit& y) { return x.rank != y.rank ? x.rank < y.rank : x.comp < y.comp; });
    for (uint64_t i = 0; i < all.size() && i < max_hits; i++) out[i] = all[i];
    return all.size();
}

// Computes and keeps the midstates of every piece that has room and is not kept yet. They depend on the script
// and the outpoint only, so this can be done before the outputs of the spend are known.
void fk_fill(void* handle) {
    Kernel& k = *(Kernel*)handle;
    std::atomic<uint64_t> next(0);
    auto worker = [&]() {
        std::vector<Hit> none;
        for (uint64_t index; (index = next.fetch_add(1)) < k.room;)
            if (!k.kept[index]) work(k, nullptr, index * k.piece, std::min(k.subsets, (index + 1) * k.piece), none);
    };
    std::vector<std::thread> pool;
    for (unsigned i = 1; i < k.threads; i++) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
}

void fk_destroy(void* handle) {
    Kernel* k = (Kernel*)handle;
    free(k->cache);
    delete k;
}

}  // extern "C"
