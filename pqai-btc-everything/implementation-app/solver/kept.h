/* kept.h: mode 9, the subset components of the legacy lock with four components on kept hash states. Included by
 * search.cu; not in the Metal build.
 *
 * Mode 8 hashes a subset's message once for one component at one nonce. Two facts make most of that work reusable:
 *
 *   - the message does not name the component: components that open the same number of entries hash the same
 *     message for the same subset, and differ in the number its digest is compared with. One hash serves them;
 *   - the nonce lies in the last blocks of the message. The hash state in front of them is the subset's alone.
 *
 * A job of mode 9 is a job of mode 8 over every list entry, with the tables of up to three components and the
 * number of blocks of its end that no nonce reaches. For a rank the kernel takes the state in front of the nonce's
 * blocks, from device memory where it is kept and else by hashing as mode 8 does, finishes it with those blocks
 * (K + W made once a job), hashes the digest again and looks the result up in each component's table. A try on a
 * kept state is those few compressions, the same work in every thread of a warp.
 *
 * The states are kept by key, the job's name for what they depend on (script code, offsets, the transaction's
 * start): the first ranks of a set, as many as the job says, in whole pieces. A process that stays (worker.h) holds
 * them from one request to the next; a process started for one job computes what it needs and ends.
 *
 * Every hit of the range is reported, HIT r=<rank> c=<component 0..2> j=<scalar> e=<sign>: the caller applies the
 * search's rule to them (qsb2/legacy_kept.py). A launch with more hits than the device keeps is cut in two and run
 * again, so none is lost. DONE also gives kept=<states kept in the job's set>. */
#define KEPT_SETS 4                          /* sets of states a process holds: one a lock, outpoint and layout */

typedef struct {
    QSB_U32 n_keys[3];                          /* 0: the component is not served by this job */
    QSB_U64 z0[3][4], bound[3][4], floor_[3][4];
    QSB_U64 keys[3][SUB_KEYS_MAX][4];
    QSB_U32 kid[3][SUB_KEYS_MAX];
    QSB_U32 v_free;                             /* blocks of post that no nonce reaches */
} KeptJob;

/* A rank of mode 9. have: its state is kept, at states[8 rank]. store: keep it there. finish: the nonce's blocks and
 * the lookups; without it the launch only computes states. */
template <int P>
__global__ void kernel_kept(const SubJob *j, const KeptJob *k, uint32_t *states, uint64_t base, uint32_t count,
                            uint32_t have, uint32_t store, uint32_t finish, uint32_t *hit_cnt, uint64_t *hits) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const uint64_t rank = base + idx;
    uint32_t st[8];
    if (have) {
        for (int x = 0; x < 8; x++) st[x] = states[8 * rank + x];
    } else {
        subset_at_q<P>(j, rank, st);
        for (uint32_t o = 0; o < k->v_free; o++) sha256_compress_kw(st, j->post_kw[o]);
        if (store) for (int x = 0; x < 8; x++) states[8 * rank + x] = st[x];
    }
    if (!finish) return;
    for (uint32_t o = k->v_free; o < j->n_post / 16; o++) sha256_compress_kw(st, j->post_kw[o]);
    uint64_t z1[4];
    legacy_finish(st, z1);
    for (uint32_t c = 0; c < 3; c++) {
        if (!k->n_keys[c]) continue;
        uint64_t d[4];
        legacy_double(d, k->z0[c], z1);
        int m = key_lookup(k->keys[c], k->kid[c], (int)k->n_keys[c], d, k->bound[c], k->floor_[c]);
        if (m >= 0) {
            uint32_t p = atomicAdd(hit_cnt, 1);
            if (p < MAX_HITS) { hits[2 * p] = rank; hits[2 * p + 1] = ((uint64_t)m << 8) | c; }
        }
    }
}

#define KEPT_LAUNCH(P) QSB_LAUNCH(kernel_kept<P>, (n + 255) / 256, 256, d_job, d_kept, set->states, base, n, have, store, finish, d_hit_cnt, d_hits)

/* A set of kept states: of the ranks 0 .. ranks - 1, in pieces of `piece` ranks; done[p]: piece p is computed. */
typedef struct {
    uint64_t key, ranks, used;
    uint32_t piece;
    uint32_t *states;                           /* device memory, 8 words a rank */
    uint8_t *done;
} KeptSet;

static KeptSet kept_sets[KEPT_SETS];
static uint64_t kept_clock;

/* The set of `key` with room for `ranks` states in pieces of `piece`; made, in place of the one used longest ago,
 * when the process has none. */
static KeptSet *kept_set(uint64_t key, uint64_t ranks, uint32_t piece) {
    KeptSet *set = &kept_sets[0];
    for (int i = 0; i < KEPT_SETS; i++) {
        KeptSet *s = &kept_sets[i];
        if (s->used && s->key == key && s->ranks == ranks && s->piece == piece) { s->used = ++kept_clock; return s; }
        if (s->used < set->used) set = s;
    }
    if (set->states) check(cudaFree(set->states), "free");
    free(set->done);
    memset(set, 0, sizeof *set);
    set->key = key; set->ranks = ranks; set->piece = piece; set->used = ++kept_clock;
    if (ranks) {
        check(cudaMalloc((void **)&set->states, (size_t)ranks * 32), "allocate the kept states");
        set->done = (uint8_t *)calloc((size_t)((ranks + piece - 1) / piece), 1);
        if (!set->done) die("out of memory");
    }
    return set;
}

static uint64_t kept_count(const KeptSet *set) {
    uint64_t n = 0;
    for (uint64_t p = 0; p * set->piece < set->ranks; p++)
        if (set->done[p]) n += set->ranks - p * set->piece < set->piece ? set->ranks - p * set->piece : set->piece;
    return n;
}

static int run_kept(const char **paths, int n_jobs, uint64_t from, uint64_t limit, int max_hits, uint32_t batch) {
    if (n_jobs != 1) die("kept: one job a run");
    static SubJob *h = (SubJob *)calloc(1, sizeof(SubJob));
    static KeptJob *k = (KeptJob *)calloc(1, sizeof(KeptJob));
    if (!h || !k) die("out of memory");
    uint64_t start, count;
    FILE *f;
    load_subset(paths[0], h, &start, &count, &f);
    memset(k, 0, sizeof *k);
    const uint64_t key = rd64(f), keep = rd64(f), total = h->binom[h->n_ent][h->picks];
    const uint32_t piece = rd32(f), fill = rd32(f);
    k->v_free = rd32(f);
    if (piece == 0 || k->v_free > h->n_post / 16 || h->n_var != 1) die("kept: bad pieces, or bad blocks of the nonce");
    int served = 0;
    for (int c = 0; c < 3; c++) {
        k->n_keys[c] = rd32(f);
        if (!k->n_keys[c]) continue;
        if (k->n_keys[c] < 2 || k->n_keys[c] > SUB_KEYS_MAX) die("kept: bad number of scalars");
        rd(f, k->z0[c], 32); rd(f, k->bound[c], 32); rd(f, k->floor_[c], 32);
        for (uint32_t t = 0; t < k->n_keys[c]; t++) { rd(f, k->keys[c][t], 32); k->kid[c][t] = rd32(f); }
        served++;
    }
    fclose(f);
    if (!served && !fill) die("kept: no component");
    /* The ranks kept: all of them when there is room, else whole pieces. */
    const uint64_t ranks = keep >= total ? total : keep / piece * piece;
    KeptSet *set = kept_set(key, ranks, piece);

    static SubJob *d_job;
    static KeptJob *d_kept;
    static uint32_t *d_hit_cnt;
    static uint64_t *d_hits;
    if (!d_job) {
        check(cudaMalloc((void **)&d_job, sizeof(SubJob)), "allocate");
        check(cudaMalloc((void **)&d_kept, sizeof(KeptJob)), "allocate");
        check(cudaMalloc((void **)&d_hit_cnt, 4), "allocate");
        check(cudaMalloc((void **)&d_hits, MAX_HITS * 16), "allocate");
    }
    check(cudaMemcpy(d_job, h, sizeof(SubJob), cudaMemcpyHostToDevice), "copy");
    check(cudaMemcpy(d_kept, k, sizeof(KeptJob), cudaMemcpyHostToDevice), "copy");
    const uint32_t finish = !fill;
    uint64_t pos = from, searched = 0;
    uint32_t most = batch;                      /* the ranks of a launch: halved after one with too many hits */
    int hits_out = 0;
    double t0 = now_s();
    if (pos >= count) die("the start is past the end of the search space");
#ifdef QSB_HOST_BUILD
    fprintf(stderr, "search, subsets on kept states, CPU build\n");
#else
    fprintf(stderr, "search, subsets on kept states, GPU build\n");
#endif
    while (pos < count && hits_out < max_hits && !(limit && searched >= limit)) {
        const uint64_t base = start + pos;
        uint64_t n64 = count - pos < most ? count - pos : most;
        if (limit && searched + n64 > limit) n64 = limit - searched;
        uint32_t have = 0, store = 0;
        if (base < ranks) {
            /* Pieces of one kind, as far as the launch reaches: kept; or whole and not kept, which this launch
             * keeps; or the part of one piece that the range covers, computed and not kept. */
            const uint64_t p0 = base / piece;
            uint64_t end = base, p = p0;
            if (set->done[p0]) {
                have = 1;
                while (end < base + n64 && end < ranks && set->done[p]) { end = (p + 1) * piece < ranks ? (p + 1) * piece : ranks; p++; }
            } else if (base == p0 * piece) {
                while (end < base + n64 && end < ranks && !set->done[p]) {
                    const uint64_t next = (p + 1) * piece < ranks ? (p + 1) * piece : ranks;
                    if (next > base + n64) break;
                    end = next; p++;
                }
                store = end > base;
                if (!store) end = (p0 + 1) * piece < ranks ? (p0 + 1) * piece : ranks;
            } else end = (p0 + 1) * piece < ranks ? (p0 + 1) * piece : ranks;
            if (end - base < n64) n64 = end - base;
        }
        const uint32_t n = (uint32_t)n64;
        uint32_t zero = 0;
        check(cudaMemcpy(d_hit_cnt, &zero, 4, cudaMemcpyHostToDevice), "copy");
        switch (h->picks) {
        case 3: KEPT_LAUNCH(3); break;
        case 4: KEPT_LAUNCH(4); break;
        case 5: KEPT_LAUNCH(5); break;
        default: die("kept: no kernel for this number of deletions");
        }
        check(cudaDeviceSynchronize(), "kept kernel");
        check(cudaGetLastError(), "kept kernel");
        if (store) for (uint64_t p = base / piece; p * piece < base + n; p++) set->done[p] = 1;
        uint32_t n_hits;
        check(cudaMemcpy(&n_hits, d_hit_cnt, 4, cudaMemcpyDeviceToHost), "copy");
        if (n_hits > MAX_HITS) {                 /* more than the device kept: the same ranks in two launches */
            if (n == 1) die("kept: more hits at one rank than there are components");
            most = n / 2;
            continue;
        }
        if (n_hits) {
            uint64_t found[MAX_HITS * 2];
            check(cudaMemcpy(found, d_hits, (size_t)n_hits * 16, cudaMemcpyDeviceToHost), "copy");
            qsort(found, n_hits, 16, cmp_hit);
            for (uint32_t i = 0; i < n_hits && hits_out < max_hits; i++, hits_out++) {
                const uint32_t m = (uint32_t)(found[2 * i + 1] >> 8);
                printf("HIT r=%llu c=%u j=%u e=%d\n", (unsigned long long)found[2 * i], (unsigned)(found[2 * i + 1] & 0xff),
                       m >> 1, (m & 1) ? -1 : 1);
            }
        }
        pos += n;
        searched += n;
        most = batch;
    }
    fflush(stdout);
    fprintf(stderr, "searched %.1f M at %.2f M/s\n", searched / 1e6, searched / 1e6 / (now_s() - t0 + 1e-9));
    printf("DONE searched=%llu seconds=%.2f hits=%d kept=%llu\n", (unsigned long long)searched, now_s() - t0, hits_out,
           (unsigned long long)kept_count(set));
    return 0;
}
