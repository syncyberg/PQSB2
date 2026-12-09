/* One process per Legacy search. Job files and search records retain their original formats.
 * stdin: repeated little-endian u32 argc, then (u32 length, bytes) for each argv item (excluding argv[0]).
 * stdout: READY QSB1, then the normal records and END <request-id> <status> for each request.
 * EOF between requests exits cleanly. A malformed or failed request terminates the worker; no partial success.
 * Device zero only: the cached CUDA buffers and tables belong to that single context. */
#include <errno.h>
#include <limits.h>

static uint32_t worker_u32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static void worker_read(void *p, size_t n) {
    if (fread(p, 1, n, stdin) != n) die("worker: truncated request");
}

static void worker_validate(int argc, char **argv) {
    int jobs = 0;
    uint32_t mode = 0;
#ifdef QSB_CPU_WIDE
    int threads = 1;
#endif
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (a[0] == '/') {
            if (++jobs > MAX_JOB_FILES) die("worker: too many jobs");
            uint32_t next = peek_mode(a);
            if ((next != MODE_NONCE4 && next != MODE_SUBSET4 && next != MODE_KEPT) || (mode && mode != next))
                die("worker: a request needs jobs of one Legacy mode (7, 8 or 9)");
            mode = next;
            continue;
        }
        uint64_t low = 0, high = 0;
        if (!strcmp(a, "--from") || !strcmp(a, "--limit")) high = UINT64_MAX;
        else if (!strcmp(a, "--device")) high = 0;
        else if (!strcmp(a, "--max-hits")) { low = 1; high = INT_MAX; }
        else if (!strcmp(a, "--batch")) { low = 1; high = 1u << 30; }
        else if (!strcmp(a, "--run")) { low = 1; high = 1u << 16; }
        else if (!strcmp(a, "--threads")) { low = 1; high = 256; }
#ifdef QSB_CPU_WIDE
        else if (!strcmp(a, "--lanes")) high = 16;
#endif
        else die("worker: unsupported option or non-absolute job path");
        if (++i == argc || argv[i][0] < '0' || argv[i][0] > '9') die("worker: missing unsigned option value");
        errno = 0;
        char *end;
        unsigned long long value = strtoull(argv[i], &end, 0);
        if (errno || *end || value < low || value > high) die("worker: option out of range");
#ifdef QSB_CPU_WIDE
        if (!strcmp(a, "--threads")) threads = (int)value;
#endif
    }
    if (!jobs) die("worker: no jobs");
#ifdef QSB_CPU_WIDE
    /* Upstream's wide-subset scratch space is sized once by the CPU thread count. */
    static int configured_threads;
    if (configured_threads && threads != configured_threads) die("worker: CPU thread count must stay fixed");
    configured_threads = threads;
#endif
}

int main(int argc, char **argv) {
    if (argc != 2 || strcmp(argv[1], "--worker")) return run_search(argc, argv);
    printf("READY QSB1\n");
    fflush(stdout);
    for (unsigned request = 1; ; request++) {
        unsigned char word[4];
        size_t n = fread(word, 1, 4, stdin);
        if (!n && feof(stdin)) return 0;
        if (n != 4) die("worker: truncated header");
        uint32_t count = worker_u32(word);
        if (!count || count > MAX_JOB_FILES + 32 || request > 65536) die("worker: request limit exceeded");
        char *args[MAX_JOB_FILES + 34] = {};
        args[0] = argv[0];
        size_t total = 0;
        for (uint32_t i = 1; i <= count; i++) {
            worker_read(word, 4);
            uint32_t len = worker_u32(word);
            total += len;
            if (!len || len > 4096 || total > (1u << 20)) die("worker: argument limit exceeded");
            args[i] = (char *)calloc((size_t)len + 1, 1);
            if (!args[i]) die("out of memory");
            worker_read(args[i], len);
            if (memchr(args[i], 0, len)) die("worker: NUL in argument");
        }
        worker_validate((int)count + 1, args);
#ifdef QSB_CPU_WIDE
        wide_lanes = -1;                   /* Each request starts with the one-shot defaults. */
#endif
        int status = run_search((int)count + 1, args);
        printf("END %u %d\n", request, status);
        fflush(stdout);
        for (uint32_t i = 1; i <= count; i++) free(args[i]);
        if (status) return status;
    }
}
