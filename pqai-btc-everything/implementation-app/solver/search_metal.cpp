/* search_metal.cpp: the solver for an Apple GPU, through Metal. The same arguments, job files and records as search.cu,
 * whose host code is compiled here as for the CPU build; metal_shim.h sends its launches to search.metal. Two changes,
 * both measured on an M3 (docs/bench-macbook-metal.md):
 *   - without --run, a thread of modes 6 and 8 tries 64 consecutive ranks, where search.cu's GPU default, 8, suits an
 *     RTX 5090 (its CPU builds take 64 as well);
 *   - a launch tries at most 2^22 tries in modes 4, 5 and 7 and 2^21 in modes 6 and 8, whatever --batch asks. The host
 *     checks for hits after each launch, so a search with --max-hits stops that much sooner after its hit. --batch
 *     2^24, which suits an RTX 5090, made a subset component take at least 1.6 s here; these launches keep the M3
 *     nearly as busy (in modes 6 and 8, with the next launch started ahead: metal_runtime.mm).
 * The hits and their order are the same: launches run in order of the tries, and the hits of each are sorted. Built by
 * build.sh on Apple silicon. */
#define QSB_HOST_BUILD
#define QSB_NO_KEPT                          /* mode 9 (kept.h) has no kernel in search.metal */
#include "metal_shim.h"
#define main qsb_search_main
#include "search.cu"
#undef main

int main(int argc, char **argv) {
    std::vector<char *> args(argv, argv + argc);
    static char run_flag[] = "--run", run_value[] = "64", batch_flag[] = "--batch";
    static char batch_value[16];
    uint32_t batch = 1 << 20, cap = 1u << 22;
    int run_given = 0, batch_at = 0;
    for (int i = 1; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--run")) run_given = 1;
        if (!strcmp(argv[i], "--batch")) { batch_at = i + 1; batch = (uint32_t)strtoul(argv[i + 1], 0, 0); }
    }
    for (int i = 1; i < argc; i++) {                                  /* the first job file; every option takes a value */
        if (argv[i][0] == '-') { i++; continue; }
        uint32_t mode = peek_mode(argv[i]);
        if (mode == MODE_SUBSET || mode == MODE_SUBSET4) cap = 1u << 21;
        break;
    }
    const char *env = getenv("QSB_METAL_LAUNCH");                     /* for tuning */
    if (env && strtoul(env, 0, 0) > 0) cap = (uint32_t)strtoul(env, 0, 0);
    if (batch > cap) batch = cap;
    snprintf(batch_value, sizeof batch_value, "%u", batch);
    if (batch_at) args[batch_at] = batch_value;
    else { args.push_back(batch_flag); args.push_back(batch_value); }
    if (!run_given) { args.push_back(run_flag); args.push_back(run_value); }
    args.push_back(NULL);
    return qsb_search_main((int)args.size() - 1, args.data());
}
