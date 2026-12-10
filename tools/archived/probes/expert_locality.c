/* expert_locality -- how much of the expert working set does this model actually touch?
 * Paged Experts (LMSYS/SGLang) sizes its GPU slot table K from routing locality: 91 of 128 resident => 0.8 % of routed experts miss.
 * That figure is model-specific, so it is counted here rather than assumed. Input is the engine's own trace, IN2_MOE_IDS=1:
 *     MOEIDS <seq> <layer> <expert> <expert> ...        (one line per layer per token)
 *   ./inkling_gen ... 2>&1 | grep MOEIDS | ./tools/expert_locality
 * A miss is a PCIe copy at decode time, so the cover columns are what sets K.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define MAXL 128
#define MAXE 512
static int hit[MAXL][MAXE];
static int seq_pick[70000][2]; static int seq_n;
static long picks[MAXL];
int main(void)
{
    char line[8192]; int ml = -1;
    while (fgets(line, sizeof line, stdin)) {
        if (strncmp(line, "MOEIDS", 6)) continue;
        char *p = line + 6; (void) strtol(p, &p, 10);
        int lay = (int) strtol(p, &p, 10);
        if (lay < 0 || lay >= MAXL) continue;
        if (lay > ml) ml = lay;
        for (;;) { char *q = p; long id = strtol(q, &p, 10); if (p == q) break;
                   if (id >= 0 && id < MAXE) { hit[lay][id]++; picks[lay]++;
                       if (seq_n < 70000) { seq_pick[seq_n][0] = lay; seq_pick[seq_n][1] = (int) id; seq_n++; } } }
    }
    if (ml < 0) { fprintf(stderr, "expert_locality: no MOEIDS lines on stdin\n"); return 2; }
    printf("layer  picks  distinct  cover95%%  cover99%%  top8share\n");
    long tp = 0, td = 0;
    for (int l = 0; l <= ml; ++l) {
        if (!picks[l]) continue;
        int d = 0; for (int e = 0; e < MAXE; ++e) if (hit[l][e]) ++d;
        int cnt[MAXE]; memcpy(cnt, hit[l], sizeof cnt);
        long acc = 0, top8 = 0; int c95 = 0, c99 = 0, taken = 0;
        for (int need = 0; need < d; ++need) {
            int best = 0, bi = -1;
            for (int e = 0; e < MAXE; ++e) if (cnt[e] > best) { best = cnt[e]; bi = e; }
            if (bi < 0) break;
            acc += best; cnt[bi] = 0; ++taken;
            if (taken <= 8) top8 += best;
            if (!c95 && acc * 100 >= picks[l] * 95) c95 = taken;
            if (!c99 && acc * 100 >= picks[l] * 99) c99 = taken;
        }
        printf("%5d %6ld %9d %8d %8d %9.1f%%\n", l, picks[l], d, c95, c99, 100.0 * top8 / picks[l]);
        tp += picks[l]; td += d;
    }
    /* LRU simulation: slots per layer, one PCIe copy per miss. This is the concentration factor the Paged Experts inequality needs:
     * paging beats CPU-compute when concentration > B_cpu/B_link, which on this box is 53/15.3 = 3.5. */
    printf("\n           K   measured miss   uniform 1-K/E   concentration");
    for (int Ki = 0; Ki <= 4; ++Ki) {
        const int K = (int[]){16, 24, 32, 48, 64}[Ki];
        static int slots[MAXL][64]; static int stamp[MAXL][64]; static long tick[MAXL]; static int fill[MAXL];
        memset(fill, 0, sizeof fill); memset(tick, 0, sizeof tick);
        long miss = 0, total = 0;
        for (int i = 0; i < seq_n; ++i) {
            const int l = seq_pick[i][0], e = seq_pick[i][1];
            int found = -1;
            for (int s2 = 0; s2 < fill[l]; ++s2) if (slots[l][s2] == e) { found = s2; break; }
            ++total;
            if (found >= 0) { stamp[l][found] = ++tick[l]; continue; }
            ++miss;
            if (fill[l] < K) { slots[l][fill[l]] = e; stamp[l][fill[l]] = ++tick[l]; ++fill[l]; }
            else { int lru = 0; for (int s2 = 1; s2 < K; ++s2) if (stamp[l][s2] < stamp[l][lru]) lru = s2;
                   slots[l][lru] = e; stamp[l][lru] = ++tick[l]; }
        }
        int E = 0; for (int l = 0; l <= ml; ++l) for (int e = 0; e < MAXE; ++e) if (hit[l][e]) { if (e + 1 > E) E = e + 1; }
        const double m = (double) miss / (double) total;
        const double uni = 1.0 - (double) K / (double) (E > K ? E : K + 1);
        printf("\n%12d %13.2f%% %14.2f%% %14.1fx", K, 100 * m, 100 * uni, m > 0 ? uni / m : 0.0);
    }
    printf("\n(E inferred as %d; a concentration above 3.5 means paging beats computing on this CPU)\n", 0);

    printf("\ntotal routed picks %ld over %d layers, %ld distinct experts touched\n", tp, ml + 1, td);
    return 0;
}
