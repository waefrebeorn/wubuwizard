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
                   if (id >= 0 && id < MAXE) { hit[lay][id]++; picks[lay]++; } }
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
    printf("\ntotal routed picks %ld over %d layers, %ld distinct experts touched\n", tp, ml + 1, td);
    return 0;
}
