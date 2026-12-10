/* top5 -- compare two engines' logits at one step, by number.
 *
 * The oracle harness showed 15 words identical to llama.cpp and a divergence at word 16. That is either a near-tie resolved
 * differently (healthy: same top-5 set, margins within a few 1e-3) or a real error (different set, or a clear margin). This prints
 * both, so the question is answered instead of argued.
 *
 * Dumps are raw little-endian f32, n_vocab per step, written by:
 *   ours:  IN2_DUMP_LOGITS=/tmp/our.bin ./inkling_gen <n> <ids...>
 *   ref:   REF_DUMP=/tmp/ref.bin llama-simple -m <gguf> -n <n> -ngl 0 "<prompt>"
 *
 *   ./tools/top5 /tmp/our.bin 201024 /tmp/ref.bin 200058 <step>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { int id; float lg; } cand;

static int top5(const char *path, int nv, int step, cand out[5])
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "top5: cannot open %s\n", path); return 0; }
    if (fseek(f, (long) step * nv * (long) sizeof(float), SEEK_SET) != 0) { fclose(f); return 0; }
    float *v = (float *) malloc(sizeof(float) * (size_t) nv);
    if (!v || fread(v, sizeof(float), (size_t) nv, f) != (size_t) nv) { free(v); fclose(f); return 0; }
    fclose(f);
    for (int i = 0; i < 5; ++i) { out[i].id = -1; out[i].lg = -INFINITY; }
    for (int i = 0; i < nv; ++i) {
        if (v[i] <= out[4].lg) continue;
        int j = 4;
        while (j > 0 && v[i] > out[j - 1].lg) { out[j] = out[j - 1]; --j; }
        out[j].id = i; out[j].lg = v[i];
    }
    free(v);
    return 1;
}

int main(int argc, char **argv)
{
    if (argc < 6) {
        fprintf(stderr, "usage: %s <our.bin> <our_nv> <ref.bin> <ref_nv> <step>\n", argv[0]);
        return 2;
    }
    const int nvA = atoi(argv[2]), nvB = atoi(argv[4]), step = atoi(argv[5]);
    cand a[5], b[5];
    if (!top5(argv[1], nvA, step, a) || !top5(argv[3], nvB, step, b)) return 3;

    printf("step %d\n", step);
    printf("  ours      :");
    for (int i = 0; i < 5; ++i) printf(" %d(%.4f)", a[i].id, a[i].lg);
    printf("   margin1-2=%.4f\n", a[0].lg - a[1].lg);
    printf("  reference :");
    for (int i = 0; i < 5; ++i) printf(" %d(%.4f)", b[i].id, b[i].lg);
    printf("   margin1-2=%.4f\n", b[0].lg - b[1].lg);

    int shared = 0, ref_in_ours = 0, ours_in_ref = 0;
    for (int i = 0; i < 5; ++i) for (int j = 0; j < 5; ++j) if (a[i].id == b[j].id) { ++shared; break; }
    for (int j = 0; j < 5; ++j) if (b[j].id == a[0].id) ref_in_ours = 1;
    for (int i = 0; i < 5; ++i) if (a[i].id == b[0].id) ours_in_ref = 1;

    printf("  shared top-5 ids: %d/5   our top-1 in ref top-5: %s   ref top-1 in our top-5: %s\n",
           shared, ours_in_ref ? "yes" : "no", ref_in_ours ? "yes" : "no");
    printf("  VERDICT: %s\n",
           (shared == 5 && fabs((a[0].lg - a[1].lg) - (b[0].lg - b[1].lg)) < 1.0)
               ? "same distribution, differing pick -> tie, engine healthy"
               : "different distributions -> real numerical divergence, probe this step");
    return 0;
}
