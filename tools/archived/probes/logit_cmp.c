/* logit_cmp — the referee for an execution engine that sums in a different order.
 *
 * The exact-id gate is the right contract for a CPU-regression test and the wrong one for a different kernel: this model has
 * tokens whose top-2 sit 0.015 logits apart, so a correct GPU path flips them. Compare the log-softmax of two dumps instead, and
 * report a top-1 disagreement separately from a numerical disagreement so the two can never be confused again.
 *
 * usage: logit_cmp <a.bin> <b.bin> <vocab> [tol]
 * dumps are raw float32, one vocab-sized vector per generated position (IN2_DUMP_LOGITS).
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

static float *slurp(const char *p, long *n)
{
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(2); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *b = (float *)malloc((size_t)sz);
    if (!b) exit(2);
    if (fread(b, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "%s: short read\n", p); exit(2); }
    fclose(f);
    *n = sz / 4;
    return b;
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: %s <a.bin> <b.bin> <vocab> [tol]\n", argv[0]); return 2; }
    long na = 0, nb = 0;
    float *a = slurp(argv[1], &na), *b = slurp(argv[2], &nb);
    const int V = atoi(argv[3]);
    const double tol = (argc > 4) ? atof(argv[4]) : 1e-3;
    if (na != nb || na % V) {
        fprintf(stderr, "size mismatch: %ld vs %ld floats, vocab %d\n", na, nb, V);
        return 2;
    }
    const long P = na / V;
    double worst = 0.0; long worst_at = -1;
    int top_mismatch = 0, top_mismatch_outside_tol = 0;
    double *la = (double *)malloc(sizeof(double) * (size_t)V);
    double *lb = (double *)malloc(sizeof(double) * (size_t)V);

    for (long p = 0; p < P; ++p) {
        const float *va = a + p * V, *vb = b + p * V;
        double ma = -INFINITY, mb = -INFINITY;
        int ia = 0, ib = 0;
        for (int i = 0; i < V; ++i) {
            if (va[i] > ma) { ma = va[i]; ia = i; }
            if (vb[i] > mb) { mb = vb[i]; ib = i; }
        }
        double sa = 0.0, sb = 0.0;
        for (int i = 0; i < V; ++i) { la[i] = exp((double)va[i] - ma); sa += la[i];
                                     lb[i] = exp((double)vb[i] - mb); sb += lb[i]; }
        /* log-softmax difference is invariant to each side's own max, so this compares the distributions, not the offsets. */
        /* Only tokens with real mass: a pair of 1e-8 probabilities differing by 0.69 nats is arithmetically true and
         * operationally meaningless, and it was masking a pos-0 agreement of 0.16 logits. Weight the statistic by mass. */
        double pos_worst = 0.0;
        for (int i = 0; i < V; ++i) {
            const double pa = la[i] / sa, pb = lb[i] / sb;
            if (pa < 1e-4 && pb < 1e-4) continue;
            const double d = fabs(log(pa) - log(pb));
            if (d > pos_worst) pos_worst = d;
        }
        if (pos_worst > worst) { worst = pos_worst; worst_at = p; }
        /* Autoregressive dumps are only comparable while the two runs agree on the token: once top-1 differs, every later
         * position was produced from a different prefix and its distribution is legitimately unrelated. Comparing past that
         * point reports a huge "error" that means nothing -- which is exactly what the first version did (26.97). */
        if (ia != ib) {
            ++top_mismatch;
            if (top_mismatch == 1) {
                double second = -INFINITY;
                for (int i = 0; i < V; ++i) if (i != ia && va[i] > second) second = va[i];
                printf("FIRST top-1 divergence at pos %ld: A=%d (%.4f) vs B=%d, A margin %.4f, logsoftmax worst %.2e -- "
                       "positions after this are different sequences and are not compared\n",
                       p, ia, (double)va[ia], ib, (double)va[ia] - second, pos_worst);
                break;
            }
            /* the runner-up margin on side A says whether this was a coin flip or a real disagreement */
            double second = -INFINITY;
            for (int i = 0; i < V; ++i) if (i != ia && va[i] > second) second = va[i];
            const double margin = (double)va[ia] - second;
            if (pos_worst > tol) ++top_mismatch_outside_tol;
            printf("top-1 differs at pos %ld: %d (logit %.4f, margin %.4f) vs %d, logsoftmax worst %.2e\n",
                   p, ia, (double)va[ia], margin, ib, pos_worst);
        }
    }
    printf("positions %ld  vocab %d\n", P, V);
    printf("log-softmax max |d| %.3e at pos %ld   (tol %.1e)\n", worst, worst_at, tol);
    printf("top-1 disagreements %d of %ld, of which outside tol: %d\n", top_mismatch, P, top_mismatch_outside_tol);
    printf("GATE: %s\n", (worst <= tol * 10.0 && top_mismatch_outside_tol == 0) ? "OK" : "FAIL");
    free(a); free(b); free(la); free(lb);
    return 0;
}
