/* oracle_diff.c -- zero-tolerance parity check against the recorded float64 oracle.
 *
 * Reads two raw dumps and reports, per position, max|dlogprob| and top-1 agreement:
 *   argv[1] engine logits   float32, n_pos x n_vocab_padded (C order)
 *   argv[2] oracle logprobs float64, n_pos x n_vocab (C order)
 *   argv[3] n_pos
 *   argv[4] n_vocab         (oracle width; engine rows may be padded wider)
 *   argv[5] tolerance       (|dlogprob| bound, e.g. 1e-4)
 *
 * The engine emits logits and the oracle emits log-probs, so the comparison applies log-softmax here, in double,
 * over the oracle's vocabulary width. Exit 1 if any position exceeds the tolerance or disagrees on the argmax.
 *
 * No numpy, no python: a gate that needs a specific interpreter is a gate that silently stops running.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static int cmp_pos(const char *eng_path, const char *ref_path, int n_pos, int n_vocab, double tol)
{
    FILE *fe = fopen(eng_path, "rb");
    FILE *fr = fopen(ref_path, "rb");
    if (!fe || !fr) { fprintf(stderr, "oracle_diff: cannot open inputs\n"); return 1; }

    long eng_w = 0;
    if (fseek(fe, 0, SEEK_END) != 0) return 1;
    eng_w = ftell(fe);
    if (eng_w <= 0) return 1;
    fseek(fe, 0, SEEK_SET);
    eng_w /= (long)sizeof(float) * (long)n_pos;   /* engine row width, padded */
    if (eng_w < n_vocab) {
        fprintf(stderr, "oracle_diff: engine width %ld < oracle width %d\n", eng_w, n_vocab);
        return 1;
    }

    float *eng = (float *)malloc((size_t)eng_w * sizeof(float) * (size_t)n_pos);
    double *ref = (double *)malloc((size_t)n_vocab * sizeof(double) * (size_t)n_pos);
    if (!eng || !ref) { fprintf(stderr, "oracle_diff: oom\n"); return 1; }
    if (fread(eng, sizeof(float), (size_t)eng_w * (size_t)n_pos, fe) != (size_t)eng_w * (size_t)n_pos) return 1;
    if (fread(ref, sizeof(double), (size_t)n_vocab * (size_t)n_pos, fr) != (size_t)n_vocab * (size_t)n_pos) return 1;
    fclose(fe); fclose(fr);

    double *lp = (double *)malloc((size_t)n_vocab * sizeof(double));
    if (!lp) return 1;
    int failed = 0;
    int agree = 0;
    double kl_sum = 0.0, p1_min = 1.0;
    for (int t = 0; t < n_pos; ++t) {
        const float *er = eng + (size_t)t * (size_t)eng_w;
        const double *rr = ref + (size_t)t * (size_t)n_vocab;
        double mx = -INFINITY;
        for (int v = 0; v < n_vocab; ++v) if ((double)er[v] > mx) mx = (double)er[v];
        double sum = 0.0;
        for (int v = 0; v < n_vocab; ++v) { lp[v] = (double)er[v] - mx; sum += exp(lp[v]); }
        const double lse = log(sum);
        double maxd = 0.0, meantot = 0.0;
        int ea = 0, ra = 0;
        for (int v = 0; v < n_vocab; ++v) {
            lp[v] -= lse;
            const double d = fabs(lp[v] - rr[v]);
            if (d > maxd) maxd = d;
            meantot += d;
            if (v == 0 || lp[v] > lp[ea]) ea = v;
            if (v == 0 || rr[v] > rr[ra]) ra = v;
        }
        /* Agreement, not just distance. A max|d| bound cannot say whether an approximation would have changed a
         * token: what licenses a lossy change (FP8 KV, a narrower drafter, a fused kernel) is the next-token
         * agreement against the full-precision reference and the confidence margin it was measured at. Reported
         * per position so one confident disagreement cannot hide inside a good average. */
        const double p1 = exp(rr[ra]);
        int rank = 0;
        double kl = 0.0;
        for (int v = 0; v < n_vocab; ++v) {
            if (lp[v] > lp[ra]) ++rank;               /* how many engine choices beat the oracle's */
            const double pr = exp(rr[v]);
            if (pr > 0.0) kl += pr * (rr[v] - lp[v]);
        }
        const int ok = (maxd <= tol) && (ea == ra);
        if (!ok) failed = 1;
        printf("PARITY pos %d max|d|=%.3e mean|d|=%.3e KL=%.2e p1=%.3f rank=%d argmax eng=%d oracle=%d %s\n",
               t, maxd, meantot / (double)n_vocab, kl, p1, rank, ea, ra, ok ? "MATCH" : "MISMATCH");
        agree += (ea == ra);
        kl_sum += kl;
        if (p1 < p1_min) p1_min = p1;
    }
    /* One summary line a human can gate on: how many positions agreed, the weakest margin among them, and the
     * mean KL. Their recipe reports the same two things (agreement vs reference; the reference's own self-agreement)
     * because that pair is what tells you whether an approximation is worth its memory. */
    printf("SUMMARY agreement %d/%d  mean KL=%.2e  reference top-1 p: min=%.3f\n",
           agree, n_pos, kl_sum / (double)n_pos, p1_min);
    free(eng); free(ref); free(lp);
    return failed;
}

int main(int argc, char **argv)
{
    if (argc < 6) {
        fprintf(stderr, "usage: %s <eng.f32> <oracle.f64> <n_pos> <n_vocab> <tol>\n", argv[0]);
        return 2;
    }
    return cmp_pos(argv[1], argv[2], atoi(argv[3]), atoi(argv[4]), atof(argv[5]));
}
