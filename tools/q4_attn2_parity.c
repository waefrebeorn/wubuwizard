// q4_attn2_parity.c -- attention over more than one key: softmax, the q.k scale, the causal mask and the GQA broadcast.
//
// Position 0 tests everything except the attention itself, because softmax over a single key is 1 and the output is just v. Position 1
// of a two-token prompt is the smallest case that exercises the score, the mask and the normalisation together.
//
// Inputs are the reference's own post-rope Qcur and Kcur plus Vcur, so this compares attention arithmetic and nothing else. The scale is
// printed for two candidates -- 1/sqrt(head_dim) (16 here) and 1 (no scaling) -- because a missing scale still yields a plausible
// softmax and would only show up as a wrong output magnitude.
//
// Build: make q4_attn2_parity
// Usage: ./q4_attn2_parity <refdir> <layer> <pos> <n_head> <n_kv> <head_dim>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

static float *ldref(const char *d, const char *n, int64_t *nn)
{
    char p[512]; snprintf(p, sizeof p, "%s/%s.f32", d, n);
    FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "missing %s\n", p); return NULL; }
    fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
    float *o = malloc((size_t) z);
    if (fread(o, 1, (size_t) z, f) != (size_t) z) { fclose(f); free(o); return NULL; }
    fclose(f); *nn = z / 4; return o;
}

static void cmp(const char *w, const float *a, const float *b, int64_t n)
{
    double sa = 0, sb = 0, sab = 0; float mx = 0;
    for (int64_t i = 0; i < n; ++i) {
        sa += (double) a[i] * a[i]; sb += (double) b[i] * b[i]; sab += (double) a[i] * b[i];
        if (fabsf(a[i] - b[i]) > mx) mx = fabsf(a[i] - b[i]);
    }
    printf("%-30s our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%9.6f\n", w,
           sqrt(sa / n), sqrt(sb / n), (double) mx, sab / sqrt(sa * sb + 1e-30));
}

int main(int argc, char **argv)
{
    if (argc < 7) { fprintf(stderr, "usage: %s <refdir> <layer> <pos> <n_head> <n_kv> <head_dim>\n", argv[0]); return 2; }
    const char *dir = argv[1];
    const int il = atoi(argv[2]), pos = atoi(argv[3]);
    const int nh = atoi(argv[4]), nkv = atoi(argv[5]), hd = atoi(argv[6]);

    char fn[128];
    int64_t nq = 0, nk = 0, nv = 0, np = 0;
    snprintf(fn, sizeof fn, "Qcur_L%d_0", il);          float *q = ldref(dir, fn, &nq);
    snprintf(fn, sizeof fn, "Kcur_L%d_1", il);          float *k = ldref(dir, fn, &nk);   /* counter 1 = post-rope */
    snprintf(fn, sizeof fn, "Vcur_L%d_0", il);          float *v = ldref(dir, fn, &nv);
    snprintf(fn, sizeof fn, "attn_pregate_L%d_0", il);  float *ref = ldref(dir, fn, &np);
    if (!q || !k || !v || !ref) return 2;
    if (nq < (int64_t) (pos + 1) * nh * hd) { fprintf(stderr, "Qcur too short\n"); return 2; }

    const float *qp = q + (int64_t) pos * nh * hd;
    const float *rp = ref + (int64_t) pos * nh * hd;
    const int kv_group = nh / nkv;

    for (int variant = 0; variant < 2; ++variant) {
        const float scale = variant == 0 ? 1.0f / sqrtf((float) hd) : 1.0f;
        float *out = calloc((size_t) nh * hd, sizeof(float));
        for (int h = 0; h < nh; ++h) {
            const int kv = h / kv_group;
            /* scores against every key at or before `pos` (causal) */
            float sc[64];
            for (int j = 0; j <= pos && j < 64; ++j) {
                const float *kj = k + (int64_t) j * nkv * hd + (int64_t) kv * hd;
                double d = 0;
                for (int i = 0; i < hd; ++i) d += (double) qp[(size_t) h * hd + i] * kj[i];
                sc[j] = (float) d * scale;
            }
            float mx = sc[0];
            for (int j = 1; j <= pos; ++j) if (sc[j] > mx) mx = sc[j];
            double sum = 0;
            for (int j = 0; j <= pos; ++j) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
            for (int j = 0; j <= pos; ++j) sc[j] = (float) (sc[j] / sum);
            for (int j = 0; j <= pos; ++j) {
                const float *vj = v + (int64_t) j * nkv * hd + (int64_t) kv * hd;
                for (int i = 0; i < hd; ++i) out[(size_t) h * hd + i] += sc[j] * vj[i];
            }
        }
        cmp(variant == 0 ? "attn pos: scale 1/sqrt(256)" : "attn pos: scale 1 (control)", out, rp, (int64_t) nh * hd);
        if (variant == 0) {
            /* the weights themselves, so a right answer for the wrong reason is visible */
            int h0 = 0, kv0 = 0 / kv_group;
            for (int j = 0; j <= pos && j < 8; ++j) {
                const float *kj = k + (int64_t) j * nkv * hd + (int64_t) kv0 * hd;
                double d = 0;
                for (int i = 0; i < hd; ++i) d += (double) qp[(size_t) h0 * hd + i] * kj[i];
                printf("  head 0 vs key %d: q.k = %.4f (scaled %.4f)\n", j, d, d / sqrt((double) hd));
            }
        }
        free(out);
    }
    return 0;
}
