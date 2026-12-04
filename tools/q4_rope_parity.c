// q4_rope_parity.c -- Qwen4's IMRoPE, isolated: our rotation applied to the reference's own pre-rope q, compared to its post-rope q.
//
// The architecture rotates only the first `rope.dimension_count` = 64 of each 256-dim head (sections [11,11,10,0] = 32 pairs, and for
// text all four position rows of mRoPE are the same index, so it reduces to a single position). At position 0 this is the identity,
// which is why every earlier attention check passed without touching it -- RoPE needs position >= 1 to be exercised at all.
//
// Two pair layouts are plausible and cannot be told apart by reading a mode constant: interleaved (2i, 2i+1) and NeoX halves
// (i, i + 32). Both are computed and printed; the reference's numbers choose.
//
// Build: make q4_rope_parity
// Usage: ./q4_rope_parity <refdir> <layer> <position> <n_head> <head_dim> <rope_dim>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#define FREQ_BASE 10000000.0f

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
    printf("%-26s our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%9.6f\n", w,
           sqrt(sa / n), sqrt(sb / n), (double) mx, sab / sqrt(sa * sb + 1e-30));
}

/* interleaved: pair i rotates (x[2i], x[2i+1]) by pos * theta_i.
 * halves:      pair i rotates (x[i], x[i + rope_dim/2]) -- NeoX. */
static void rope_head(const float *x, float *y, int pos, int hd, int rd, int halves)
{
    memcpy(y, x, (size_t) hd * sizeof(float));
    const int np = rd / 2;
    for (int i = 0; i < np; ++i) {
        const float theta = powf(FREQ_BASE, -(float) i / (float) np);
        const float ang = (float) pos * theta;
        const float c = cosf(ang), s = sinf(ang);
        const int a = halves ? i : 2 * i;
        const int b = halves ? i + np : 2 * i + 1;
        y[a] = x[a] * c - x[b] * s;
        y[b] = x[a] * s + x[b] * c;
    }
}

int main(int argc, char **argv)
{
    if (argc < 7) { fprintf(stderr, "usage: %s <refdir> <layer> <pos> <n_head> <head_dim> <rope_dim>\n", argv[0]); return 2; }
    const char *dir = argv[1];
    const int il = atoi(argv[2]), pos = atoi(argv[3]);
    const int nh = atoi(argv[4]), hd = atoi(argv[5]), rd = atoi(argv[6]);

    char fn[128];
    snprintf(fn, sizeof fn, "Qcur_normed_L%d_0", il);
    int64_t n_pre = 0, n_post = 0;
    float *pre = ldref(dir, fn, &n_pre);
    snprintf(fn, sizeof fn, "Qcur_L%d_0", il);
    float *post = ldref(dir, fn, &n_post);
    if (!pre || !post) return 2;
    const int64_t per = (int64_t) nh * hd;
    if (n_pre < (int64_t) (pos + 1) * per) { fprintf(stderr, "not enough positions in pre (%lld)\n", (long long) n_pre); return 2; }

    const float *src = pre + (int64_t) pos * per;
    const float *ref = post + (int64_t) pos * per;

    for (int halves = 0; halves < 2; ++halves) {
        float *y = malloc((size_t) per * sizeof(float));
        for (int h = 0; h < nh; ++h) rope_head(src + (size_t) h * hd, y + (size_t) h * hd, pos, hd, rd, halves);
        cmp(halves ? "neox halves (i, i+32)" : "interleaved (2i, 2i+1)", y, ref, per);
        free(y);
    }
    /* and, as a control, that the untouched tail really is untouched: a rope over the full head would move dims 64.. */
    {
        float *y = malloc((size_t) per * sizeof(float));
        for (int h = 0; h < nh; ++h) rope_head(src + (size_t) h * hd, y + (size_t) h * hd, pos, hd, hd, 0);
        cmp("control: full-head rope", y, ref, per);
        free(y);
    }
    return 0;
}
