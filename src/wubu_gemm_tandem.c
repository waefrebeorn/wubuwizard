/* wubu_gemm_tandem.c -- the tandem split of one quantised GEMM over both engines.
 *
 * WHY this exists: our GPU lane substitutes one GEMV at a time into a CPU-driven step, so the host blocks on the card and the
 * card blocks on the host -- neither is ever busy at the same time, and measured whole-step gain was 6 %. Row ranges are
 * independent, so the honest fix is not a faster kernel but a split: the card takes rows [0,g), the host takes [g,n_out), both
 * start at once, and the call costs the larger of the two instead of the sum.
 *
 * WHY a pthread and not an OpenMP section: wubu_iq_rows() runs its own OpenMP region, and nesting a parallel region inside a
 * section is exactly the fork/join cost this file is trying to avoid. One plain thread for the card's share, the caller's own
 * thread for the host's share, one join.
 */
#include "wubu_gemm_tandem.h"
#include "wubu_iq_c11.h"
#include "gguf_reader.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Weak: a CPU-only build has no definition and this resolves to NULL, so the split degrades to "all host" instead of failing. */
extern int wubu_cuda_resident_q8_nt(long long ident, const void *w, unsigned long long wbytes,
                                    const float *x, int nt, int K, float *y, int n_out) __attribute__((weak));

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

typedef struct {
    const void *w;
    unsigned long long wbytes;
    const float *x;
    int nt, K, n_out;
    float *y;
    double t;
    int rc;
} gpu_job;

static void *gpu_share(void *arg)
{
    gpu_job *j = (gpu_job *) arg;
    const double t0 = now_s();
    j->rc = wubu_cuda_resident_q8_nt((long long) (size_t) j->w, j->w, j->wbytes, j->x, j->nt, j->K, j->y, j->n_out);
    j->t = now_s() - t0;
    return NULL;
}

int wubu_gemm_tandem_available(void) { return wubu_cuda_resident_q8_nt ? 1 : 0; }

int wubu_gemm_tandem_q8_nt(int ty, const void *w, size_t rb, int n_in, int n_out,
                           const float *X, int nt, float *Y, double gpu_frac,
                           wubu_gemm_tandem_stats *st)
{
    if (st) memset(st, 0, sizeof(*st));
    if (!w || !X || !Y || n_in <= 0 || n_out <= 0 || nt < 1 || nt > 16) return 0;
    if (ty != 8 || (n_in % gguf_block_elems(GGML_TYPE_Q8_K)) != 0) return 0;                 /* proven for Q8_0 activations on 256-wide blocks */
    if (!wubu_cuda_resident_q8_nt) return 0;                    /* CPU-only build: the caller keeps its own path */

    const double t_all = now_s();

    /* Activations are quantised once and shared: quantising them twice would hand the host a job the card already did. */
    const int nblk = n_in / gguf_block_elems(GGML_TYPE_Q8_K);
    block_q8_K *qa = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nblk * (size_t) nt);
    if (!qa) return 0;
    for (int t = 0; t < nt; ++t) quantize_row_q8_K(X + (size_t) t * n_in, qa + (size_t) t * nblk, n_in);

    /* gpu_frac >= 0.999 means "the card takes the whole GEMM" -- no split, which the probe shows is the right choice whenever
     * the host is not already saturated (0.20 ms on the card vs 0.86 ms on eight host threads for K=2304,N=1472,nt=8). */
    if (gpu_frac >= 0.999) {
        gpu_job all;
        all.w = w; all.wbytes = (unsigned long long) rb * (unsigned long long) n_out;
        all.x = X; all.nt = nt; all.K = n_in; all.n_out = n_out; all.y = Y; all.t = 0; all.rc = -1;
        gpu_share(&all);
        free(qa);
        if (st) { st->gpu_rows = all.rc == 0 ? n_out : 0; st->cpu_rows = 0; st->gpu_s = all.t; st->cpu_s = 0; st->wall_s = now_s() - t_all; }
        return all.rc == 0 ? 1 : 0;
    }
    int g = (int) ((double) n_out * (gpu_frac < 0 ? 0.5 : gpu_frac));
    g = (g / 8) * 8;                                            /* rows are independent; 8 keeps both sides above launch cost */
    if (g < 8) g = 8;
    if (g > n_out - 8) g = (n_out - 8) / 8 * 8;
    if (g < 8) { free(qa); return 0; }                          /* too small to split: caller runs it whole */

    const int cpu_rows = n_out - g;
    const uint8_t *w8 = (const uint8_t *) w;

    /* The card's share: rows [0,g) of the same buffer, same slot identity, so nothing is copied twice. */
    gpu_job jb;
    jb.w = w; jb.wbytes = (unsigned long long) rb * (unsigned long long) g;
    jb.x = X; jb.nt = nt; jb.K = n_in; jb.n_out = g; jb.y = Y; jb.t = 0; jb.rc = -1;

    pthread_t th;
    const int have_thread = (pthread_create(&th, NULL, gpu_share, &jb) == 0);

    /* The host's share runs on this thread, at once, without waiting for the card. */
    const void **ap = (const void **) malloc(sizeof(void *) * (size_t) nt);
    float **op = (float **) malloc(sizeof(float *) * (size_t) nt);
    const double t_cpu0 = now_s();
    if (ap && op) {
        for (int t = 0; t < nt; ++t) { ap[t] = qa + (size_t) t * nblk; op[t] = Y + (size_t) t * n_out + g; }
        wubu_iq_rows(ty, w8 + (size_t) g * rb, rb, n_in, ap, nt, op, 0, cpu_rows);
    }
    const double cpu_s = now_s() - t_cpu0;
    free(ap); free(op); free(qa);

    if (have_thread) pthread_join(th, NULL);
    else { gpu_share(&jb); }

    if (st) {
        st->gpu_rows = jb.rc == 0 ? g : 0;
        st->cpu_rows = have_thread || jb.rc == 0 ? cpu_rows : cpu_rows;
        st->gpu_s = jb.t;
        st->cpu_s = cpu_s;
        st->wall_s = now_s() - t_all;
    }
    /* jb.rc != 0 means the card declined; its rows are then unwritten, so the caller must not trust Y and has to fall back. */
    return jb.rc == 0 ? 1 : 0;
}


/* ---------------------------------------------------------------------------------------------------------
 * Genuine token-batched q8_0 GEMM.
 *
 * wubu_gemm_tandem_q8_nt takes an `nt` but loops the token dimension OUTSIDE the weight read, so sixteen rows
 * cost sixteen slab streams -- measured with tools/moe_grouped_probe: 2.676 ms for 16 rows versus 2.789 ms for
 * sixteen separate calls, i.e. 1.04x. This function is the same arithmetic with the loops the right way
 * round: for each output row, each 32-value weight block is decoded ONCE and dotted against every token's
 * activation slice, so weight traffic is per-call rather than per-token.
 *
 * Layout: w is q8_0 (2-byte f16 scale + 32 int8 per 32 values), X is [nt][n_in] fp32, Y is [nt][n_out] fp32,
 * written (not accumulated) so callers need no zeroing contract.
 * --------------------------------------------------------------------------------------------------------- */
static float wgt_q8_0_scale(const unsigned char *blk)
{
    const unsigned short h = (unsigned short) (blk[0] | ((unsigned short) blk[1] << 8));
    const int e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) return (float) m * (1.0f / 16777216.0f);
    if (e == 31) return 0.0f;                       /* never propagate a NaN into a whole row */
    const float f = 1.0f + (float) m / 1024.0f;
    int sh = e - 15;
    float r = f;
    while (sh > 0) { r *= 2.0f; --sh; }
    while (sh < 0) { r *= 0.5f; ++sh; }
    return r;
}

int wubu_gemm_q8_0_rows(const void *w, int64_t rb, int n_in, int n_out,
                        const float *X, int nt, float *Y)
{
    if (!w || !X || !Y || n_in <= 0 || n_out <= 0 || nt <= 0 || nt > 64) return 0;
    if ((n_in % 32) != 0) return 0;
    const int nb = n_in / 32;
    if ((int64_t) nb * Q8_0_BLOCK_SIZE > rb + 1) return 0;
    float acc[64];
    const unsigned char *base = (const unsigned char *) w;
    for (int r = 0; r < n_out; ++r) {
        const unsigned char *row = base + (int64_t) r * rb;
        for (int t = 0; t < nt; ++t) acc[t] = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const unsigned char *blk = row + (int64_t) b * Q8_0_BLOCK_SIZE;
            const float d = wgt_q8_0_scale(blk);
            const signed char *q = (const signed char *) (blk + 2);
            float qf[32];
            for (int i = 0; i < 32; ++i) qf[i] = (float) q[i];   /* decode ONCE for all tokens */
            for (int t = 0; t < nt; ++t) {
                const float *x = X + (size_t) t * (size_t) n_in + (size_t) b * 32u;
                float dot = 0.0f;
                for (int i = 0; i < 32; ++i) dot += qf[i] * x[i];
                acc[t] += d * dot;
            }
        }
        for (int t = 0; t < nt; ++t) Y[(size_t) t * (size_t) n_out + (size_t) r] = acc[t];
    }
    return 1;
}
