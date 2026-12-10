/* gpu_res_layer.c -- all-layer expert residency: fill the arena once with every expert slice of the model, then run a
 * whole MoE layer straight out of it and report milliseconds per layer.
 *
 * Every offset comes from gguf_reader (data_blob_offset + data_offset), never from arithmetic done by hand: an earlier probe
 * read a tensor 2240 bytes early because its offset was hand-computed, which cost a day of parity hunting.
 *
 * usage: gpu_res_layer <gguf> [layer] [iters] [n_experts]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "gguf_reader.h"

extern int wubu_cuda_res_pool_init(unsigned long long bytes);
extern void *wubu_cuda_res_pool_put(long long ident, const void *h, unsigned long long bytes);
extern void *wubu_cuda_res_pool_get(long long ident, unsigned long long *bytes);
extern int wubu_cuda_res_pool_stats(unsigned long long *cap, unsigned long long *used, int *count);
extern void wubu_cuda_res_pool_free(void);
extern int wubu_cuda_lane_submit(int ty, long long ident, const void *w, unsigned long long wbytes,
                                 const float *x, int K, float *y, int n_out);
extern int wubu_cuda_lane_join(void);
extern int wubu_cuda_lane_upload_iq2xs(const void *grid_512_u64, const void *signs_128);
extern const void *wubu_vecdot_iq2_xs_grid(void);
extern int wubu_cuda_upload_iq1s(const void *grid);
extern const uint64_t *gguf_get_iq1s_grid(void);
extern const void *wubu_vecdot_iq2_xs_signs(void);

#define MAXL 64
typedef struct { int ty; int K; int nout; int nexp; long long base; size_t eb; const unsigned char *p; } ten;

static int find(gguf_ctx *g, const char *name, ten *t)
{
    gguf_tensor_info *ti = gguf_find_tensor(g, name);
    if (!ti) return -1;
    t->ty = ti->ggml_type;
    t->K = (int) ti->dims[0];
    t->nout = (int) ti->dims[1];
    t->nexp = (ti->n_dims > 2) ? (int) ti->dims[2] : 1;
    const long long elems = (long long) t->K * t->nout;
    const long long raw = gguf_raw_size(t->ty, elems);
    if (raw <= 0) return -2;
    t->eb = (size_t) raw;                     /* bytes of ONE expert matrix */
    t->base = (long long) (g->data_blob_offset + ti->data_offset);
    t->p = (const unsigned char *) g->data_blob + ti->data_offset;
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s <gguf> [layer] [iters] [n_experts]\n", argv[0]); return 2; }
    const int layer = (argc > 2) ? atoi(argv[2]) : 0;
    const int iters = (argc > 3) ? atoi(argv[3]) : 20;
    int nex = (argc > 4) ? atoi(argv[4]) : 8;

    gguf_ctx *g = gguf_open(argv[1]);
    if (!g) { fprintf(stderr, "open failed\n"); return 2; }
    gguf_buffer_data(g);                        /* returns nonzero on success; the blob is the contract, not the code */
    if (!g->data_blob) { fprintf(stderr, "buffer failed\n"); return 2; }
    printf("data blob at %llu, %zu bytes\n", (unsigned long long) g->data_blob_offset, g->data_blob_size);

    ten gu[MAXL], dn[MAXL];
    int nl = 0;
    unsigned long long total = 0;
    for (int l = 0; l < MAXL; ++l) {
        char a[128], b[128];
        snprintf(a, sizeof a, "blk.%d.ffn_gate_up_exps.weight", l);
        snprintf(b, sizeof b, "blk.%d.ffn_down_exps.weight", l);
        if (find(g, a, &gu[nl]) != 0 || find(g, b, &dn[nl]) != 0) break;
        if (gu[nl].nexp != dn[nl].nexp) { fprintf(stderr, "layer %d expert count differs\n", l); break; }
        total += (unsigned long long) gu[nl].eb * gu[nl].nexp + (unsigned long long) dn[nl].eb * dn[nl].nexp;
        ++nl;
    }
    printf("layers %d, expert bytes %.2f GB\n", nl, (double) total / 1e9);
    if (layer >= nl) { fprintf(stderr, "layer out of range\n"); return 2; }
    if (nex > gu[(layer < 0) ? 0 : layer].nexp) nex = gu[(layer < 0) ? 0 : layer].nexp;   /* layer -1 means every layer */

    if (wubu_cuda_res_pool_init(total + (256ULL << 20)) != 0) { fprintf(stderr, "pool init failed\n"); return 2; }
    for (int l = 0; l < nl; ++l) {
        for (int e = 0; e < gu[l].nexp; ++e) {
            const long long ig = gu[l].base + (long long) gu[l].eb * e;
            const long long id = dn[l].base + (long long) dn[l].eb * e;
            if (!wubu_cuda_res_pool_put(ig, gu[l].p + (size_t) gu[l].eb * e, gu[l].eb)) { fprintf(stderr, "put gu l%d e%d\n", l, e); return 3; }
            if (!wubu_cuda_res_pool_put(id, dn[l].p + (size_t) dn[l].eb * e, dn[l].eb)) { fprintf(stderr, "put dn l%d e%d\n", l, e); return 3; }
        }
    }
    unsigned long long cap = 0, used = 0; int cnt = 0;
    wubu_cuda_res_pool_stats(&cap, &used, &cnt);
    printf("arena: %d slabs, %.2f of %.2f GB resident\n", cnt, (double) used / 1e9, (double) cap / 1e9);

    {   /* type 17 needs its 4 KB grid on the card before any ty17 layer runs */
        const int trc = wubu_cuda_lane_upload_iq2xs(wubu_vecdot_iq2_xs_grid(), wubu_vecdot_iq2_xs_signs());
        if (trc != 0) { fprintf(stderr, "iq2xs tables upload rc=%d\n", trc); return 6; }
        const int irc = wubu_cuda_upload_iq1s(gguf_get_iq1s_grid());
        if (irc != 0) { fprintf(stderr, "iq1s grid upload rc=%d\n", irc); return 6; }
    }
    const int K1 = gu[0].K, NO1 = gu[0].nout, K2 = dn[0].K, NO2 = dn[0].nout;
    float *x1 = calloc((size_t) K1, sizeof(float));
    float *y1 = calloc((size_t) NO1 * nex, sizeof(float));
    float *y2 = calloc((size_t) NO2 * nex, sizeof(float));
    for (int i = 0; i < K1; ++i) x1[i] = (float) (0.01 * ((i * 7919) % 97) - 0.5);

    /* layer < 0 means: run EVERY layer in one process, which is what a token actually pays -- one pool fill, 24 layers. */
    const int lo = (layer < 0) ? 0 : layer;
    const int hi = (layer < 0) ? nl - 1 : layer;
    double total_ms = 0.0;
    int ran = 0, skipped = 0;
    struct timespec t0, t1;
    for (int L = lo; L <= hi; ++L) {
        /* warm: the first submit of a type takes the kernel-load path */
        for (int e = 0; e < nex; ++e)
            if (wubu_cuda_lane_submit(gu[L].ty, gu[L].base + (long long) gu[L].eb * e, gu[L].p, gu[L].eb, x1, K1, y1 + (size_t) NO1 * e, NO1) != 0) { fprintf(stderr, "gate_up ty%d rc\n", gu[L].ty); return 4; }
        wubu_cuda_lane_join();
        for (int e = 0; e < nex; ++e)
            if (wubu_cuda_lane_submit(dn[L].ty, dn[L].base + (long long) dn[L].eb * e, dn[L].p, dn[L].eb, y1, K2, y2 + (size_t) NO2 * e, NO2) != 0) { fprintf(stderr, "down ty%d rc\n", dn[L].ty); return 4; }
        wubu_cuda_lane_join();
        int nz = 0;
        for (long i = 0; i < (long) NO2 * nex; ++i) if (y2[i] != 0.0f) ++nz;
        if (nz == 0) { fprintf(stderr, "GATE: layer %d produced all-zero output -- not measuring\n", L); return 5; }
        {   /* PARITY: row 0 of expert 0 against the tree's own dequantiser. A fast number is worthless if the new lane case
             * is quietly computing something else -- exactly what a missing table does. */
            float *tmp = malloc((size_t) K1 * sizeof(float));
            gguf_dequantize(gu[L].p, gu[L].ty, (int64_t) K1, tmp);
            double ref = 0.0;
            for (int i = 0; i < K1; ++i) ref += (double) tmp[i] * (double) x1[i];
            const double got = (double) y1[0];
            const double rel = (fabs(ref) > 1e-9) ? fabs(got - ref) / fabs(ref) : 0.0;
            printf("  parity gu row0: gpu %.6f ref %.6f rel %.2e %s\n", got, ref, rel, rel < 2e-2 ? "OK" : "MISMATCH");
            if (!(rel < 2e-2)) return 7;
            free(tmp);
        }

        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int it = 0; it < iters; ++it) {
            for (int e = 0; e < nex; ++e) {
                const int rc = wubu_cuda_lane_submit(gu[L].ty, gu[L].base + (long long) gu[L].eb * e, gu[L].p, gu[L].eb, x1, K1, y1 + (size_t) NO1 * e, NO1);
                if (rc != 0) { fprintf(stderr, "layer %d gu e%d ty%d rc=%d (it=%d)\n", L, e, gu[L].ty, rc, it); return 4; }
            }
            wubu_cuda_lane_join();
            for (int e = 0; e < nex; ++e) {
                const int rc = wubu_cuda_lane_submit(dn[L].ty, dn[L].base + (long long) dn[L].eb * e, dn[L].p, dn[L].eb, y1, K2, y2 + (size_t) NO2 * e, NO2);
                if (rc != 0) { fprintf(stderr, "layer %d dn e%d ty%d rc=%d (it=%d)\n", L, e, dn[L].ty, rc, it); return 4; }
            }
            wubu_cuda_lane_join();
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double ms = ((double) (t1.tv_sec - t0.tv_sec) * 1e3 + (double) (t1.tv_nsec - t0.tv_nsec) / 1e6) / iters;
        total_ms += ms;
        ++ran;
        if (layer >= 0 || L % 6 == 0) printf("layer %2d: gu ty%-2d dn ty%-2d  %.3f ms\n", L, gu[L].ty, dn[L].ty, ms);
    }
    printf("ran %d layers, skipped %d;  total %.2f ms/token of MoE\n", ran, skipped, total_ms);
    if (ran) {
        const double per = total_ms / ran;
        printf("mean %.3f ms/layer;  all 24 layers at that mean = %.2f ms -> %.1f tok/s MoE ceiling\n",
               per, per * nl, 1000.0 / (per * nl));
    }
    wubu_cuda_res_pool_free();
    gguf_close(g);
    return 0;
}
