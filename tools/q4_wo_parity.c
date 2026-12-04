// q4_wo_parity.c -- the attention output projection, isolated: Wo @ (attn_gated) against the reference's attn_output.
//
// The reference emits `attn_gated` (attention output scaled by sigmoid(gate)) and `attn_output` (that tensor through Wo) with nothing
// between them, so this comparison contains no residual, no hyper-connection and no attention: it is one matvec and its layout.
// Layer 0 never exercised this -- it is a linear-attention layer and uses ssm_out instead of wo -- so layers 3, 7, ... are the only
// places this weight is used at all.
//
// Build: make q4_wo_parity
// Usage: ./q4_wo_parity <shard1.gguf> <refdir> <layer> <n_pos>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "gguf_reader.h"

#define NE 2048
#define ATTN_OUT_DIM 4096

static float *ldref(const char *d, const char *n, int64_t *nn)
{
    char p[512]; snprintf(p, sizeof p, "%s/%s.f32", d, n);
    FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "missing %s\n", p); return NULL; }
    fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
    float *o = malloc((size_t) z);
    if (fread(o, 1, (size_t) z, f) != (size_t) z) { fclose(f); free(o); return NULL; }
    fclose(f); *nn = z / 4; return o;
}

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: %s <shard1> <refdir> <layer> <n_pos>\n", argv[0]); return 2; }
    const int il = atoi(argv[3]), npos = atoi(argv[4]);
    gguf_ctx *c = gguf_open(argv[1]);
    if (!c || !gguf_buffer_data(c)) { fprintf(stderr, "gguf open failed\n"); return 2; }

    char nm[128];
    snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", il);
    gguf_tensor_info *t = gguf_find_tensor(c, nm);
    if (!t) { fprintf(stderr, "missing %s\n", nm); return 2; }
    const int64_t nw = t->dims[0] * t->dims[1];
    float *Wo = malloc((size_t) nw * sizeof(float));
    if (!gguf_read_tensor_f32(c, t, Wo, nw)) { fprintf(stderr, "dequant failed\n"); return 2; }
    printf("%s: %lld x %lld\n", nm, (long long) t->dims[0], (long long) t->dims[1]);

    int64_t ng = 0, no = 0;
    char fn[128];
    snprintf(fn, sizeof fn, "attn_gated_L%d_0", il);  float *g = ldref(argv[2], fn, &ng);
    snprintf(fn, sizeof fn, "attn_output_L%d_0", il); float *ref = ldref(argv[2], fn, &no);
    if (!g || !ref) return 2;
    if (ng < (int64_t) npos * ATTN_OUT_DIM || no < (int64_t) npos * NE) { fprintf(stderr, "short inputs\n"); return 2; }

    double sa = 0, sb = 0, sab = 0; float mx = 0;
    for (int p = 0; p < npos; ++p) {
        const float *x = g + (int64_t) p * ATTN_OUT_DIM;
        const float *r = ref + (int64_t) p * NE;
        for (int o = 0; o < NE; ++o) {
            const float *row = Wo + (size_t) o * ATTN_OUT_DIM;
            double acc = 0;
            for (int i = 0; i < ATTN_OUT_DIM; ++i) acc += (double) row[i] * x[i];
            const float y = (float) acc;
            sa += (double) y * y; sb += (double) r[o] * r[o]; sab += (double) y * r[o];
            if (fabsf(y - r[o]) > mx) mx = fabsf(y - r[o]);
        }
    }
    const int64_t n = (int64_t) npos * NE;
    printf("attn_output (Wo @ attn_gated)  our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%9.6f\n",
           sqrt(sa / n), sqrt(sb / n), (double) mx, sab / sqrt(sa * sb + 1e-30));
    return 0;
}
