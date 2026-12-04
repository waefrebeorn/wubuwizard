/* wubu_q4_attn.c -- the full-attention block, implemented from the layouts that were measured, not assumed.
 *
 * See include/wubu_q4_attn.h for what each layout is and what the wrong alternative scores. The point of that list is that every
 * one of those mistakes produces plausible numbers (0.987, 0.975, 0.526) rather than an error, so the code states its choices.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "wubu_q4_attn.h"
#include "wubu_q4_ffn.h"      /* wubu_q4_mv -- one owner for the matvec */

#define Q4_EPS 1e-6f

size_t wubu_q4_attn_scratch(const wubu_q4_attn_t *a)
{
    const size_t ne = (size_t) a->n_head * a->hd * 2;   /* qg */
    return ne + (size_t) a->n_kv * a->hd * 2             /* k, v (this position) */
         + (size_t) a->n_head * a->hd * 3                 /* q, pregate, gate */
         + (size_t) (a->n_head * a->hd)                    /* gated */
         + 64;
}

static void rms_head(const float *x, const float *g, int hd, float *out)
{
    double ss = 0.0;
    for (int i = 0; i < hd; ++i) ss += (double) x[i] * x[i];
    const float inv = 1.0f / sqrtf((float) (ss / (double) hd) + Q4_EPS);
    for (int i = 0; i < hd; ++i) out[i] = x[i] * inv * g[i];
}

/* IMRoPE: NeoX halves over the first rope_dim dims of the head. */
static void rope_head(float *x, int pos, int hd, int rd, float base)
{
    const int np = rd / 2;
    for (int i = 0; i < np; ++i) {
        const float theta = powf(base, -(float) i / (float) np);
        const float ang = (float) pos * theta;
        const float c = cosf(ang), s = sinf(ang);
        const float a = x[i], b = x[i + np];
        x[i] = a * c - b * s;
        x[i + np] = a * s + b * c;
    }
    (void) hd;
}

int wubu_q4_attn_forward(const wubu_q4_attn_t *a, const float *x, int pos,
                         wubu_q4_attn_cache_t *cache, float *out, float *scratch,
                         float *q_out_opt, float *pregate_opt, float *gate_opt)
{
    if (!a || !x || !cache || !out || !scratch) return 0;
    if (a->n_head <= 0 || a->n_kv <= 0 || a->hd <= 0 || a->n_head % a->n_kv != 0) return 0;
    if (pos < 0 || pos >= cache->cap) return 0;

    const int qg_w = 2 * a->n_head * a->hd;
    const int kv_w = a->n_kv * a->hd;
    float *p = scratch;
    float *qg = p; p += qg_w;
    float *kk = p; p += kv_w;
    float *vv = p; p += kv_w;
    float *q  = p; p += a->n_head * a->hd;
    float *pre = p; p += a->n_head * a->hd;
    float *gt  = p; p += a->n_head * a->hd;
    float *gated = p;

    const int n_in = a->n_embd;

    wubu_q4_mv(a->wq, x, qg_w, n_in, qg);
    wubu_q4_mv(a->wk, x, kv_w, n_in, kk);
    wubu_q4_mv(a->wv, x, kv_w, n_in, vv);

    /* per-head interleaved [q | gate], then norm and rope */
    for (int h = 0; h < a->n_head; ++h) {
        float tmp[1024];
        if (a->hd > 1024) return 0;
        rms_head(qg + (size_t) h * 2 * a->hd, a->gq, a->hd, tmp);
        rope_head(tmp, pos, a->hd, a->rope_dim, a->rope_base);
        memcpy(q + (size_t) h * a->hd, tmp, (size_t) a->hd * sizeof(float));
        memcpy(gt + (size_t) h * a->hd, qg + (size_t) h * 2 * a->hd + a->hd, (size_t) a->hd * sizeof(float));
    }
    for (int h = 0; h < a->n_kv; ++h) {
        float tmp[1024];
        if (a->hd > 1024) return 0;
        rms_head(kk + (size_t) h * a->hd, a->gk, a->hd, tmp);
        rope_head(tmp, pos, a->hd, a->rope_dim, a->rope_base);
        memcpy(kk + (size_t) h * a->hd, tmp, (size_t) a->hd * sizeof(float));
    }

    memcpy(cache->k + (size_t) pos * kv_w, kk, (size_t) kv_w * sizeof(float));
    memcpy(cache->v + (size_t) pos * kv_w, vv, (size_t) kv_w * sizeof(float));
    if (cache->len < pos + 1) cache->len = pos + 1;

    const int group = a->n_head / a->n_kv;
    const float scale = 1.0f / sqrtf((float) a->hd);
    for (int h = 0; h < a->n_head; ++h) {
        const int kvi = h / group;          /* blocked broadcast, not h % n_kv */
        const float *qh = q + (size_t) h * a->hd;
        /* causal: every cached position at or before `pos` */
        const int n_vis = pos + 1;
        float *sc = malloc((size_t) n_vis * sizeof(float));
        if (!sc) return 0;
        float mx = -INFINITY;
        for (int j = 0; j < n_vis; ++j) {
            const float *kj = cache->k + (size_t) j * kv_w + (size_t) kvi * a->hd;
            double d = 0.0;
            for (int i = 0; i < a->hd; ++i) d += (double) qh[i] * kj[i];
            sc[j] = (float) d * scale;
            if (sc[j] > mx) mx = sc[j];
        }
        double sum = 0.0;
        for (int j = 0; j < n_vis; ++j) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
        for (int j = 0; j < n_vis; ++j) sc[j] = (float) (sc[j] / sum);
        for (int i = 0; i < a->hd; ++i) pre[(size_t) h * a->hd + i] = 0.0f;
        for (int j = 0; j < n_vis; ++j) {
            const float *vj = cache->v + (size_t) j * kv_w + (size_t) kvi * a->hd;
            for (int i = 0; i < a->hd; ++i) pre[(size_t) h * a->hd + i] += sc[j] * vj[i];
        }
        free(sc);
    }

    for (int i = 0; i < a->n_head * a->hd; ++i) gated[i] = pre[i] / (1.0f + expf(-gt[i]));
    wubu_q4_mv(a->wo, gated, a->n_embd, a->n_head * a->hd, out);

    if (q_out_opt)  memcpy(q_out_opt, q, (size_t) a->n_head * a->hd * sizeof(float));
    if (pregate_opt) memcpy(pregate_opt, pre, (size_t) a->n_head * a->hd * sizeof(float));
    if (gate_opt)   for (int i = 0; i < a->n_head * a->hd; ++i) gate_opt[i] = 1.0f / (1.0f + expf(-gt[i]));
    return 1;
}
