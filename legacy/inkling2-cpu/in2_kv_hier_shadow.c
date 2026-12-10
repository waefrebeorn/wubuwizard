/* in2_kv_hier_shadow.c -- G16 shadow wiring: compute KV block tiers live
 * (read-only) so the hierarchy metadata path runs in the real engine
 * without changing attention. Env IN2_KV_HIER=1 enables; solve runs once
 * per process at the first successful forward end. Scores are per-(visit,
 * block) key energy. Budget (tier-0 units) from IN2_KV_HIER_BUDGET,
 * default entries/4. Prints tier histogram; touches no engine state. */
#include "wubu_inkling2_kv_hier.h"   /* also brings in wubu_inkling2_kv.h */
#include "wubu_kv_table.h"
#include "wubu_kv_dualslot.h"
#include "wubu_kv_semigroup.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Query snapshots for the IN2_KV_HIER_QCMP equivalence probe (set from in2_sliding.c),
 * one slot per visit: the probe needs each full-attention visit's OWN query. */
#define WUBU_QSNAP_MAXVISIT 128
static float *g_qsnap[WUBU_QSNAP_MAXVISIT];
static int g_qsnap_ok[WUBU_QSNAP_MAXVISIT];   /* visits whose layer fn snapshots (sliding only today) */
static int g_qsnap_cap, g_qsnap_hd, g_qsnap_nh;
void in2_kv_hier_set_query(const float *q, int qdim, int hd, int nh, int visit)
{
    static pthread_mutex_t qsnap_mtx = PTHREAD_MUTEX_INITIALIZER;
    if (visit < 0 || visit >= WUBU_QSNAP_MAXVISIT) return;
    pthread_mutex_lock(&qsnap_mtx);   /* layer bodies run under OMP: serialize snapshot stores */
    if (!g_qsnap[0] || qdim > g_qsnap_cap) {
        for (int i = 0; i < WUBU_QSNAP_MAXVISIT; ++i) free(g_qsnap[i]);
        for (int i = 0; i < WUBU_QSNAP_MAXVISIT; ++i) g_qsnap[i] = (float *) malloc(sizeof(float) * (size_t) qdim);
        if (!g_qsnap[0]) { pthread_mutex_unlock(&qsnap_mtx); return; }
        g_qsnap_cap = qdim;
    }
    if (g_qsnap[visit]) { memcpy(g_qsnap[visit], q, sizeof(float) * (size_t) qdim); g_qsnap_ok[visit] = 1; }
    g_qsnap_hd = hd; g_qsnap_nh = nh;
    pthread_mutex_unlock(&qsnap_mtx);
}

/* Relative-bias snapshots (per visit, [NH][EXT]) for the QBIAS probe terms. */
static float *g_bias[WUBU_QSNAP_MAXVISIT];
static int g_bias_cap, g_bias_nh, g_bias_ext;
void in2_kv_hier_set_bias(const float *bias, int nh, int ext, int visit)
{
    static pthread_mutex_t bias_mtx = PTHREAD_MUTEX_INITIALIZER;
    if (visit < 0 || visit >= WUBU_QSNAP_MAXVISIT) return;
    const int need = nh * ext;
    pthread_mutex_lock(&bias_mtx);
    if (need > g_bias_cap) {
        for (int i = 0; i < WUBU_QSNAP_MAXVISIT; ++i) free(g_bias[i]);
        for (int i = 0; i < WUBU_QSNAP_MAXVISIT; ++i) g_bias[i] = (float *) malloc(sizeof(float) * (size_t) need);
        if (!g_bias[0]) { pthread_mutex_unlock(&bias_mtx); return; }
        g_bias_cap = need;
    }
    if (g_bias[visit]) memcpy(g_bias[visit], bias, sizeof(float) * (size_t) need);
    g_bias_nh = nh; g_bias_ext = ext;
    pthread_mutex_unlock(&bias_mtx);
}

/* Persistent parent-slot store (rebuilt each solve): per visit, the composed K/V slot
 * rows + mass-weighted centers + a per-position cold bitmap. The experiment wiring
 * (IN2_KV_HIER_WIRE) reads this; the shadow solve itself never mutates engine state. */
typedef struct { float *K, *V, *ctr, *mass; unsigned char *cold; int nslots, cap_pos; } hier_par_t;
static hier_par_t g_par[WUBU_QSNAP_MAXVISIT];
static void hier_par_clear_all(void)
{
    for (int i = 0; i < WUBU_QSNAP_MAXVISIT; ++i) {
        free(g_par[i].K); free(g_par[i].V); free(g_par[i].ctr); free(g_par[i].mass); free(g_par[i].cold);
        memset(&g_par[i], 0, sizeof g_par[i]);
    }
}

/* Wired-read accessor: 1 if parent slots exist for this visit (built by the last compose). */
int in2_kv_hier_parents(int visit, const float **K, const float **V, const float **ctr,
                        const float **mass,
                        int *nslots, const unsigned char **cold, int *cap_pos, int dim)
{
    if (visit < 0 || visit >= WUBU_QSNAP_MAXVISIT) return 0;
    hier_par_t *hp = &g_par[visit];
    if (!hp->K || !hp->V || !hp->cold || hp->nslots <= 0) return 0;
    (void) dim;   /* stride is the solve-time kv dim; caller verified kdim matches */
    *K = hp->K; *V = hp->V; *ctr = hp->ctr; *mass = hp->mass; *nslots = hp->nslots; *cold = hp->cold; *cap_pos = hp->cap_pos;
    return 1;
}

void in2_kv_hier_shadow(void)
{
    if (!getenv("IN2_KV_HIER")) return;
    static int last_solved = -32;   /* n_stored at last solve; re-solve each time KV grows a block (sentinel: first solve always runs) */
    int visit = -1, pos0 = 0;
    in2_kv_t *kv = in2_kv_current(&visit, &pos0);
    if (kv && kv->n_stored < last_solved + 32) return;   /* CB=32 below: no new block since last solve */
    last_solved = kv ? kv->n_stored : last_solved;
    if (!kv || !kv->k || kv->q8 || kv->f16) {
        fprintf(stderr, "KVHIER shadow: cache not f32 (q8=%d f16=%d k=%p) -- skipped\n",
                kv ? kv->q8 : -1, kv ? kv->f16 : -1, kv ? (void *) kv->k : NULL);
        return;
    }
    enum { CB = 32 };
    wubu_kv_table_t t;
    if (wubu_kv_table_init(&t, CB) != 0) { fprintf(stderr, "KVHIER shadow: table init failed\n"); return; }
    int skipped_visits = 0;
    for (int v = 0; v < kv->n_visit; ++v) {
        const int rows_cap = kv->cap ? kv->cap[v] : kv->n_pos_cap;
        const int filled = kv->n_stored < rows_cap ? kv->n_stored : rows_cap;
        /* two-pass: never-written visits (full layers bypass g_kv) read as zero rows;
         * entering them pollutes the tier histogram -- skip zero-energy visits entirely */
        double be[512];
        const int nb = filled / CB + 1;
        if (nb > 512) continue;
        double venergy = 0.0;
        for (int b0 = 0, bi = 0; b0 < filled; b0 += CB, ++bi) {
            const int bn = filled - b0 < CB ? filled - b0 : CB;
            double e = 0.0;
            for (int p = b0; p < b0 + bn; ++p) {
                const float *row = in2_kv_k(kv, v, p);
                if (!row) continue;
                double s2 = 0.0;
                for (int d = 0; d < kv->dim; ++d) s2 += (double) row[d] * row[d];
                e += s2;
            }
            be[bi] = bn ? e / bn : 0.0;
            venergy += e;
        }
        if (venergy <= 0.0) { ++skipped_visits; if (getenv("IN2_KV_HIER_DBG")) fprintf(stderr, "KVHIER skipv visit=%d cap=%d filled=%d\n", v, rows_cap, filled); continue; }
        for (int b0 = 0, bi = 0; b0 < filled; b0 += CB, ++bi) {
            const int bn = filled - b0 < CB ? filled - b0 : CB;
            const int idx = wubu_kv_table_add(&t, v, b0 / CB, be[bi]);
            if (idx >= 0) t.e[idx].filled = bn;
        }
    }
    /* Default budget entries/16 (was /4: exactly tier-q cost, so the solve degenerated to
     * all-q and no parents ever formed -- hierarchy invisible by default). /16 forces an
     * s16/s64 mix so parents exist for the probe/wire; IN2_KV_HIER_BUDGET overrides. */
    double budget = (double) t.n / 16.0;
    { const char *b = getenv("IN2_KV_HIER_BUDGET"); if (b) budget = atof(b); }
    static const double costs[4] = { 1.0, 0.25, 1.0 / 16.0, 1.0 / 64.0 };
    static const double utils[4] = { 1.0, 0.85, 0.50, 0.20 };
    const int rc = wubu_kv_table_solve(&t, budget, costs, utils);
    if (rc != 0) {
        fprintf(stderr, "KVHIER shadow: solve failed rc=%d (entries=%d)\n", rc, t.n);
    } else {
        int hist[4] = { 0, 0, 0, 0 };
        for (int i = 0; i < t.n; ++i) hist[t.e[i].tier]++;
        /* Sched-A parent estimate: cold (tier>=2) entries per visit group into
         * G-sized parents (G by normalized visit depth: 16 in [0.55,0.90], else 32). */
        int parents = 0;
        for (int v = 0; v < kv->n_visit; ++v) {
            int cold = 0;
            for (int i = 0; i < t.n; ++i)
                if (t.e[i].layer == v && t.e[i].tier >= 2) ++cold;
            parents += cold / wubu_kv_sched_a_group(v, kv->n_visit);
        }
        fprintf(stderr, "KVHIER shadow: entries=%d budget=%.1f tiers raw=%d q=%d s16=%d s64=%d parents~%d pos0=%d n_stored=%d skipv=%d\n",
                t.n, budget, hist[0], hist[1], hist[2], hist[3], parents, pos0, kv->n_stored, skipped_visits);
        /* IN2_KV_HIER_COMPOSE: actually compose Sched-A parents from live f32 rows
         * (mass/convex core; DC layer stays unit-tested -- engine keys here are
         * post-conv rows whose RoPE stage is the attention read path's concern). */
        if (getenv("IN2_KV_HIER_COMPOSE") || getenv("IN2_KV_HIER_WIRE")) {
            hier_par_clear_all();   /* store rebuilt per solve */
            int npar = 0, linked = 0;
            double maxerr = 0.0;
            for (int v = 0; v < kv->n_visit; ++v) {
                const int Gv = wubu_kv_sched_a_group(v, kv->n_visit);
                int cold[512];
                int nc = 0;
                for (int i = 0; i < t.n && nc < 512; ++i)
                    if (t.e[i].layer == v && t.e[i].tier >= 2 && t.e[i].filled == CB) cold[nc++] = i;
                for (int base = 0; base + Gv <= nc; base += Gv) {
                    wubu_dualslot_t ch[32];
                    int okc = 1;
                    for (int c = 0; c < Gv; ++c) {
                        const int bi = t.e[cold[base + c]].block_idx;
                        float lg[CB];
                        for (int i = 0; i < CB; ++i) {
                            const float *row = in2_kv_k(kv, v, bi * CB + i);
                            double e = 0.0;
                            if (row) for (int d = 0; d < kv->dim; ++d) e += (double) row[d] * row[d];
                            lg[i] = (float) (0.05 * e);
                        }
                        if (wubu_dualslot_compute(lg, CB, 1.0, &ch[c]) != 0) okc = 0;
                    }
                    if (okc) {
                        float *pp1 = (float *) malloc(sizeof(float) * (size_t) Gv * CB);
                        float *pp2 = (float *) malloc(sizeof(float) * (size_t) Gv * CB);
                        double M1, M2;
                        if (pp1 && pp2 && wubu_kv_semigroup_compose(ch, Gv, pp1, pp2, &M1, &M2) == 0) {
                            const double err = fabs(M1 + M2 - (double) Gv * CB);
                            if (err > maxerr) maxerr = err;
                            ++npar;
                            /* persist slot rows for the wired read path */
                            {   hier_par_t *hp = &g_par[v];
                                const int need_pos = kv->n_stored + CB;
                                if (!hp->cold) { hp->cold = (unsigned char *) calloc((size_t) need_pos, 1); hp->cap_pos = hp->cold ? need_pos : 0; }
                                else if (need_pos > hp->cap_pos) {
                                    unsigned char *nc2 = (unsigned char *) realloc(hp->cold, (size_t) need_pos);
                                    if (nc2) { memset(nc2 + hp->cap_pos, 0, (size_t) (need_pos - hp->cap_pos)); hp->cold = nc2; hp->cap_pos = need_pos; }
                                }
                                float *nK = (float *) realloc(hp->K, sizeof(float) * (size_t) (hp->nslots + 2) * (size_t) kv->dim);
                                float *nV = (float *) realloc(hp->V, sizeof(float) * (size_t) (hp->nslots + 2) * (size_t) kv->dim);
                                float *nC = (float *) realloc(hp->ctr, sizeof(float) * (size_t) (hp->nslots + 2));
                                float *nM = (float *) realloc(hp->mass, sizeof(float) * (size_t) (hp->nslots + 2));
                                if (nK && nV && nC && nM) {
                                    hp->K = nK; hp->V = nV; hp->ctr = nC; hp->mass = nM;
                                    float *tgtK[2] = { hp->K + (size_t) hp->nslots * kv->dim, hp->K + (size_t) (hp->nslots + 1) * kv->dim };
                                    float *tgtV[2] = { hp->V + (size_t) hp->nslots * kv->dim, hp->V + (size_t) (hp->nslots + 1) * kv->dim };
                                    const float *ws2[2] = { pp1, pp2 };
                                    const double Ms2[2] = { M1, M2 };
                                    hp->mass[hp->nslots] = (float) Ms2[0];
                                    hp->mass[hp->nslots + 1] = (float) Ms2[1];
                                    memset(tgtK[0], 0, sizeof(float) * (size_t) kv->dim); memset(tgtK[1], 0, sizeof(float) * (size_t) kv->dim);
                                    memset(tgtV[0], 0, sizeof(float) * (size_t) kv->dim); memset(tgtV[1], 0, sizeof(float) * (size_t) kv->dim);
                                    hp->ctr[hp->nslots] = 0.0f; hp->ctr[hp->nslots + 1] = 0.0f;
                                    for (int c = 0; c < Gv; ++c) {
                                        const int bi2 = t.e[cold[base + c]].block_idx;
                                        for (int i2 = 0; i2 < CB; ++i2) {
                                            const int pos = bi2 * CB + i2;
                                            if (pos < hp->cap_pos) hp->cold[pos] = 1;
                                            const float *kr = in2_kv_k(kv, v, pos);
                                            const float *vr = in2_kv_v(kv, v, pos);
                                            if (!kr || !vr) continue;
                                            const float w1 = (float) (ws2[0][(size_t) c * CB + i2] / Ms2[0]);
                                            const float w2 = (float) (ws2[1][(size_t) c * CB + i2] / Ms2[1]);
                                            hp->ctr[hp->nslots] += w1 * (float) pos;
                                            hp->ctr[hp->nslots + 1] += w2 * (float) pos;
                                            for (int d2 = 0; d2 < kv->dim; ++d2) {
                                                tgtK[0][d2] += w1 * kr[d2]; tgtK[1][d2] += w2 * kr[d2];
                                                tgtV[0][d2] += w1 * vr[d2]; tgtV[1][d2] += w2 * vr[d2];
                                            }
                                        }
                                    }
                                    hp->nslots += 2;
                                }
                            }
                            /* drive the table state machine: parent entry + PARENTED links */
                            const int pe = wubu_kv_table_add(&t, v, -1, 0.0);
                            if (pe >= 0) {
                                wubu_kv_table_parent(&t, pe, cold + base, Gv);
                                if (t.e[cold[base]].state == WUBU_KV_PARENTED) ++linked;
                            }
                        }
                        free(pp1); free(pp2);
                    }
                    for (int c = 0; c < Gv; ++c) wubu_dualslot_free(&ch[c]);
                }
            }
            fprintf(stderr, "KVHIER compose: parents=%d linked=%d max_mass_err=%.3g\n", npar, linked, maxerr);
            /* exercise promote: highest-score PARENTED leaf -> RAW, parent MASKED, siblings LEAF */
            int best = -1;
            for (int i = 0; i < t.n; ++i)
                if (t.e[i].state == WUBU_KV_PARENTED && (best < 0 || t.e[i].score > t.e[best].score)) best = i;
            /* IN2_KV_HIER_QCMP: parent-attention vs full-attention cosine on the live query
             * (keys only -- rel-bias excluded on BOTH sides; full-attn visits only, v%6==5). */
            if (getenv("IN2_KV_HIER_QCMP")) {
                for (int v = 0; v < kv->n_visit; ++v) {
                const float *qsnap_v = g_qsnap_ok[v] ? g_qsnap[v] : NULL;
                if (!qsnap_v) continue;
                const int HD = g_qsnap_hd, NHq = g_qsnap_nh;
                const int NKV = HD > 0 ? kv->dim / HD : 0;
                const int GQA = NKV > 0 ? NHq / NKV : 0;
                const int Pcap = (v < 48) ? 8192 : 1024;   /* full visits monotonic; sliding are 1024-rings */
                const int P = kv->n_stored < Pcap ? kv->n_stored : Pcap;
                const int p0 = kv->n_stored - P;   /* absolute window: ring slots older than this fail the pos-tag check (NULL reads) */
                if (v < kv->n_visit && NKV > 0 && GQA > 0 && P >= 64) {
                    /* parent slots from cold groups (same grouping as compose above) */
                    const int Gv = wubu_kv_sched_a_group(v, kv->n_visit);
                    int coldid[512]; int nc2 = 0;
                    for (int i = 0; i < t.n && nc2 < 512; ++i)
                        if (t.e[i].layer == v && t.e[i].tier >= 2 && t.e[i].filled == CB) coldid[nc2++] = i;
                    /* raw token set: blocks NOT cold-parented (tier<2) */
                    char *israw = (char *) calloc((size_t) P, 1);
                    for (int i = 0; i < t.n; ++i) {
                        if (t.e[i].layer != v) continue;
                        if (t.e[i].tier < 2)
                            for (int tt = t.e[i].block_idx * CB; tt < t.e[i].block_idx * CB + t.e[i].filled; ++tt)
                                if (tt >= p0 && tt - p0 < P) israw[tt - p0] = 1;
                    }
                    for (int i = 0; i + Gv <= nc2; i += Gv)
                        for (int c = 0; c < Gv; ++c) {
                            const int bi = t.e[coldid[i + c]].block_idx;
                            for (int tt = bi * CB; tt < bi * CB + CB; ++tt)
                                if (tt >= p0 && tt - p0 < P) israw[tt - p0] = 0;
                        }
                    const int nslots_max = nc2 / (Gv > 0 ? Gv : 1) * 2 + 2;
                    float *slot_ctr = (float *) calloc((size_t) nslots_max, sizeof(float));   /* mass-weighted centers */
                    const int use_bias = getenv("IN2_KV_HIER_QBIAS") && g_bias[v] && g_bias_nh == NHq;
                    float *PK = (float *) calloc((size_t) nslots_max * (size_t) kv->dim, sizeof(float));
                    float *PV = (float *) calloc((size_t) nslots_max * (size_t) kv->dim, sizeof(float));
                    int nslots = 0;
                    if (PK && PV) {
                        for (int base = 0; base + Gv <= nc2; base += Gv) {
                            wubu_dualslot_t ch[32]; int okc = 1;
                            for (int c = 0; c < Gv && okc; ++c) {
                                const int bi = t.e[coldid[base + c]].block_idx;
                                float lg[CB];
                                for (int i2 = 0; i2 < CB; ++i2) {
                                    const float *row = in2_kv_k(kv, v, bi * CB + i2);
                                    double e = 0.0;
                                    if (row) for (int d = 0; d < kv->dim; ++d) e += (double) row[d] * row[d];
                                    lg[i2] = (float) (0.05 * e);
                                }
                                if (wubu_dualslot_compute(lg, CB, 1.0, &ch[c]) != 0) okc = 0;
                            }
                            if (okc) {
                                float *pw1 = (float *) malloc(sizeof(float) * (size_t) Gv * CB);
                                float *pw2 = (float *) malloc(sizeof(float) * (size_t) Gv * CB);
                                double M1, M2;
                                if (pw1 && pw2 && wubu_kv_semigroup_compose(ch, Gv, pw1, pw2, &M1, &M2) == 0 && M1 > 0 && M2 > 0) {
                                    float *tgtK[2] = { PK + (size_t) nslots * kv->dim, PK + (size_t) (nslots + 1) * kv->dim };
                                    float *tgtV[2] = { PV + (size_t) nslots * kv->dim, PV + (size_t) (nslots + 1) * kv->dim };
                                    const float *ws[2] = { pw1, pw2 };
                                    const double Ms[2] = { M1, M2 };
                                    for (int c = 0; c < Gv; ++c) {
                                        const int bi = t.e[coldid[base + c]].block_idx;
                                        for (int i2 = 0; i2 < CB; ++i2) {
                                            if (bi * CB + i2 < p0 || bi * CB + i2 >= p0 + P) continue;   /* wrapped-out rows read NULL */
                                            const float *kr = in2_kv_k(kv, v, bi * CB + i2);
                                            const float *vr = in2_kv_v(kv, v, bi * CB + i2);
                                            if (!kr || !vr) continue;
                                            const float w1 = (float) (ws[0][(size_t) c * CB + i2] / Ms[0]);
                                            const float w2 = (float) (ws[1][(size_t) c * CB + i2] / Ms[1]);
                                            slot_ctr[nslots] += w1 * (float) (bi * CB + i2);
                                            slot_ctr[nslots + 1] += w2 * (float) (bi * CB + i2);
                                            for (int d = 0; d < kv->dim; ++d) {
                                                tgtK[0][d] += w1 * kr[d]; tgtK[1][d] += w2 * kr[d];
                                                tgtV[0][d] += w1 * vr[d]; tgtV[1][d] += w2 * vr[d];
                                            }
                                        }
                                    }
                                    nslots += 2;
                                }
                                free(pw1); free(pw2);
                            }
                            for (int c = 0; c < Gv; ++c) wubu_dualslot_free(&ch[c]);
                        }
                    }
                    /* per-query-head cosine(full, parented) -- softmax over raw tokens (+) parent slots */
                    double csum = 0.0, cmin = 1e9, dbg_nf0 = -1, dbg_np0 = -1, dbg_mx = 0; int dbg_nk = 0, dbg_nv = 0; double dbg_qn = 0; int cn = 0, nprom = 0;
                    int cold_tok = 0, raw_tok = 0;
                    for (int tt = 0; tt < P; ++tt) { if (israw[tt]) ++raw_tok; else ++cold_tok; }
                    float *scores = (float *) malloc(sizeof(float) * (size_t) (P + nslots_max + 1));
                    if (scores) {
                        const double sc = 1.0 / sqrt((double) HD);
                        for (int qh = 0; qh < NHq; ++qh) {
                            const int h = qh / GQA;
                            const float *qq = qsnap_v + (size_t) qh * HD;
                            float of[512], op[512];
                            for (int d = 0; d < HD; ++d) { of[d] = 0.0f; op[d] = 0.0f; }
                            /* full */
                            const int pos_q = p0 + P - 1;
                            double mx = -1e30;
                            for (int tt = p0; tt < p0 + P; ++tt) {
                                const float *kr = in2_kv_k(kv, v, tt);
                                if (!kr) continue;
                                if (qh == 0) ++dbg_nk;
                                double dt = 0.0;
                                for (int d = 0; d < HD; ++d) dt += (double) qq[d] * kr[h * HD + d];
                                if (use_bias) { int dist = pos_q - tt; if (dist >= g_bias_ext) dist = g_bias_ext - 1; if (dist < 0) dist = 0; dt += g_bias[v][(size_t) qh * g_bias_ext + dist] / sc; }
                                scores[tt - p0] = (float) (dt * sc);
                                if (scores[tt - p0] > mx) mx = scores[tt - p0];
                            }
                            double sum = 0.0;
                            for (int tt = p0; tt < p0 + P; ++tt) {
                                const float *vr = in2_kv_v(kv, v, tt);
                                if (!vr) continue;
                                if (qh == 0) ++dbg_nv;
                                const double w = exp((double) scores[tt - p0] - mx);
                                sum += w;
                                for (int d = 0; d < HD; ++d) of[d] += (float) (w * vr[h * HD + d]);
                            }
                            if (sum > 0) for (int d = 0; d < HD; ++d) of[d] = (float) (of[d] / sum);
                            /* parented: raw tokens + slots, one softmax */
                            int ns2 = 0;
                            for (int tt = p0; tt < p0 + P; ++tt) if (israw[tt - p0]) {
                                const float *kr = in2_kv_k(kv, v, tt);
                                if (!kr) continue;
                                double dt = 0.0;
                                for (int d = 0; d < HD; ++d) dt += (double) qq[d] * kr[h * HD + d];
                                if (use_bias) { int dist = pos_q - tt; if (dist >= g_bias_ext) dist = g_bias_ext - 1; if (dist < 0) dist = 0; dt += g_bias[v][(size_t) qh * g_bias_ext + dist] / sc; }
                                scores[ns2++] = (float) (dt * sc);
                            }
                            const int raw_n = ns2;
                            for (int s2 = 0; s2 < nslots; ++s2) {
                                double dt = 0.0;
                                for (int d = 0; d < HD; ++d) dt += (double) qq[d] * PK[(size_t) s2 * kv->dim + h * HD + d];
                                if (use_bias) { int dist = pos_q - (int) (slot_ctr[s2] + 0.5f); if (dist >= g_bias_ext) dist = g_bias_ext - 1; if (dist < 0) dist = 0; dt += g_bias[v][(size_t) qh * g_bias_ext + dist] / sc; }
                                if (!getenv("IN2_KV_HIER_NO_LSE") && g_par[v].mass && g_par[v].mass[s2] > 1.0f) dt += logf(g_par[v].mass[s2]) / sc;
                                scores[ns2++] = (float) (dt * sc);
                            }
                            mx = -1e30;
                            for (int i3 = 0; i3 < ns2; ++i3) if (scores[i3] > mx) mx = scores[i3];
                            sum = 0.0;
                            for (int tt = p0, ri = 0; tt < p0 + P; ++tt) if (israw[tt - p0]) {
                                const float *vr = in2_kv_v(kv, v, tt);
                                if (!vr) { ++ri; continue; }
                                const double w = exp((double) scores[ri++] - mx);
                                sum += w;
                                for (int d = 0; d < HD; ++d) op[d] += (float) (w * vr[h * HD + d]);
                            }
                            for (int s2 = 0; s2 < nslots; ++s2) {
                                const double w = exp((double) scores[raw_n + s2] - mx);
                                sum += w;
                                for (int d = 0; d < HD; ++d) op[d] += (float) (w * PV[(size_t) s2 * kv->dim + h * HD + d]);
                            }
                            if (sum > 0) for (int d = 0; d < HD; ++d) op[d] = (float) (op[d] / sum);
                            double dot = 0.0, nf = 0.0, np2 = 0.0;
                            for (int d = 0; d < HD; ++d) { dot += (double) of[d] * op[d]; nf += (double) of[d] * of[d]; np2 += (double) op[d] * op[d]; }
                            if (qh == 0) { dbg_nf0 = nf; dbg_np0 = np2; dbg_mx = mx; for (int d = 0; d < HD; ++d) dbg_qn += (double) qq[d] * qq[d]; }
                            const double cs = (nf > 0 && np2 > 0) ? dot / sqrt(nf * np2) : 0.0;
                            csum += cs; if (cs < cmin) cmin = cs; ++cn; if (cs < 0.99) ++nprom;
                        }
                        if (nslots > 0)
                            fprintf(stderr, "KVHIER qcmp%s: visit=%d P=%d parents=%d cos_mean=%.4f cos_min=%.4f (%d heads) prom99=%d/%d raw=%d cold=%d nf0=%.3g np0=%.3g mx=%.3g nk=%d nv=%d qn=%.3g\n", use_bias ? "b" : "",
                                    v, P, nslots, cn ? csum / cn : 0.0, cn ? cmin : 0.0, cn, nprom, cn, raw_tok, cold_tok, dbg_nf0, dbg_np0, dbg_mx, dbg_nk, dbg_nv, dbg_qn);
                    }
                    free(scores); free(PK); free(PV); free(israw); free(slot_ctr);
                }
                }   /* for full visits */
            }
            if (best >= 0 && wubu_kv_table_promote(&t, best) == 0) {
                int masked = 0, leaves = 0;
                for (int i = 0; i < t.n; ++i) {
                    if (t.e[i].state == WUBU_KV_MASKED) ++masked;
                    if (t.e[i].state == WUBU_KV_LEAF) ++leaves;
                }
                fprintf(stderr, "KVHIER promote: leaf=%d -> RAW (tier=%d) masked_parents=%d leaf_siblings=%d\n",
                        best, t.e[best].tier, masked, leaves);
            }
        }
    }
    wubu_kv_table_free(&t);
}
