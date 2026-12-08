/* INKLING2 KV CACHE - storage layer.
 *
 * The forward pass currently recomputes the whole prefix on every decode step (24 layers x 3 loop passes over
 * every position), which makes generation O(n^2). This module holds the per-visit K/V that has to survive
 * between steps; the forward pass keeps computing everything until the read path lands, so nothing here is on
 * the hot path yet.
 *
 * Two things this model forces that a plain transformer cache does not:
 *
 * 1. PER VISIT, NOT PER LAYER. The middle 12 layers are re-run three times with the same weights but a
 *    different input, so each pass produces different K/V at the same position. A cache keyed by layer index
 *    would return the last pass's keys for all three. Visit index is therefore the identity.
 *
 * 2. CONV HISTORY. K and V each go through a 4-tap causal conv AFTER the projection, so producing K at
 *    position p needs the raw (pre-conv) K at p-1..p-3. Those raw rows are cached alongside the post-conv
 *    keys, or incremental decoding silently changes the first few keys of every step.
 *
 * Sliding layers never attend beyond `window` keys, so their rows live in a ring; full layers grow with the
 * context and are stored directly.
 *
 * C11 only, no allocation on the read path, no global state.
 */
#include "wubu_inkling2_kv.h"
#include "wubu_inkling2_kv_half.h"
#include "wubu_affinity.h"
#include "wubu_kv_q8.h"
#include "wubu_tqvec.h"
#include <stdio.h>
#include <math.h>

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* ---- f16 row codec ---------------------------------------------------------------------------------------------
 * The 1M cache is 69 GB at f32 and 17.5 GB at q8, and q8 loses the oracle at the fourth generated token. f16 rounds
 * every stored row through 11 bits of mantissa, kept the oracle 15/15 (IN2_KV_F16SIM), and halves the bytes -- so the
 * store is the same rounding with the row kept as a half rather than widened back into f32.
 *
 * The conversion runs once per row READ, and the attention loops call the accessor per (query, head, key), so this is
 * the hot path of the tier: F16C does 8 halves per instruction, and one runtime check picks the scalar form on a CPU
 * without it. Both forms produce the same bits (round-to-nearest-even on store, exact widening on read). */
/* The half codec is its own leaf (src/wubu_inkling2_kv_half.c, proven bit-exact by tools/f16_codec_probe.c):
 * this file owns the cache LAYOUT, that one owns the bit pattern. */

/* ---- the decoded-row scratch, one per THREAD -------------------------------------------------------------
 * A quantised tier cannot hand out a pointer into its store: the row has to be decoded somewhere. That "somewhere"
 * used to be a single float *kscr/vscr owned by the cache -- and the attention loops that consume it are OpenMP
 * parallel (fullseq.c:335/347 over tokens, fwd.c:4422 over heads), so eight threads decoded different keys into the
 * same 1024 floats. The symptom is not a crash: it reads as a precision loss that only appears under load, which is
 * exactly how a quantisation tier gets wrongly convicted. One row per thread, grown on demand. */
typedef struct { float *p; int cap; } in2_row_t;
static _Thread_local in2_row_t in2_tls_krow;
/* TurboQuant stores a NORMALISED row, and the scratch that held it was one malloc shared by the whole OpenMP team:
 * two threads encoding different positions at the same time overwrote each other's row, and the model returned NaN
 * logits (argmax of NaN is 0, so the gate saw twelve zero tokens). Same defect class as kscr/vscr before it, same fix:
 * the scratch is per-thread, because the readers and writers are a thread team. */
static _Thread_local in2_row_t in2_tls_encrow;
static _Thread_local in2_row_t in2_tls_vrow;

static float *in2_kv_rowbuf(in2_row_t *r, int dim)
{
    if (r->cap < dim) {
        float *p = (float *)realloc(r->p, sizeof(float) * (size_t)dim);
        if (!p) return NULL;
        r->p = p;
        r->cap = dim;
    }
    return r->p;
}

static int in2_kv_cap(const in2_kv_t *kv, int visit)
{
    return kv->cap ? kv->cap[visit] : kv->n_pos_cap;
}

static size_t in2_kv_off(const in2_kv_t *kv, int visit)
{
    return kv->off ? kv->off[visit] : (size_t)visit * (size_t)kv->n_pos_cap;
}

/* Ring within the visit's own capacity. A full-attention visit is sized to the context, so pos % cap == pos for every
 * position that exists; a sliding visit wraps inside its window. Uniform-capacity callers therefore behave exactly as
 * before, which is why this change cannot alter a single key. */
static int in2_kv_row_slot(const in2_kv_t *kv, int visit, int pos)
{
    const int cap = in2_kv_cap(kv, visit);
    if (cap <= 0) return pos;
    return pos % cap;
}

static int in2_kv_nstream_cfg(void);

int in2_kv_init(in2_kv_t *kv, int n_visit, int dim, int window, int n_pos_cap)
{
    if (!kv || n_visit <= 0 || dim <= 0 || n_pos_cap <= 0) return -1;
    int *rows = (int *)malloc((size_t)n_visit * sizeof(int));
    if (!rows) return -1;
    /* A window makes the ring the window, not the cap: the cap is only an upper bound on positions. That distinction
     * is the whole reason kv_selftest can store 10 positions into a 4-row ring. */
    for (int v = 0; v < n_visit; ++v) rows[v] = (window > 0 && window < n_pos_cap) ? window : n_pos_cap;
    const int rc = in2_kv_init_pervisit(kv, n_visit, dim, window, rows);
    if (rc == 0) kv->n_pos_max = n_pos_cap;
    free(rows);
    return rc;
}

size_t in2_kv_bytes(const in2_kv_t *kv)
{
    if (!kv || !kv->cap) return 0;
    size_t rows = 0;
    for (int v = 0; v < kv->n_visit; ++v) rows += (size_t)kv->cap[v];
    if (kv->tq) return rows * kv->rowq * 2u + rows * sizeof(float) * 2u;  /* codes + per-row norms */
    if (kv->f16) return rows * (size_t)kv->dim * sizeof(unsigned short) * 2u;
    if (kv->q8) return rows * kv->rowq * 2u;
    return rows * (size_t)kv->dim * sizeof(float) * 2u;
}

int in2_kv_init_pervisit(in2_kv_t *kv, int n_visit, int dim, int window, const int *rows)
{
    if (!kv || n_visit <= 0 || dim <= 0) return -1;
    memset(kv, 0, sizeof *kv);
    kv->n_visit = n_visit;
    kv->dim = dim;
    kv->window = window;

    kv->cap = (int *)malloc((size_t)n_visit * sizeof(int));
    kv->off = (size_t *)malloc((size_t)n_visit * sizeof(size_t));
    if (!kv->cap || !kv->off) { in2_kv_free(kv); return -1; }

    size_t total = 0;
    int maxcap = 0;
    for (int v = 0; v < n_visit; ++v) {
        /* NULL rows means the old uniform behaviour: every visit gets the same capacity (passed as n_pos_cap by
         * in2_kv_init, which forwards here with rows == NULL and cap 0 - see below). */
        kv->cap[v] = rows ? rows[v] : 0;
        if (kv->cap[v] <= 0) { free(kv->cap); free(kv->off); memset(kv, 0, sizeof *kv); return -1; }
        kv->off[v] = total;
        total += (size_t)kv->cap[v];
        if (kv->cap[v] > maxcap) maxcap = kv->cap[v];
    }
    kv->n_pos_cap = maxcap;
    kv->n_pos_max = maxcap;

    /* The cache is one allocation laid out visit by visit at the offsets just computed. Sizing it from the sum of the
     * per-visit rows is the entire point: a 1M context over 8 full visits plus 64 sliding visits costs
     * 8 x 1M x 1024 x 8 B = 68.7 GB in f32, against 603 GB for the uniform layout that in2_kv_init used to build. */
    const size_t elems = total * (size_t)dim;
    /* TurboQuant tier: 4-8 bits/coord, half the memory of q8_0 at 4 bits. Set q8=1 as well so every existing
     * "quantised" guard keeps working; tq != NULL is what distinguishes the two formats. */
    const char *tqe = getenv("IN2_KV_TQ");
    const size_t nrows = elems / (size_t)dim;
    kv->n_row_total = nrows;
    kv->kpostag = (int *)calloc(nrows, sizeof(int));
    kv->vpostag = (int *)calloc(nrows, sizeof(int));
    kv->ksnap = (float *)malloc(sizeof(float) * (size_t)in2_kv_nstream_cfg() * (size_t)n_visit * 3u * (size_t)dim);
    kv->vsnap = (float *)malloc(sizeof(float) * (size_t)in2_kv_nstream_cfg() * (size_t)n_visit * 3u * (size_t)dim);
    /* Measured with the f32 shadow check (IN2_TQ_VERIFY): a stored row has norm ~24.87 and quantising it at b=4
     * leaves 0.31-0.39 absolute error (1.6 %), which is enough to change greedy output on this model; at b=6 it is
     * ~0.12 (0.5 %) and the answer is correct. So clamp below 6 rather than emit a wrong answer. */
    if (tqe) {
        int bits = atoi(tqe);
        if (bits < 6) {
            static int warned_bits = 0;
            if (!warned_bits) {
                warned_bits = 1;
                fprintf(stderr, "%s%c", "[IN2_KV_TQ] fewer than 6 bits leaves ~1.6% row error, which changes greedy output on this model - using 6", 10);
            }
            bits = 6;
        }
        if (bits < 2) bits = 4;
        if (bits > 8) bits = 8;
        /* OPEN DEFECT: b=5 and b=8 produce wrong output in the ENGINE while the module round-trip is correct and
         * monotone at every width (worst max-err 0.002 at b=8, d=1024, 300 structured rows). Refuse rather than
         * emit wrong tokens; b=4/6/7 are verified to answer correctly. */
        /* OPEN DEFECT: b=5 and b=8 produce wrong output in the ENGINE while the module round-trip is correct and
         * monotone at every width (worst max-err 0.002 at b=8, d=1024, 300 structured rows). Clamp to a verified
         * width once, loudly, instead of refusing: refusing here crashed because init is called per visit. */
        /* TurboQuant tier. Correctness on this model is set by the row error, not by bit-width plumbing: a stored row
     * has norm ~24.87 and the f32 shadow check (IN2_TQ_VERIFY) shows b=4 leaves 0.31-0.39 absolute error (1.6 %),
     * which changes greedy output, while b=6 leaves ~0.12 (0.5 %) and the answer is correct. Hence the clamp below 6.
     * Earlier notes in this file blamed an unstable "memory-safety defect" for which widths worked; that was wrong -
     * the working set moved because the codebook changed between those builds. Reads match the shadow to within the
     * module's predicted quantisation error at every width tested. */
        kv->tq = wubu_tqvec_init(dim, bits, 0xC0FFEEull);
        if (!kv->tq) { in2_kv_free(kv); return -1; }
        kv->q8   = 1;
        kv->rowq = wubu_tqvec_code_bytes(kv->tq);
        /* The quantised store is the largest allocation the engine makes (hundreds of MB), so it
         * is the one that suffers 4K-page TLB pressure. Request hugepages for it; WUBU_NO_THP=1
         * falls back so the effect is measurable rather than assumed. */
        kv->kq   = (unsigned char *)wubu_huge_calloc(1, nrows * kv->rowq);
        kv->vq   = (unsigned char *)wubu_huge_calloc(1, nrows * kv->rowq);
        kv->kn   = (float *)calloc(nrows, sizeof(float));
        kv->vn   = (float *)calloc(nrows, sizeof(float));
        if (getenv("IN2_TQ_VERIFY")) {
            kv->kshad = (float *)calloc(nrows * (size_t)dim, sizeof(float));
            kv->vshad = (float *)calloc(nrows * (size_t)dim, sizeof(float));
        }
        /* The mirror is a per-visit decoded copy: it pays only where many queries read the same key in one visit
         * (prefill). In single-token decode every (visit,pos) is read about once, so filling it is decode + 4 KB memcpy
         * with no reader -- measured as f_attn 1.51 s (f32) against 3.74 s (q8) at ctx 1088. IN2_KV_NOMIRROR=1 pins it
         * off for the A/B. */
        if (kv->n_pos_max > 0 && !getenv("IN2_KV_NOMIRROR")) {
            const size_t mr = (size_t)kv->n_pos_max * (size_t)dim;
            kv->kmir  = (float *)malloc(mr * sizeof(float));
            kv->vmir  = (float *)malloc(mr * sizeof(float));
            kv->kitag = (int *)malloc((size_t)kv->n_pos_max * sizeof(int));
            kv->vitag = (int *)malloc((size_t)kv->n_pos_max * sizeof(int));
            if (!kv->kmir || !kv->vmir || !kv->kitag || !kv->vitag) { in2_kv_free(kv); return -1; }
            for (int i = 0; i < kv->n_pos_max; ++i) { kv->kitag[i] = -1; kv->vitag[i] = -1; }
        }
        if (!kv->kq || !kv->vq || !kv->kn || !kv->vn) { in2_kv_free(kv); return -1; }
    } else if (getenv("IN2_KV_F16")) {
        /* Half the f32 bytes with 11 bits of mantissa instead of 24: 33.0 GiB instead of 66.0 GiB at a 1M context, and
         * measured at f32's speed on a 1088-token prefill (77.5 s against 77.05). Opt-in, not default: the gate's position 3
         * is a 6.7e-3 knife edge and this rounding flips it. The q8 tier is the one that keeps the gate -- see the ledger. */
        kv->f16  = 1;
        kv->k16  = (unsigned short *)wubu_huge_calloc(1, elems * sizeof(unsigned short));
        kv->v16  = (unsigned short *)wubu_huge_calloc(1, elems * sizeof(unsigned short));
        if (!kv->k16 || !kv->v16) { in2_kv_free(kv); return -1; }
    } else if (getenv("IN2_KV_Q8")) {
        kv->q8 = 1;
        kv->rowq = kvq8_row_bytes(dim);
        kv->kq   = (unsigned char *)calloc(1, elems / (size_t)dim * kv->rowq);
        kv->vq   = (unsigned char *)calloc(1, elems / (size_t)dim * kv->rowq);
        /* The mirror is a per-visit decoded copy: it pays only where many queries read the same key in one visit
         * (prefill). In single-token decode every (visit,pos) is read about once, so filling it is decode + 4 KB memcpy
         * with no reader -- measured as f_attn 1.51 s (f32) against 3.74 s (q8) at ctx 1088. IN2_KV_NOMIRROR=1 pins it
         * off for the A/B. */
        if (kv->n_pos_max > 0 && !getenv("IN2_KV_NOMIRROR")) {
            const size_t mr = (size_t)kv->n_pos_max * (size_t)dim;
            kv->kmir  = (float *)malloc(mr * sizeof(float));
            kv->vmir  = (float *)malloc(mr * sizeof(float));
            kv->kitag = (int *)malloc((size_t)kv->n_pos_max * sizeof(int));
            kv->vitag = (int *)malloc((size_t)kv->n_pos_max * sizeof(int));
            if (!kv->kmir || !kv->vmir || !kv->kitag || !kv->vitag) { in2_kv_free(kv); return -1; }
            for (int i = 0; i < kv->n_pos_max; ++i) { kv->kitag[i] = -1; kv->vitag[i] = -1; }
        }
        if (!kv->kq || !kv->vq) { in2_kv_free(kv); return -1; }
    } else {
        kv->k    = (float *)calloc(elems, sizeof(float));
        kv->v    = (float *)calloc(elems, sizeof(float));
    }
    /* One conv history per stream: the 4-tap histories are per sequence, so two streams sharing this cache must not
     * convolve against each other's last three rows. n_stream = 1 keeps the buffer and every offset below byte-for-byte
     * what they were. */
    kv->n_stream = in2_kv_nstream_cfg();
    kv->conv_stream = 0;
    kv->kraw = (float *)calloc((size_t)kv->n_stream * (size_t)n_visit * 3u * (size_t)dim, sizeof(float));
    kv->vraw = (float *)calloc((size_t)kv->n_stream * (size_t)n_visit * 3u * (size_t)dim, sizeof(float));
    if ((!kv->q8 && !kv->f16 && (!kv->k || !kv->v)) || !kv->kraw || !kv->vraw) { in2_kv_free(kv); return -1; }
    kv->n_stored = 0;
    kv->n_pos_hi = 0;
    return 0;
}

/* Streams sharing one cache. Read once: the conv history and its snapshot are both indexed [stream][visit][3][dim],
 * so this number decides two buffer sizes. Default 1 keeps every offset identical to the single-stream engine. */
static int in2_kv_nstream_cfg(void);   /* defined below; used by the buffers above */
static int in2_kv_nstream_cfg(void)
{
    static int n = -1;
    if (n < 0) { const char *s = getenv("IN2_KV_STREAMS"); n = s ? atoi(s) : 1; if (n < 1) n = 1; }
    return n;
}

/* The ONE place the conv-history offset is computed. Store and read must agree: with more than one stream a mismatch
 * between them reads stream 0's history while writing stream N's, which is a silent wrong answer rather than a crash --
 * and it is invisible at n_stream = 1, where both reduce to visit * 3 * dim. */
static size_t in2_conv_off(const in2_kv_t *kv, int visit)
{
    /* The ONLY owner of the [stream][visit][3][dim] index. It had been left calling itself: at -O3 the tail call became a
     * jump, so every conv row spun on one core forever -- no crash, no output, one core at 100% (measured: 1 token >45 s,
     * user == real). The oracle gate still passed because it builds and runs its own binary from a clean tree. */
    return (((size_t) kv->conv_stream * (size_t) kv->n_visit) + (size_t) visit) * 3u * (size_t) kv->dim;
}

void in2_kv_free(in2_kv_t *kv)
{
    if (!kv) return;
    free(kv->k); free(kv->v); free(kv->kraw); free(kv->vraw);
    free(kv->k16); free(kv->v16);
    free(kv->kq); free(kv->vq); free(kv->cap); free(kv->off);
    wubu_tqvec_free(kv->tq); free(kv->kn); free(kv->vn);
    free(kv->kshad); free(kv->vshad);
    free(kv->kmir); free(kv->vmir); free(kv->kitag); free(kv->vitag);
    free(kv->kpostag); free(kv->vpostag); free(kv->ksnap); free(kv->vsnap);
    memset(kv, 0, sizeof *kv);
}

/* IN2_KV_XVISIT: serve EVERY visit's keys and values from visit 0.
 *
 * TALA (arXiv, Shanghai AI Lab + SJTU, 2026-12) and LoopCache both report that early-loop KV is largely reusable by the
 * later loops, because a looped transformer's later passes re-encode the same token positions with the same weights'
 * attention head -- TALA compresses ~12x by sharing one Base and keeping only a low-rank per-loop Stage. This engine
 * stores one full KV per visit (72 of them at n_loops=3), which is the "KV per loop" cost that dominates the 1M-context
 * figure in the ledger. This switch is the cheapest possible test of the claim on THIS model: redirect every store and
 * every read to visit 0, then run the 15/15 oracle. If the gate still passes, the KV is provably shareable on that
 * prompt and physically storing one copy is a memory win with no fidelity argument left; if it fails, the drift is the
 * thing a per-layer Stage has to absorb, and the logits say how much. */
static int in2_kv_xvisit(int visit)
{
    static int on = -1;
    if (on < 0) on = getenv("IN2_KV_XVISIT") != NULL;
    return on ? 0 : visit;
}

float *in2_kv_k(in2_kv_t *kv, int visit, int pos)
{
    visit = in2_kv_xvisit(visit);
    if (!kv || (!kv->k && !kv->q8 && !kv->f16) || visit < 0 || visit >= kv->n_visit || pos < 0 || pos >= kv->n_pos_max) return NULL;
    const size_t el = in2_kv_off(kv, visit) + (size_t)in2_kv_row_slot(kv, visit, pos);
    if (kv->kpostag && el < kv->n_row_total) {
        const int tg = kv->kpostag[el];
        /* IN2_KV_STRICT_TAG: a slot that was never written (tag 0) is NOT a row for `pos`. The lenient rule below
         * exists because the contiguous path always writes every position below the head, so 0 can only mean the
         * whole cache is fresh; with positions from different bases (several sequences) the gap slots were never
         * written and were being served as if they held keys, which produced 1e30 rows. */
        static int strict = -1;
        if (strict < 0) strict = getenv("IN2_KV_STRICT_TAG") != NULL;   /* getenv per row access is not free */
        if (strict) { if (tg != pos + 1) return NULL; }
        else if (tg == -1 || (tg != 0 && tg != pos + 1)) return NULL;
    }
    if (kv->kmir && kv->kitag && pos < kv->n_pos_max && kv->kitag[pos] == visit)
        return kv->kmir + (size_t) pos * (size_t) kv->dim;   /* already decoded for this visit */
    if (!kv->tq && !kv->q8 && !kv->f16) return kv->k + el * (size_t)kv->dim;
    float *row = in2_kv_rowbuf(&in2_tls_krow, kv->dim);
    if (!row) return NULL;
    if (kv->tq) {
        wubu_tqvec_decode(kv->tq, kv->kq + el * kv->rowq, row);
        const float s = kv->kn ? kv->kn[el] : 1.0f;
        for (int i = 0; i < kv->dim; ++i) row[i] *= s;
        if (kv->kshad) {
            double mx = 0.0; int at = -1;
            const float *ref = kv->kshad + el * (size_t)kv->dim;
            for (int i = 0; i < kv->dim; ++i) {
                const double dd = fabs((double)row[i] - (double)ref[i]);
                if (dd > mx) { mx = dd; at = i; }
            }
            static double worst = 0.0;
            if (mx > worst) {
                worst = mx;
                fprintf(stderr, "%s%c", "[TQVERIFY] new worst read-vs-shadow error", 10);
                fprintf(stderr, "  KV_K visit=%d pos=%d el=%zu dim=%d max=%g at=%d ref0=%g got0=%g%c",
                        visit, pos, el, kv->dim, mx, at, (double)ref[0], (double)row[0], 10);
            }
        }
        if (kv->kmir && kv->kitag && pos < kv->n_pos_max) {
            memcpy(kv->kmir + (size_t) pos * (size_t) kv->dim, row, (size_t) kv->dim * sizeof(float));
            kv->kitag[pos] = visit;
        }
        return row;
    }
    if (kv->q8) {
        kvq8_dequantize_row(kv->kq + el * kv->rowq, row, kv->dim);
        return row;   /* read-only, valid until this thread's next in2_kv_k() call */
    }
    in2_kv_half_dec(row, kv->k16 + el * (size_t)kv->dim, kv->dim);
    return row;
}

float *in2_kv_v(in2_kv_t *kv, int visit, int pos)
{
    visit = in2_kv_xvisit(visit);
    if (!kv || (!kv->v && !kv->q8 && !kv->f16) || visit < 0 || visit >= kv->n_visit || pos < 0 || pos >= kv->n_pos_max) return NULL;
    const size_t el = in2_kv_off(kv, visit) + (size_t)in2_kv_row_slot(kv, visit, pos);
    if (kv->vpostag && el < kv->n_row_total) {
        const int tg = kv->vpostag[el];
        if (tg == -1 || (tg != 0 && tg != pos + 1)) return NULL;
    }
    if (kv->vmir && kv->vitag && pos < kv->n_pos_max && kv->vitag[pos] == visit)
        return kv->vmir + (size_t) pos * (size_t) kv->dim;   /* already decoded for this visit */
    if (!kv->tq && !kv->q8 && !kv->f16) return kv->v + el * (size_t)kv->dim;
    float *row = in2_kv_rowbuf(&in2_tls_vrow, kv->dim);
    if (!row) return NULL;
    if (kv->tq) {
        wubu_tqvec_decode(kv->tq, kv->vq + el * kv->rowq, row);
        const float s = kv->vn ? kv->vn[el] : 1.0f;
        for (int i = 0; i < kv->dim; ++i) row[i] *= s;
        if (kv->vshad) {
            double mx = 0.0; int at = -1;
            const float *ref = kv->vshad + el * (size_t)kv->dim;
            for (int i = 0; i < kv->dim; ++i) {
                const double dd = fabs((double)row[i] - (double)ref[i]);
                if (dd > mx) { mx = dd; at = i; }
            }
            static double worst = 0.0;
            if (mx > worst) {
                worst = mx;
                fprintf(stderr, "%s%c", "[TQVERIFY] new worst read-vs-shadow error", 10);
                fprintf(stderr, "  KV_V visit=%d pos=%d el=%zu dim=%d max=%g at=%d ref0=%g got0=%g%c",
                        visit, pos, el, kv->dim, mx, at, (double)ref[0], (double)row[0], 10);
            }
        }
        if (kv->vmir && kv->vitag && pos < kv->n_pos_max) {
            memcpy(kv->vmir + (size_t) pos * (size_t) kv->dim, row, (size_t) kv->dim * sizeof(float));
            kv->vitag[pos] = visit;
        }
        return row;
    }
    if (kv->q8) {
        kvq8_dequantize_row(kv->vq + el * kv->rowq, row, kv->dim);
        return row;
    }
    in2_kv_half_dec(row, kv->v16 + el * (size_t)kv->dim, kv->dim);
    return row;
}

/* ---- head slices ---------------------------------------------------------------------------------------------
 * Attention consumes ONE 128-float head of each key row (`+ kvh * HD` at every call site), and the accessors above
 * decoded all 1024 floats for it. Measured at a 1088-token context, one decode token: f_attn 1.51 s on f32 against
 * 3.28 s on q8 even after the dequantiser was vectorised, and 7/8 of that decode is elements nobody reads. These return
 * a pointer to the FIRST element of the slice: a real row pointer on f32, the per-thread scratch otherwise (same
 * contract: valid until this thread's next call). TurboQuant is the exception -- its transform is global to the row, so
 * it decodes the whole row and returns row + off. */
static const float *in2_kv_head_common(in2_kv_t *kv, int visit, int pos, int off, int len, int which)
{
    visit = in2_kv_xvisit(visit);
    if (!kv || (!kv->k && !kv->q8 && !kv->f16) || visit < 0 || visit >= kv->n_visit ||
        pos < 0 || pos >= kv->n_pos_max || off < 0 || len <= 0 || off + len > kv->dim) return NULL;
    const size_t el = in2_kv_off(kv, visit) + (size_t)in2_kv_row_slot(kv, visit, pos);
    const int *tag = which ? kv->vpostag : kv->kpostag;
    if (tag && el < kv->n_row_total) {
        const int tg = tag[el];
        static int strict = -1;
        if (strict < 0) strict = getenv("IN2_KV_STRICT_TAG") != NULL;
        if (strict) { if (tg != pos + 1) return NULL; }
        else if (tg == -1 || (tg != 0 && tg != pos + 1)) return NULL;
    }
    if (which ? (kv->vmir && kv->vitag && kv->vitag[pos] == visit)
              : (kv->kmir && kv->kitag && kv->kitag[pos] == visit)) {
        const float *m = which ? kv->vmir : kv->kmir;
        return m + (size_t) pos * (size_t) kv->dim + off;
    }
    if (!kv->tq && !kv->q8 && !kv->f16) {
        const float *base = which ? kv->v : kv->k;
        return base + el * (size_t) kv->dim + off;
    }
    float *row = in2_kv_rowbuf(which ? &in2_tls_vrow : &in2_tls_krow, kv->dim);
    if (!row) return NULL;
    if (kv->tq) {
        const unsigned char *code = (which ? kv->vq : kv->kq) + el * kv->rowq;
        wubu_tqvec_decode(kv->tq, code, row);
        const float sc = (which ? kv->vn : kv->kn) ? (which ? kv->vn : kv->kn)[el] : 1.0f;
        for (int i = 0; i < kv->dim; ++i) row[i] *= sc;
        return row + off;
    }
    if (kv->q8) {
        kvq8_dequantize_range((which ? kv->vq : kv->kq) + el * kv->rowq, row, off, len);
        return row;
    }
    in2_kv_half_dec(row, (which ? kv->v16 : kv->k16) + el * (size_t)kv->dim + off, len);
    return row;
}

const float *in2_kv_k_head(in2_kv_t *kv, int visit, int pos, int off, int len)
{ return in2_kv_head_common(kv, visit, pos, off, len, 0); }

const float *in2_kv_v_head(in2_kv_t *kv, int visit, int pos, int off, int len)
{ return in2_kv_head_common(kv, visit, pos, off, len, 1); }

/* f16 fidelity probe: rounds a row through _Float16 on the way into the f32 buffer -- no memory saved, so it isolates the
 * ROUNDING from the storage. IN2_KV_F16 (the real half-precision tier) reproduces this control bit for bit, and both flip
 * the gate at its position-3 coin flip (f32 margin 6.7e-3, f16 5.9e-3). The earlier claim that this control keeps 15/15 was
 * measured against the pre-2026-12-01 golden, which this rounding happens to reproduce. Verdict in the ledger, not here. */
static int in2_f16sim_cfg(void) { static int v = -1; if (v < 0) v = getenv("IN2_KV_F16SIM") ? 1 : 0; return v; }
static void in2_f16_round_row(float *dst, const float *src, int dim)
{
    for (int i = 0; i < dim; ++i) { _Float16 h = (_Float16) src[i]; dst[i] = (float) h; }
}

void in2_kv_store_post_k(in2_kv_t *kv, int visit, int pos, const float *row)
{
    visit = in2_kv_xvisit(visit);
    if (!kv || (!kv->k && !kv->q8 && !kv->f16) || !row || visit < 0 || visit >= kv->n_visit || pos < 0 || pos >= kv->n_pos_max) return;
    const size_t el = in2_kv_off(kv, visit) + (size_t)in2_kv_row_slot(kv, visit, pos);
    if (kv->kpostag && el < kv->n_row_total) kv->kpostag[el] = pos + 1;
    if (pos + 1 > kv->n_pos_hi) kv->n_pos_hi = pos + 1;
    if (kv->tq) {
        double n2 = 0.0;
        for (int i = 0; i < kv->dim; ++i) n2 += (double)row[i] * (double)row[i];
        const float nrm = (float)sqrt(n2);
        kv->kn[el] = nrm > 0.0f ? nrm : 1.0f;
        float *enc = in2_kv_rowbuf(&in2_tls_encrow, kv->dim);
        if (!enc) return;
        for (int i = 0; i < kv->dim; ++i) enc[i] = row[i] / kv->kn[el];
        wubu_tqvec_encode(kv->tq, enc, kv->kq + el * kv->rowq);
        if (kv->kshad) memcpy(kv->kshad + el * (size_t)kv->dim, row, (size_t)kv->dim * sizeof(float));
        if (getenv("IN2_TQ_DBG")) {
            static int once = 0;
            if (!once) {
                once = 1;
                float *chk = (float *)malloc((size_t)kv->dim * sizeof(float));
                wubu_tqvec_decode(kv->tq, kv->kq + el * kv->rowq, chk);
                double mx = 0.0, nr = 0.0;
                for (int i = 0; i < kv->dim; ++i) {
                    const double a = chk[i] * (double)kv->kn[el];
                    const double dd = fabs(a - (double)row[i]);
                    if (dd > mx) mx = dd;
                    nr += (double)row[i] * (double)row[i];
                }
                fprintf(stderr, "[TQDBG] dim=%d bits=%d rowq=%zu |row|=%.4f norm_stored=%.4f max_roundtrip_err=%.6f\n",
                        kv->dim, wubu_tqvec_bits(kv->tq), kv->rowq, sqrt(nr), (double)kv->kn[el], mx);
                free(chk);
            }
        }
        return;
    }
    if (kv->q8) { kvq8_quantize_row(row, kv->kq + el * kv->rowq, kv->dim); return; }
    if (kv->f16) { in2_kv_half_enc(kv->k16 + el * (size_t)kv->dim, row, kv->dim); return; }
    float *dst = kv->k + el * (size_t)kv->dim;
    if (in2_f16sim_cfg()) in2_f16_round_row(dst, row, kv->dim);
    else memcpy(dst, row, (size_t)kv->dim * sizeof(float));
}

void in2_kv_store_post_v(in2_kv_t *kv, int visit, int pos, const float *row)
{
    visit = in2_kv_xvisit(visit);
    if (!kv || (!kv->v && !kv->q8 && !kv->f16) || !row || visit < 0 || visit >= kv->n_visit || pos < 0 || pos >= kv->n_pos_max) return;
    const size_t el = in2_kv_off(kv, visit) + (size_t)in2_kv_row_slot(kv, visit, pos);
    if (kv->vpostag && el < kv->n_row_total) kv->vpostag[el] = pos + 1;
    if (pos + 1 > kv->n_pos_hi) kv->n_pos_hi = pos + 1;
    if (kv->tq) {
        double n2 = 0.0;
        for (int i = 0; i < kv->dim; ++i) n2 += (double)row[i] * (double)row[i];
        const float nrm = (float)sqrt(n2);
        kv->vn[el] = nrm > 0.0f ? nrm : 1.0f;
        float *enc = in2_kv_rowbuf(&in2_tls_encrow, kv->dim);
        if (!enc) return;
        for (int i = 0; i < kv->dim; ++i) enc[i] = row[i] / kv->vn[el];
        wubu_tqvec_encode(kv->tq, enc, kv->vq + el * kv->rowq);
        if (kv->vshad) memcpy(kv->vshad + el * (size_t)kv->dim, row, (size_t)kv->dim * sizeof(float));
        return;
    }
    if (kv->q8) { kvq8_quantize_row(row, kv->vq + el * kv->rowq, kv->dim); return; }
    if (kv->f16) { in2_kv_half_enc(kv->v16 + el * (size_t)kv->dim, row, kv->dim); return; }
    float *dst = kv->v + el * (size_t)kv->dim;
    if (in2_f16sim_cfg()) in2_f16_round_row(dst, row, kv->dim);
    else memcpy(dst, row, (size_t)kv->dim * sizeof(float));
}

/* A sliding ring slot is only valid while it still holds the position asked for; once the window has moved
 * past it the slot belongs to a newer key. Callers use this to fall back instead of attending to stale rows. */
int in2_kv_conv_save(in2_kv_t *kv)
{
    if (!kv || !kv->ksnap || !kv->vsnap || !kv->kraw || !kv->vraw) return -1;
    /* Every stream's history, not just stream 0's: a snapshot that covered one stream would restore a second stream's
     * conv rows from the first stream's past. */
    const size_t n = (size_t)kv->n_stream * (size_t)kv->n_visit * 3u * (size_t)kv->dim;
    memcpy(kv->ksnap, kv->kraw, n * sizeof(float));
    memcpy(kv->vsnap, kv->vraw, n * sizeof(float));
    return 0;
}

void in2_kv_conv_restore(in2_kv_t *kv)
{
    if (!kv || !kv->ksnap || !kv->vsnap || !kv->kraw || !kv->vraw) return;
    const size_t n = (size_t)kv->n_stream * (size_t)kv->n_visit * 3u * (size_t)kv->dim;
    memcpy(kv->kraw, kv->ksnap, n * sizeof(float));
    memcpy(kv->vraw, kv->vsnap, n * sizeof(float));
}

/* --- Speculative-verify snapshot: rows touched by positions [pos0, pos0+T) + conv history + scalars.
 * One outstanding snapshot per kv (conv history rides the existing ksnap/vsnap scratch). Restore =
 * row bytes back, conv_restore, then rewind(pos0) (tags/scalars/kitag), in that order. Slot-based:
 * copies are by ring slot, so a speculative position that wrapped onto a committed slot restores the
 * committed row bytes exactly; rewind then only invalidates tags matching rewound positions. */
/* struct in2_kv_snap lives in wubu_inkling2_kv.h (callers allocate it) */

static size_t in2_kv_snap_rowbytes(const in2_kv_t *kv) {
    if (kv->q8) return (size_t) kv->rowq;
    if (kv->f16) return (size_t) kv->dim * sizeof(unsigned short);
    return (size_t) kv->dim * sizeof(float);
}

int in2_kv_snap_save(in2_kv_t *kv, int pos0, int T, in2_kv_snap_t *out) {
    if (!kv || !out || pos0 < 0 || T <= 0) return -1;
    memset(out, 0, sizeof *out);
    out->pos0 = pos0; out->T = T;
    out->n_stored = kv->n_stored; out->n_pos_hi = kv->n_pos_hi;
    out->row_bytes = in2_kv_snap_rowbytes(kv);
    out->has_tags = (kv->kpostag != NULL);
    out->has_norms = (kv->kn != NULL);
    const size_t rec = 2 * out->row_bytes + (out->has_tags ? 2 * sizeof(int) : 0)
                     + (out->has_norms ? 2 * sizeof(float) : 0);
    out->rows_bytes = (size_t) kv->n_visit * (size_t) T * rec;
    out->rows = malloc(out->rows_bytes ? out->rows_bytes : 1);
    if (!out->rows) return -1;
    if (in2_kv_conv_save(kv) != 0) { free(out->rows); out->rows = NULL; return -1; }
    unsigned char *dst = (unsigned char *) out->rows;
    for (int v = 0; v < kv->n_visit; ++v) {
        for (int t = 0; t < T; ++t) {
            const size_t el = in2_kv_off(kv, v) + (size_t) in2_kv_row_slot(kv, v, pos0 + t);
            if (el >= kv->n_row_total) { dst += rec; continue; }
            unsigned char *r = dst; dst += rec;
            if (kv->q8) {
                memcpy(r, kv->kq + el * kv->rowq, kv->rowq);
                memcpy(r + kv->rowq, kv->vq + el * kv->rowq, kv->rowq);
                r += 2 * kv->rowq;
            } else if (kv->f16) {
                memcpy(r, kv->k16 + el * (size_t) kv->dim, out->row_bytes);
                memcpy(r + out->row_bytes, kv->v16 + el * (size_t) kv->dim, out->row_bytes);
                r += 2 * out->row_bytes;
            } else {
                memcpy(r, kv->k + el * (size_t) kv->dim, out->row_bytes);
                memcpy(r + out->row_bytes, kv->v + el * (size_t) kv->dim, out->row_bytes);
                r += 2 * out->row_bytes;
            }
            if (out->has_tags) {
                const int kt = kv->kpostag ? kv->kpostag[el] : 0;
                const int vt = kv->vpostag ? kv->vpostag[el] : 0;
                memcpy(r, &kt, sizeof(int)); memcpy(r + sizeof(int), &vt, sizeof(int));
                r += 2 * sizeof(int);
            }
            if (out->has_norms) {
                const float kn = kv->kn[el], vn = kv->vn[el];
                memcpy(r, &kn, sizeof(float)); memcpy(r + sizeof(float), &vn, sizeof(float));
                r += 2 * sizeof(float);
            }
        }
    }
    return 0;
}

void in2_kv_snap_restore(in2_kv_t *kv, in2_kv_snap_t *s) {
    if (!kv || !s || !s->rows) return;
    const unsigned char *src = (const unsigned char *) s->rows;
    const size_t rec = 2 * s->row_bytes + (s->has_tags ? 2 * sizeof(int) : 0)
                     + (s->has_norms ? 2 * sizeof(float) : 0);
    for (int v = 0; v < kv->n_visit; ++v) {
        for (int t = 0; t < s->T; ++t) {
            const size_t el = in2_kv_off(kv, v) + (size_t) in2_kv_row_slot(kv, v, s->pos0 + t);
            const unsigned char *r = src; src += rec;
            if (el >= kv->n_row_total) continue;
            if (kv->q8) {
                memcpy(kv->kq + el * kv->rowq, r, kv->rowq);
                memcpy(kv->vq + el * kv->rowq, r + kv->rowq, kv->rowq);
                r += 2 * kv->rowq;
            } else if (kv->f16) {
                memcpy(kv->k16 + el * (size_t) kv->dim, r, s->row_bytes);
                memcpy(kv->v16 + el * (size_t) kv->dim, r + s->row_bytes, s->row_bytes);
                r += 2 * s->row_bytes;
            } else {
                memcpy(kv->k + el * (size_t) kv->dim, r, s->row_bytes);
                memcpy(kv->v + el * (size_t) kv->dim, r + s->row_bytes, s->row_bytes);
                r += 2 * s->row_bytes;
            }
            if (s->has_tags) {
                int kt, vt;
                memcpy(&kt, r, sizeof(int)); memcpy(&vt, r + sizeof(int), sizeof(int));
                if (kv->kpostag) kv->kpostag[el] = kt;
                if (kv->vpostag) kv->vpostag[el] = vt;
                r += 2 * sizeof(int);
            }
            if (s->has_norms) {
                float kn, vn;
                memcpy(&kn, r, sizeof(float)); memcpy(&vn, r + sizeof(float), sizeof(float));
                kv->kn[el] = kn; kv->vn[el] = vn;
                r += 2 * sizeof(float);
            }
        }
    }
    in2_kv_conv_restore(kv);
    in2_kv_rewind(kv, s->pos0);
}

void in2_kv_snap_free(in2_kv_snap_t *s) {
    if (!s) return;
    free(s->rows);
    s->rows = NULL;
}

void in2_kv_rewind(in2_kv_t *kv, int from_pos)
{
    if (!kv || from_pos < 0) return;
    /* A high-water POSITION, not a token count: with positions from different bases (a batch spanning two
     * sequences) n_stored and the highest position diverge, and rewinding over the count invalidates the wrong
     * rows -- or none of them. */
    const int hi = kv->n_pos_hi > 0 ? kv->n_pos_hi : kv->n_stored;
    for (int pos = from_pos; pos < hi; ++pos) {
        for (int v = 0; v < kv->n_visit; ++v) {
            const size_t e2 = in2_kv_off(kv, v) + (size_t)in2_kv_row_slot(kv, v, pos);
            if (e2 >= kv->n_row_total) continue;
            if (kv->kpostag && kv->kpostag[e2] == pos + 1) kv->kpostag[e2] = -1;
            if (kv->vpostag && kv->vpostag[e2] == pos + 1) kv->vpostag[e2] = -1;
        }
    }
    if (kv->n_stored > from_pos) kv->n_stored = from_pos;
    kv->n_pos_hi = from_pos;
    for (int pos = from_pos; pos < hi && pos < kv->n_pos_max; ++pos) {
        if (kv->kitag) kv->kitag[pos] = -1;
        if (kv->vitag) kv->vitag[pos] = -1;
    }
}

int in2_kv_resident(const in2_kv_t *kv, int pos)
{
    if (!kv || pos < 0 || pos >= kv->n_stored) return 0;
    /* A position is resident if it is still inside the ring of the visits that stored it - the sliding window for a
     * sliding visit, the whole context for a full one. kv->window is the sliding ring, so this stays conservative. */
    if (kv->window > 0 && (long) pos < (long) kv->n_stored - (long) kv->window) return 0;
    return 1;
}

/* Stored in ring order, so earlier conv history is simply the three previous stored raw rows. */
void in2_kv_store_raw(in2_kv_t *kv, int visit, const float *krow, const float *vrow)
{
    if (!kv || visit < 0 || visit >= kv->n_visit) return;
    float *kh = kv->kraw + in2_conv_off(kv, visit);
    float *vh = kv->vraw + in2_conv_off(kv, visit);
    memmove(kh, kh + kv->dim, (size_t)kv->dim * 2u * sizeof(float));
    memmove(vh, vh + kv->dim, (size_t)kv->dim * 2u * sizeof(float));
    memcpy(kh + (size_t)kv->dim * 2u, krow, (size_t)kv->dim * sizeof(float));
    memcpy(vh + (size_t)kv->dim * 2u, vrow, (size_t)kv->dim * sizeof(float));
}

const float *in2_kv_hist_k(const in2_kv_t *kv, int visit, int back)
{
    if (!kv || visit < 0 || visit >= kv->n_visit || back < 1 || back > 3) return NULL;
    return kv->kraw + in2_conv_off(kv, visit) + (size_t)(3 - back) * (size_t)kv->dim;
}

const float *in2_kv_hist_v(const in2_kv_t *kv, int visit, int back)
{
    if (!kv || visit < 0 || visit >= kv->n_visit || back < 1 || back > 3) return NULL;
    return kv->vraw + in2_conv_off(kv, visit) + (size_t)(3 - back) * (size_t)kv->dim;
}

/* One position of the 4-tap causal conv, using cached raw rows for the taps that reach into the past.
 *
 * in2_shortconv() only knows about the batch it is handed, so when decode processes a single new position the
 * first taps see zero padding and the keys silently change. This is the same arithmetic (tap 0 = current, then
 * the three cached rows, left-padded with zeros at the start of a sequence) applied one row at a time.
 *
 * hist3 is the base of a three-row window in time order (oldest first, like in2_kv_hist_*(.., 3)), so tap 1
 * reads hist3[(3-1)*channels + c] and tap 3 reads hist3[0 + c]. At the start of a sequence the unfilled slots are
 * the zeros calloc left there, which is exactly the left padding the batch version applies. */
void in2_kv_conv_row(const float *hist3, const float *xrow, int channels, const float *w, int k, float *out)
{
    const float scale = 1.0f / sqrtf((float)(k + 1));
    for (int c = 0; c < channels; ++c) {
        /* Accumulate in the SAME order as in2_shortconv - tap 0 (oldest) first, the current row last. The earlier
         * version seeded acc with the current row and then added taps 0..k-2, which is a different summation order
         * and therefore a few ULP different: kt differed from the batch conv by 3.8e-6 with kraw bit-exact, and the
         * recurrent loop turned that 1e-6 into ~1e-1 over 48 visits x 3 passes. Skipping a term whose source is
         * before the start of the sequence is also what the batch version does, so an unfilled hist slot (zeros)
         * contributes exactly nothing in both. */
        float acc = 0.0f;
        for (int tap = 0; tap < k; ++tap) {
            const int age = k - 1 - tap;                          /* 3, 2, 1, 0 for k = 4 */
            if (age == 0) { acc += w[(size_t)c * (size_t)k + (size_t)tap] * xrow[c]; continue; }
            if (!hist3 || age > 3) continue;
            acc += w[(size_t)c * (size_t)k + (size_t)tap] * hist3[(size_t)(3 - age) * (size_t)channels + (size_t)c];
        }
        out[c] = (acc + xrow[c]) * scale;
    }
}

/* Same idea as in2_kv_conv_row, for the full-attention layers: those use in2_shortconv_dynamic, whose tap set is
 * stat + a per-position projection of that position's own input. Only the input row is position-local, so the
 * per-row form needs the three cached history rows and that position's tap row - nothing else carries over. */
void in2_kv_conv_row_dyn(const float *hist3, const float *xrow, int channels, const float *stat,
                         const float *dwrow, int n_head, int k, float *out)
{
    const int hd = channels / n_head;
    const float scale = 1.0f / sqrtf((float)(2 * k + 1));
    for (int h = 0; h < n_head; ++h) {
        for (int d = 0; d < hd; ++d) {
            const int c = h * hd + d;
            /* last tap = current row; tap j has age (k-1-j); dyn taps are ordered newest-first */
            float acc = (stat[(size_t)c * (size_t)k + (size_t)(k - 1)] + dwrow[(size_t)h * (size_t)k]) * xrow[c];
            for (int j = 0; j < k - 1; ++j) {
                const int age = k - 1 - j;
                if (!hist3 || age > 3) continue;
                acc += (stat[(size_t)c * (size_t)k + (size_t)j] + dwrow[(size_t)h * (size_t)k + (size_t)age])
                     * hist3[(size_t)(3 - age) * (size_t)channels + (size_t)c];
            }
            out[c] = (acc + xrow[c]) * scale;
        }
    }
}

/* Independent pushes for the two streams, for callers that fill them at different times (the residual conv and
 * the MoE conv are computed at different points in a layer but share one history record). */
void in2_kv_store_row_k(in2_kv_t *kv, int visit, const float *row)
{
    if (!kv || visit < 0 || visit >= kv->n_visit) return;
    float *kh = kv->kraw + in2_conv_off(kv, visit);
    memmove(kh, kh + kv->dim, (size_t)kv->dim * 2u * sizeof(float));
    memcpy(kh + (size_t)kv->dim * 2u, row, (size_t)kv->dim * sizeof(float));
}
void in2_kv_store_row_v(in2_kv_t *kv, int visit, const float *row)
{
    if (!kv || visit < 0 || visit >= kv->n_visit) return;
    float *vh = kv->vraw + in2_conv_off(kv, visit);
    memmove(vh, vh + kv->dim, (size_t)kv->dim * 2u * sizeof(float));
    memcpy(vh + (size_t)kv->dim * 2u, row, (size_t)kv->dim * sizeof(float));
}

void in2_kv_tick(in2_kv_t *kv)
{
    if (kv) ++kv->n_stored;
}
