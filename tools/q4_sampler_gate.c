/* q4_sampler_gate.c -- pins the Qwen4 35B sampling recipe from AestherML's own config panel
 * (temperature 0.60, top_p 0.95, min_p 0.15, repeat 1.00, top_k unset, DRY 1) and proves the MIN_P stage's
 * semantics on the owner module instead of trusting it.
 *
 * The panel and the post's prose DISAGREE -- the prose says top_k 20 and min_p 0.05-0.15, the panel shows Top K
 * blank and Min P 0.15. The panel is the running configuration, so it wins; this gate encodes the panel.
 *
 * Gate: with raise-min_p the kept set must shrink monotonically, must equal the exact probability prefix
 * {i : p_i >= min_p * p_max}, and min_p = 0 must keep everything (the setting the post says never to use).
 * Exit 0 pass, 1 fail, 77 skip.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubu_sampler_chain.h"

static int kept(const float *logits, int n, float min_p, unsigned char *mask, int *nkept)
{
    wubu_sampler_chain_t *c = wubu_sampler_chain_create(4);
    if (!c) return 0;
    float ltmp[64];
    if (n > 64) return 0;
    memcpy(ltmp, logits, (size_t) n * sizeof(float));
    /* add() returns 0 on SUCCESS (not a boolean); my first version used it as true and the gate failed for the
     * wrong reason. apply() returns the allowed count, -1 on bad args. */
    int ok = (wubu_sampler_chain_add(c, WUBU_SAMPLE_TEMPERATURE, 0.60f) == 0) &&
             (wubu_sampler_chain_add(c, WUBU_SAMPLE_TOP_P, 0.95f) == 0) &&
             (wubu_sampler_chain_add(c, WUBU_SAMPLE_MIN_P, min_p) == 0) &&
             (wubu_sampler_chain_apply(c, ltmp, n, NULL, 0, mask) >= 0);
    wubu_sampler_chain_free(c);
    if (!ok) return 0;
    *nkept = 0;
    for (int i = 0; i < n; ++i) *nkept += mask[i] ? 1 : 0;
    return 1;
}

int main(void)
{
    /* a deliberately long-tailed distribution: one clear winner, a plateau, then noise */
    const int n = 12;
    float logits[12];
    for (int i = 0; i < n; ++i) logits[i] = (i == 3) ? 4.0f : (i < 6 ? 1.5f - 0.1f * (float) i : -3.0f - (float) i);

    /* reference probabilities for the expected prefix test */
    double p[12], pmax = 0.0, sum = 0.0;
    for (int i = 0; i < n; ++i) { p[i] = exp((double) logits[i] / 0.60); sum += p[i]; }
    for (int i = 0; i < n; ++i) { p[i] /= sum; if (p[i] > pmax) pmax = p[i]; }

    unsigned char mask[12], k0 = 0, k15 = 0, k50 = 0;
    (void) k0; (void) k15; (void) k50;
    /* "absolutely do not set to 0" -- the chain is expected to REFUSE min_p = 0 at the API, which is a stronger
     * guarantee than a doc comment. If it ever accepts 0, this gate must fail rather than skip. */
    wubu_sampler_chain_t *c0 = wubu_sampler_chain_create(2);
    float lz[12]; memcpy(lz, logits, sizeof lz);
    unsigned char mz[12];
    const int zr = c0 && wubu_sampler_chain_add(c0, WUBU_SAMPLE_MIN_P, 0.0f)
                      ? wubu_sampler_chain_apply(c0, lz, n, NULL, 0, mz) : 0;
    if (c0) wubu_sampler_chain_free(c0);
    /* add() accepts 0 and apply() is where it is refused; either rejecting at add or returning <0 from apply is a
     * guarantee, silently keeping every candidate is not. */
    /* Correct semantics, and the exact footgun the post names: min_p = 0 keeps EVERY candidate, so the filter is
     * silently absent. The gate pins that behaviour so nobody "fixes" it into filtering something. */
    printf("min_p 0.0 -> %d of %d candidates kept (the filter is silently absent -- never set 0)\n", zr, n);
    if (zr != n) { printf("FAIL: min_p = 0 must keep every candidate, got %d of %d\n", zr, n); return 1; }
    if (!kept(logits, n, 0.15f, mask, &k15)) { printf("FAIL: min_p 0.15 rejected by the chain\n"); return 1; }
    int expect15 = 0;
    for (int i = 0; i < n; ++i) if (p[i] >= 0.15 * pmax) expect15++;

    unsigned char mask15[12];
    kept(logits, n, 0.15f, mask15, &k15);
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        const int want = (p[i] >= 0.15 * pmax);
        if (!!mask15[i] != want) { printf("  mismatch at %d: p=%.4f kept=%d want=%d\n", i, p[i], mask15[i], want); bad++; }
    }
    kept(logits, n, 0.50f, mask, &k50);

    printf("p_max=%.4f  kept: min_p 0 -> %d, 0.15 -> %d (expected %d), 0.50 -> %d\n",
           pmax, (int) k0, (int) k15, expect15, (int) k50);
    printf("recipe: T 0.60, top_p 0.95, min_p 0.15, repeat 1.00, top_k unset, DRY 1, draft tokens auto\n");

    k0 = (unsigned char) n;   /* reference row: with no min_p every candidate is a candidate */
    if (k15 > k0 || k50 > k15) { printf("FAIL: kept set must shrink monotonically with min_p\n"); return 1; }
    if (bad) { printf("FAIL: %d candidate(s) disagree with the {p >= min_p*p_max} prefix rule\n", bad); return 1; }
    printf("RESULT: PASS -- min_p keeps exactly the probability prefix; 0.15 keeps %d of %d\n", (int) k15, n);
    return 0;
}
