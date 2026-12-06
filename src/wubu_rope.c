/* wubu_rope.c -- partial rotary embedding with M-RoPE section layout (Qwen4's attention layers).
 *
 * Qwen4 declares `rope.dimension_count 64` over `head_dim 256` and `rope.dimension_sections [11,11,10,0]`,
 * `freq_base 1e7`. Sections are **M-RoPE** (multimodal RoPE, Qwen2-VL lineage): the three nonzero sections partition the
 * 32 rotary pairs, and a vision tower assigns different position ids to temporal/height/width. 11+11+10 = 32 pairs = 64
 * dims, and 0 in the fourth slot means "no remainder section".
 *
 * FOR TEXT-ONLY INFERENCE THIS COLLAPSES TO ORDINARY ROTARY on the first 32 pairs: every section carries the same
 * position id, so the partition stops mattering. That is why this file implements one position argument and a section
 * array that records the layout rather than fanning out per-section -- implementing three position axes here would be
 * dead code for a text model and a source of silent divergence for anyone who assumed otherwise.
 *
 * ROTATION STYLE is rotate_half, as Qwen2/Qwen3 use it: the rotary dims are split into two halves of n_rot/2 and
 *     out[i]        = x[i] * cos_i - x[i + n_rot/2] * sin_i
 *     out[i+n_rot/2] = x[i + n_rot/2] * cos_i + x[i] * sin_i
 * with theta_i = freq_base ** (-2i / n_rot), angle_i = pos * theta_i.
 * The interleaved variant (pairs (x[2i], x[2i+1])) is a different layout that produces the same norms and the wrong
 * attention; it is selectable here so the difference can be measured rather than assumed.
 *
 * DIMS BEYOND n_rot are copied through untouched (256 - 64 = 192 of them). Rotating the full head width would still
 * produce unit-norm vectors and destroy the model's relative-position structure.
 *
 * GATE: `make rope_test` -- vs a double reference in both styles, plus the properties that actually pin it:
 * pos 0 is exactly the identity, per-head L2 norm is preserved, and the interleaved style must NOT match rotate_half.
 */
#include "wubu_rope.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

static void rope_apply(float *x, int head_dim, int n_rot, int pos, float freq_base, int interleaved)
{
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
        const double theta = pow((double) freq_base, -2.0 * (double) i / (double) n_rot);
        const double ang = (double) pos * theta;
        const float c = (float) cos(ang), s = (float) sin(ang);
        const int a = interleaved ? 2 * i : i;
        const int b = interleaved ? 2 * i + 1 : i + half;
        const float xa = x[a], xb = x[b];
        x[a] = xa * c - xb * s;
        x[b] = xb * c + xa * s;
    }
}

int wubu_rope_apply(float *x, int n_head, int head_dim, int n_rot, int pos, float freq_base, int interleaved)
{
    if (!x || n_head <= 0 || head_dim <= 0) return 0;
    if (n_rot <= 0 || n_rot > head_dim || (n_rot & 1)) return 0;
    for (int h = 0; h < n_head; ++h)
        rope_apply(x + (size_t) h * head_dim, head_dim, n_rot, pos, freq_base, interleaved);
    return 1;
}

int wubu_rope_apply_ref(float *x, int n_head, int head_dim, int n_rot, int pos, float freq_base, int interleaved)
{
    if (!x || n_rot <= 0 || n_rot > head_dim || (n_rot & 1)) return 0;
    const int half = n_rot / 2;
    for (int h = 0; h < n_head; ++h) {
        float *xh = x + (size_t) h * head_dim;
        float tmp[512];
        if (half > WUBU_ROPE_MAX_HALF) return 0;
        memcpy(tmp, xh, (size_t) n_rot * sizeof(float));
        for (int i = 0; i < half; ++i) {
            const double theta = pow((double) freq_base, -2.0 * (double) i / (double) n_rot);
            const double ang = (double) pos * theta;
            const double c = cos(ang), s = sin(ang);
            const int a = interleaved ? 2 * i : i;
            const int b = interleaved ? 2 * i + 1 : i + half;
            const double xa = (double) tmp[a], xb = (double) tmp[b];
            xh[a] = (float) (xa * c - xb * s);
            xh[b] = (float) (xb * c + xa * s);
        }
    }
    return 1;
}
