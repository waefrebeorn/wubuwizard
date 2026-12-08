#!/usr/bin/env python3
"""Generate shaders/iq1s_gemm_m.comp from shaders/iq1s_group.comp.

Why generated instead of hand-written: the IQ1_S decode (the 1024-entry ternary grid table, g8(), grp() and the 12-word
block addressing inside them) must have exactly ONE owner. A second hand-copied table would drift, and a drifted ternary
grid does not fail loudly -- it produces plausible weights.

What changes: only the tail. `iq1s_group.comp` is one position per launch with a single accumulator; this variant keeps
SPLIT lanes, gives every lane acc[MAXPOS], and applies each decoded 32-group to `n_pos` activation rows before moving on,
so the decode is paid once and the position count is free up to MAXPOS. That is the shape q2_0_gemm_m uses (measured
5e-7 on the down projection) applied to the format gate_up actually uses.

Everything up to (but not including) `layout(set = 0, binding = 5)` is copied verbatim, so the decode cannot diverge.
"""
import pathlib
import re

here = pathlib.Path(__file__).resolve().parent.parent / "shaders"
src = (here / "iq1s_group.comp").read_text()

cut = src.index("layout(set = 0, binding = 5)")
head = src[:cut]

tail = r'''#ifndef MAXPOS
#define MAXPOS 8             /* positions per pass: acc[MAXPOS] + red[ROWS_PER_WG][SPLIT][MAXPOS] = 1 KB */
#endif

layout(set = 0, binding = 5) readonly buffer Expo { uint expo[]; };   /* row base of each expert */

/* Same seven fields, same order and types as iq2_group_np.comp's PC4, so wubu_vk_iq_group_np can dispatch this kernel
 * without a second host contract: astride is the activation-WORD stride between positions, asstride the scale stride,
 * ystride the output stride. */
layout(push_constant) uniform PC4 { uint n_out; uint nblk; uint n_exps; uint n_pos; uint astride; uint asstride; uint ystride; } pc4;

shared float red[ROWS_PER_WG][SPLIT][MAXPOS];

/* One int8 lane of a packed word, sign-extended -- the same extraction g8() inlines, kept as a function here because it
 * is applied to four grid codes and up to MAXPOS positions. */
float sb(int w, uint j) {
    const int v = (w >> (8u * j)) & 0xFF;
    return float(v >= 128 ? v - 256 : v);
}

void main() {
    const uint tid = gl_LocalInvocationID.x;
    load_tables(tid, SPLIT * ROWS_PER_WG);
    barrier();

    const uint per = (pc4.n_out + uint(ROWS_PER_WG) - 1u) / uint(ROWS_PER_WG);
    const uint ex  = gl_WorkGroupID.x / per;
    const uint row = (gl_WorkGroupID.x % per) * uint(ROWS_PER_WG) + tid / uint(SPLIT);
    if (row >= pc4.n_out) { return; }
    const uint lane = tid % uint(SPLIT);
    const uint nblk = pc4.nblk;
    const uint npos = pc4.n_pos;
    const uint sbase = ((expo[ex] & 0xFFFFFFu) + row) * nblk;   /* low 24 bits: this expert's row base */
    const uint st = pc4.astride, ss = pc4.asstride, ys = pc4.ystride;

    const uint q = nblk / uint(SPLIT);
    const uint b0 = lane * q;
    const uint b1 = (lane == uint(SPLIT) - 1u) ? nblk : (lane + 1u) * q;

    for (uint m0 = 0u; m0 < npos; m0 += uint(MAXPOS)) {
        const uint nm = min(uint(MAXPOS), npos - m0);
        float acc[MAXPOS];
        for (uint m = 0u; m < nm; ++m) { acc[m] = 0.0; }

        for (uint b = b0; b < b1; ++b) {
            const uint wb = sbase + b;
            /* Eight 32-groups per 256-weight block. The decode of a group is shared by every position -- that is the
             * whole point of this kernel: `grp()` used to fold the activation in immediately, so n tokens meant n
             * decodes of the same ternary grid. */
            for (uint ib = 0u; ib < 8u; ++ib) {
                const uint ubase = wb * 3u;
                const uvec4 w = p4[ubase + (ib >> 2u)];
                const uint sel = ib & 3u;
                const uint qword = sel == 0u ? w.x : sel == 1u ? w.y : sel == 2u ? w.z : w.w;
                const uvec4 qq = p4[ubase + 2u];
                const uint qhsel = ib >> 1u;
                const uint qhword = qhsel == 0u ? qq.x : qhsel == 1u ? qq.y : qhsel == 2u ? qq.z : qq.w;
                const uint qhv = (qhword >> (16u * (ib & 1u))) & 0xFFFFu;
                const float dl = wd[wb] * float(2u * ((qhv >> 12u) & 7u) + 1u);
                const float delta = ((qhv & 0x8000u) != 0u) ? -0.125 : 0.125;
                const uint gi0 = (qword & 0xFFu) | (((qhv >> 0u) & 7u) << 8u);
                const uint gi1 = ((qword >> 8u) & 0xFFu) | (((qhv >> 3u) & 7u) << 8u);
                const uint gi2 = ((qword >> 16u) & 0xFFu) | (((qhv >> 6u) & 7u) << 8u);
                const uint gi3 = ((qword >> 24u) & 0xFFu) | (((qhv >> 9u) & 7u) << 8u);
                /* The 32 weights of this group, as floats: w_j = dl * (t_j + delta), t in {0, +1, -1}. Materialised
                 * once here so all nm positions can use them. */
                float w32[32];
                {
                    const uint gis[4] = uint[4](gi0, gi1, gi2, gi3);
                    for (uint gg = 0u; gg < 4u; ++gg) {
                        const uint hw = sgrid[gis[gg] >> 1u];
                        const uint code = (hw >> (16u * (gis[gg] & 1u))) & 0xFFFFu;
                        for (uint j = 0u; j < 8u; ++j) {
                            const uint t = (code >> (2u * j)) & 3u;
                            const float tt = (t == 1u) ? 1.0 : ((t == 2u) ? -1.0 : 0.0);
                            w32[gg * 8u + j] = dl * (tt + delta);
                        }
                    }
                }
                const uint gidx = b * 8u + ib;   /* group index inside the row: drives as_ and the word offset */
                const uint aw = gidx * 8u;       /* the single-position kernel's ab = (g+ib)*8 words */
                for (uint m = 0u; m < nm; ++m) {
                    /* Position (m0+m) adds (m0+m)*astride WORDS and (m0+m)*asstride SCALES. Within the group, grid code gg covers 8
                     * weights = two activation words, exactly as g8() reads them. */
                    const float gs = as_[uint(gidx) + (m0 + m) * ss];   /* (m0+m): pass base counts, or positions >=MAXPOS wrap to slot 0 (found by test_iq_np) */
                    float t = 0.0;
                    for (uint gg = 0u; gg < 4u; ++gg) {
                        const uint off = aw + gg * 2u + (m0 + m) * st;
                        const int a0 = a[off], a1 = a[off + 1u];
                        for (uint j = 0u; j < 4u; ++j) { t = fma(w32[gg * 8u + j], sb(a0, j), t); }
                        for (uint j = 0u; j < 4u; ++j) { t = fma(w32[gg * 8u + 4u + j], sb(a1, j), t); }
                    }
                    acc[m] = fma(t, gs, acc[m]);
                }
            }
        }

        for (uint m = 0u; m < nm; ++m) { red[tid / uint(SPLIT)][lane][m] = acc[m]; }
        barrier();
        if (lane == 0u) {
            for (uint m = 0u; m < nm; ++m) {
                float s = 0.0;
                for (uint i = 0u; i < uint(SPLIT); ++i) { s += red[tid / uint(SPLIT)][i][m]; }
                /* Layout [pos][expert][row]: ystride already spans all experts, so the expert offset is added here.
                 * Omitting it silently collapses a multi-expert launch onto expert 0's rows. */
                y[((expo[ex] >> 24u) + m0 + m) * ys + ex * pc4.n_out + row] = s;
            }
        }
        barrier();
    }
}
'''

out = head + tail
out = out.replace("#version 450", "#version 450\n// GENERATED by tools/gen_iq1s_gemm_m.py from iq1s_group.comp -- edit that file, not this one.", 1)
(here / "iq1s_gemm_m.comp").write_text(out)
print("wrote iq1s_gemm_m.comp", len(out), "bytes; head", len(head), "tail", len(tail))
