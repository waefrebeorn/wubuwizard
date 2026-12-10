/* in2_phase.c -- the phase/region reporting cluster: attention-part breakdown, region ticks,
 * per-phase scope plumbing (in2_ph_enter/finish), and the parts/ph dumps.
 *
 * Split leaf 12 of wubu_inkling2_fwd.c, same method as leaves 1-11: bodies moved whole, same names.
 * The dumps were static; they are exported now (in2_ph_dump is called by wubu_inkling2_report in
 * the forward). g_ap/g_ap_on definitions moved with the cluster (seam externs from leaf 10).
 */
#define _GNU_SOURCE 1
#include "in2_fwd_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "wubu_wall.h"

/* Attention-core breakdown. The region total said 71% but not WHICH part, and vectorising the dot (the obvious suspect)
 * changed nothing -- so measure the three pieces the head loop actually has. */
double g_ap[3];          /* 0 = key loop (gather + dot + bias), 1 = softmax, 2 = accumulate */
int    g_ap_on = -1, g_ap_armed;
void in2_ap_report(void)
{
    const double tot = g_ap[0] + g_ap[1] + g_ap[2];
    if (tot <= 0.0) return;
    fprintf(stderr, "ATTNPARTS logits=%.3fs (%.0f%%) softmax=%.3fs (%.0f%%) accum=%.3fs (%.0f%%) total=%.3fs\n",
            g_ap[0], 100.0 * g_ap[0] / tot, g_ap[1], 100.0 * g_ap[1] / tot,
            g_ap[2], 100.0 * g_ap[2] / tot, tot);
}
long long g_ph_qcalls;   /* wall per ggml_type on the master thread, so GPU work targets the right type */
/* ---- per-region profile ---------------------------------------------------------------------------------------
 * The engine already has numbered step checkpoints inside the layer (step1..step8). Rather than invent a second set of
 * boundaries, each tick closes the interval opened by the previous one, so the table is "time spent between checkpoint
 * N-1 and checkpoint N" -- the actual stages of a layer, measured where the code already changes subject. That is what
 * "profile every part" has to mean: one row per stage, summed over all layers and tokens.
 * IN2_REGION=1 prints at exit. */
void in2_region_dump(void);   /* de-staticed (leaf 12) */
static double g_reg[16];
static const char *g_reg_name[16] = { "0-entry", "1-attn-prep", "2-qkv", "3-attn-core", "4-attn-out",
                                      "5-moe-prep", "6-router", "7-moe-conv", "8-moe", "9-tail" };
/* THREAD-LOCAL, because the measured layer function runs from several threads at once. With one global timestamp the
 * intervals of concurrent visitors interleave: the regions summed to 558 ms/token against a 280 ms/token wall, which is
 * arithmetically impossible and made `3-attn-core 71%` meaningless. Each thread now closes its own interval and adds it
 * atomically, so the table is summed THREAD time (comparable to the phase counters, which are summed the same way). */
static _Thread_local double g_reg_last;
static long long g_reg_n;
void in2_region_tick(int id)
{
    static int reg_armed;
    if (!getenv("IN2_REGION") || id < 0 || id > 15) return;
    if (!reg_armed) { reg_armed = 1; atexit(in2_region_dump); }
    const double t = omp_get_wtime();
    if (g_reg_last > 0.0) {
        const double dt = t - g_reg_last;                     /* this thread's previous interval */
#pragma omp atomic
        g_reg[id - 1] += dt;
    }
    g_reg_last = t;
    if (id == 1) {
#pragma omp atomic
        ++g_reg_n;
    }
    if (id == 9) g_reg_last = 0.0;
}
/* Explicit reporter. The atexit registration below never fires in this binary -- the exit path does not run the handler --
 * so IN2_REGION printed nothing at 14 or 16 tokens and read as "no time anywhere", the same blind spot as an untagged
 * guard. Callers now print the table themselves. */
void in2_region_report(void) { in2_region_dump(); }
void in2_region_dump(void)
{
    if (!getenv("IN2_REGION")) return;
    fprintf(stderr, "REGION over %lld layers (thread-summed; wall time is smaller by the parallelism):\n", g_reg_n);
    double tot = 0.0;
    for (int i = 0; i < 10; ++i) tot += g_reg[i];
    for (int i = 0; i < 10; ++i)
        if (g_reg[i] > 0.0)
            fprintf(stderr, "  %-12s %7.3f s  %5.1f%%\n", g_reg_name[i], g_reg[i], 100.0 * g_reg[i] / (tot > 0 ? tot : 1));
    fprintf(stderr, "  %-12s %7.3f s\n", "TOTAL", tot);
}

long long g_eg_try, g_eg_nosym, g_eg_noraw, g_eg_nomap, g_eg_ok;
int g_ph_on = -1;

/* Per-FORWARD split of the phase counters. The aggregate PHASE line spans every forward in a run -- prefill plus an unknown
 * number of single-token steps -- so no per-token rate can be derived from it (dividing one by the prompt length produced
 * 898 GFLOPS on a 288-GFLOPS chip). This brackets one forward and prints the delta, which is the only form the numbers are
 * meaningful in. */
static double g_ph_base[6];
static double g_fwd_t0;
static int g_fwd_split = -1;

/* The build is -ffast-math, so isnan()/isfinite() are CONSTANT-FOLDED TO FALSE: a probe written with them reports
 * "bad=0" for a buffer full of NaNs, and four earlier probes in this engine (NTMAN, ATTNTRACE, DNPARITY, MVNAN) were
 * written that way. Test the exponent bits instead -- that has no arithmetic for the optimiser to assume away. */
int in2_nonfinite(float v)
{
    uint32_t b; memcpy(&b, &v, sizeof b);
    return (b & 0x7f800000u) == 0x7f800000u;   /* inf or NaN */
}

/* lm_head / logits block timer (phase slot 3, otherwise unused). The head is the biggest piece of the "outside"
 * quarter that no scope covered: it runs once per forward, outside the layer loop, and single-threaded in the
 * fallback path. */
static double g_ph3_t0;
void in2_ph3_begin(void) { g_ph3_t0 = omp_get_wtime(); }
void in2_ph3_end(void) { if (g_ph3_t0 > 0.0) { g_ph[3] += omp_get_wtime() - g_ph3_t0; g_ph3_t0 = 0.0; } }

long g_q8_map_hit, g_q8_map_miss;
static double g_fwd_mark[2];   /* 0 = end of prologue/embedding, 1 = end of the layer loops */
void in2_fwd_mark(int i) { if (i >= 0 && i < 2) { g_fwd_mark[i] = omp_get_wtime() - g_fwd_t0; if (getenv("IN2_MARKDBG")) fprintf(stderr, "MARK %d at %.3f (t0=%.3f)\n", i, g_fwd_mark[i], g_fwd_t0); } }

void in2_fwd_split_begin(void)
{
    if (g_fwd_split < 0) {
        g_fwd_split = getenv("IN2_FWDSPLIT") != NULL;
        if (g_fwd_split && g_ph_on < 0) g_ph_on = 1;   /* the phase counters are only accumulated when the profiler is on */
    }
    if (!g_fwd_split) return;
    for (int i = 0; i < 6; ++i) g_ph_base[i] = g_ph[i];
    g_fwd_t0 = omp_get_wtime();
}

void in2_fwd_split_end(int n_tok)
{
    if (g_fwd_split != 1) return;
    static int n;
    const double moe = g_ph[1] - g_ph_base[1], nt = g_ph[4] - g_ph_base[4];
    const double d = n_tok > 0 ? (double) n_tok : 1.0;
    /* wall - (moe + nt) is the quarter of a forward that no phase covers: lm_head, embedding, sampling and the
     * generator's own loop. It has never had a timer in this file, and it is the single largest unattributed block. */
    const double wall = omp_get_wtime() - g_fwd_t0;
    const double pre = g_fwd_mark[0], layers = g_fwd_mark[1] - g_fwd_mark[0], tail = wall - g_fwd_mark[1];
    const double out = wall - (moe + nt);
    fprintf(stderr, "FWDSPLIT #%d n_tok=%3d  moe=%.3f s (%.3f ms/tok)  nt=%.3f s (%.3f ms/tok)  wall=%.3f s  OUTSIDE=%.3f s (%.0f%%)\n"
            "         prologue=%.3f layers=%0.3f tail=%.3f  (outside splits into prologue + (layers - moe - nt) + tail)\n",
            ++n, n_tok, moe, moe * 1000.0 / d, nt, nt * 1000.0 / d, wall, out, wall > 0.0 ? 100.0 * out / wall : 0.0,
            pre, layers, tail);
    { extern double in2_fph[8];
      static const char *_fn[7] = {"loads","mix+gate","q","kv+conv","attn","gate+wo","mlp+moe"};
      fprintf(stderr, "         FULLSEQ");
      for (int _i = 0; _i < 7; ++_i) fprintf(stderr, " %s=%.3f", _fn[_i], in2_fph[_i]);
      fprintf(stderr, "  (sum %.3f s over the 4 full-attention visits)\n", in2_fph[0]+in2_fph[1]+in2_fph[2]+in2_fph[3]+in2_fph[4]+in2_fph[5]+in2_fph[6]); }
}

static __thread int g_ph_depth;


void in2_ph_finish(in2_ph_scope *s)
{
    if (g_ph_on != 1) return;
    if (s->t0 <= 0.0) { if (g_ph_depth > 0) g_ph_depth--; return; }
    if (--g_ph_depth == 0 && omp_get_thread_num() == 0) {
        /* MASTER THREAD ONLY. The scope state is __thread, so inside an OMP region every worker closed its own copy
         * and added its own elapsed time: a phase could report 8x the wall and the eight slots could sum to more than
         * the run. Thread 0 exits its scope at the region's implicit barrier, so its delta IS the region's wall.
         * Every phase figure printed before this line was inflated by the worker count. */
        #pragma omp atomic
        g_ph[s->idx] += omp_get_wtime() - s->t0;
    }
}



/* ---- per-part profile of the MoE, which is ~37% of a token ------------------------------------------------
 * Every counter below was already being accrued by the engine and never printed, which is why "profile every part" had
 * no answer beyond "moe takes a third". IN2_PARTS=1 prints the split at exit. Run with IN2_THREADS=1 for attribution
 * that adds up: the expert loops are OMP-parallel, so on 8 threads the per-part sums exceed the wall time. */
void in2_parts_dump(void);   /* de-staticed (leaf 12) */
/* The dump was reachable only through atexit(), which does not fire in this binary, so IN2_PARTS printed nothing at all. */
void in2_parts_dump_pub(void) { in2_parts_dump(); }
void in2_parts_dump(void)
{
    const double tk = in2_tk_gu + in2_tk_act + in2_tk_dn + in2_tk_acc;
    const double ms = in2_ms_setup + in2_ms_gath + in2_ms_gu + in2_ms_act + in2_ms_dn + in2_ms_scat +
                      in2_ms_acc + in2_ms_route;
    const double den = (tk > ms ? tk : ms);
    fprintf(stderr, "PARTS decode: region=%.3f gu=%.3f act=%.3f dn=%.3f acc=%.3f | route=%.3f zero=%.3f\n",
            in2_tk_region, in2_tk_gu, in2_tk_act, in2_tk_dn, in2_tk_acc, in2_tk_route, in2_tk_zero);
    fprintf(stderr, "PARTS moe   : setup=%.3f route=%.3f gath=%.3f gu=%.3f act=%.3f dn=%.3f scat=%.3f acc=%.3f\n",
            in2_ms_setup, in2_ms_route, in2_ms_gath, in2_ms_gu, in2_ms_act, in2_ms_dn, in2_ms_scat, in2_ms_acc);
    {
        /* The per-part sums are thread-time. Print the inflation factor against the region's own wall clock
         * so the next reader cannot do what I did: compare them to a wall-clock harness and conclude the
         * engine has 10x of overhead. It does not -- dn 0.460 s / 8 tokens / 8 threads is 7.2 ms a token,
         * which is down_bench's 7.3 ms. */
        const double thr = in2_ms_setup + in2_ms_gath + in2_ms_gu + in2_ms_act + in2_ms_dn + in2_ms_scat + in2_ms_acc;
        fprintf(stderr, "PARTSWALL moe: thread-time %.3fs / region wall %.3fs -> x%.2f (divide a part by this "
                        "to get its wall share)\n",
                thr, in2_tk_region, thr / (in2_tk_region > 0.0 ? in2_tk_region : 1.0));
    }
    if (getenv("IN2_MOE_GPU"))
        fprintf(stderr, "MOEGPU gate_up: card=%ld cpu=%ld\n", in2_moe_gpu_calls, in2_moe_cpu_calls);
    if (getenv("IN2_PARTS"))
        fprintf(stderr, "DN42 slab source: mmap=%ld copied=%ld\n", in2_dn42_map, in2_dn42_copy);
    if (den > 0.0)
        fprintf(stderr, "PARTS share : gu=%.1f%% act=%.1f%% dn=%.1f%% acc=%.1f%%  (of %.3f s of expert work)\n",
                100.0 * (tk > ms ? in2_tk_gu : in2_ms_gu) / den,
                100.0 * (tk > ms ? in2_tk_act : in2_ms_act) / den,
                100.0 * (tk > ms ? in2_tk_dn : in2_ms_dn) / den,
                100.0 * (tk > ms ? in2_tk_acc : in2_ms_acc) / den, den);
    { const double sp = in2_dn_span1 - in2_dn_span0;
      if (sp > 1e-9)
          fprintf(stderr, "PARTS wall  : down thread=%.3f s over a %.3f s span -> %.2f threads inside it; span is %.1f%% of the %.3f s region\n",
                  in2_tk_dn, sp, in2_tk_dn / sp, in2_tk_region > 0 ? 100.0 * sp / in2_tk_region : 0.0, in2_tk_region);
      fprintf(stderr, "PARTS conc  : peak threads inside one down call = %d (1 means the expert loop never ran them together)\n", in2_dn_max); }
    { double _tb = 0.0;
      for (int q = 0; q < IN2_TYPE_SLOTS; ++q) _tb += in2_ph_bytes[q];
      if (_tb > 0.0) fprintf(stderr, "\n    EXPW: %.1f G weight-elements touched by the grouped lane\n", _tb / 1e9); }
    if (getenv("IN2_COVERAGE")) {
        /* Widened: the expert slabs are 16/17/19/22, and reporting only 8/12/13/14/42 meant every run said "no coverage"
         * for the types that carry the whole MoE. */
        static const int tys[9] = { 8, 12, 13, 14, 16, 17, 19, 22, 42 };
        for (int k = 0; k < 9; ++k) {
            const int y = tys[k];
            const long v = wubu_vk_rows_ty[y], c = in2_cpu_rows_ty[y];
            if (v || c) fprintf(stderr, "\n    COVERAGE ty=%d rows_gpu=%ld rows_cpu=%ld gpu_share=%.1f%% cpu=%.2fs %.2f G elem/s",
                                y, v, c, 100.0 * (double) v / (double) (v + c),
                                in2_cpu_sec[y], in2_cpu_elems[y] / (in2_cpu_sec[y] > 0 ? in2_cpu_sec[y] : 1) / 1e9);
        }
        fprintf(stderr, "\n");
    }
    if (getenv("IN2_CARDN")) {
        extern long in2_cardn_card, in2_cardn_got, in2_cardn_zero, in2_cardn_calls;
        fprintf(stderr, "CARDN total: experts asked %ld, taken by card %ld (%.1f%%), cpu fallback %ld (%.1f%%), visits with none %ld/%ld\n",
                in2_cardn_got, in2_cardn_card, 100.0 * (double) in2_cardn_card / (in2_cardn_got ? (double) in2_cardn_got : 1),
                in2_cardn_got - in2_cardn_card,
                100.0 * (double) (in2_cardn_got - in2_cardn_card) / (in2_cardn_got ? (double) in2_cardn_got : 1),
                in2_cardn_zero, in2_cardn_calls);
    }
    if (getenv("IN2_MOE_W")) {
        const double tail = in2_moe_tail_sec;
        if (in2_dn_n) fprintf(stderr, "DNWSTAGE host staging for the card down: %.3fs over %ld layer-visits (%.0f us each)\n",
                               in2_dn_stage_s, in2_dn_n, 1e6 * in2_dn_stage_s / (double) in2_dn_n);
        const double all = tail + in2_moe_setup_sec;
        fprintf(stderr, "MOEW wall: moe total %.3fs = setup %.3fs (%.0f%%) + tail %.3fs | card visits %.3fs (%.1f%% of total) | "
                        "host-in-tail %.3fs (%.1f%%) | calls %ld | collect %.3fs over %ld (%.0f us each) | visit-minus-collect %.3fs\n",
                all, in2_moe_setup_sec, 100.0 * in2_moe_setup_sec / (all > 0 ? all : 1), tail,
                in2_w_card, 100.0 * in2_w_card / (all > 0 ? all : 1),
                tail - in2_w_card, 100.0 * (tail - in2_w_card) / (all > 0 ? all : 1), in2_moe_calls_all,
                in2_tk_coll, in2_coll_n, in2_coll_n ? 1e6 * in2_tk_coll / (double) in2_coll_n : 0.0,
                in2_w_card - in2_tk_coll);
    }
    fprintf(stderr, "PARTS macs  : ");
    for (int i = 0; i < 64; ++i) if (in2_ty_macs[i] > 0.0) fprintf(stderr, "ty%d=%.2fG ", i, in2_ty_macs[i] / 1e9);
    fprintf(stderr, "\n");
}

/* Public hook: the tool exits with _exit() to dodge the NVIDIA 615 teardown crash, which also skips any atexit
 * reporting. Anything that used to print at process exit must be callable explicitly before that. */
void wubu_inkling2_report(void);

void in2_ph_dump(void)   /* de-staticed (leaf 12): wubu_inkling2_report calls it */
{
    if (g_ph_on != 1) return;
    const double tot = g_ph[0] + g_ph[1] + g_ph[2] + g_ph[3] + g_ph[4] + g_ph[5];
    fprintf(stderr, "PHASE moe=%.3f nt_impl=%.3f matvec_impl=%.3f matvec_mt=%.3f quant_wrap=%.3f   (sum %.3f s)\n",
            g_ph[1], g_ph[4], g_ph[2], g_ph[0], g_ph[5], tot);
    fprintf(stderr, "PHASE_HEAD lm_head+logits=%.3f s\n", g_ph[3]);
    fprintf(stderr, "EXPGPU try=%lld nosym=%lld noraw=%lld nomap=%lld ok=%lld\n",
            g_eg_try, g_eg_nosym, g_eg_noraw, g_eg_nomap, g_eg_ok);
    fprintf(stderr, "PHASE_GPUQ calls=%lld time=%.3f\n", g_ph_qcalls, g_ph[3]);
    /* in2_phase[8] is filled by TKPH() at eight points in the layer and was never printed: the
     * instrumentation cost was paid on every token and the result thrown away. Labels follow the
     * array's own declaration (mix, q, kv, rel/sink, attn, gate/wo, resconv, mlp+moe). */
    {
        static const char *nm[8] = {"mix","q","kv","relsink","attn","gate_wo","resconv","mlp_moe"};
        double s8 = 0.0;
        fprintf(stderr, "PHASE_GPUGEMM calls=%ld card=%.3f s resid_hit=%ld resid_miss=%ld\n", in2_gpu_gemm_calls, in2_resid_hits, in2_resid_miss, in2_gpu_gemm_sec);
        fprintf(stderr, "PHASE8");
        for (int i = 0; i < 8; i++) { s8 += in2_phase[i]; fprintf(stderr, " %s=%.3f", nm[i], in2_phase[i]); }
        fprintf(stderr, "   (sum %.3f s)\n", s8);
        if (wubu_vk_stats) {
        long d = 0, h = 0, u = 0; double us = 0.0, ds = 0.0;
        wubu_vk_stats(&d, &h, &u, &us, &ds);
        fprintf(stderr, "VKLANE dispatch=%ld resident_hits=%ld uploads=%ld upload=%.3f s dispatch_time=%.3f s\n", d, h, u, us, ds);
    }
    fprintf(stderr, "Q8MAP map-hit=%ld read-miss=%ld (%s)\n", g_q8_map_hit, g_q8_map_miss,
            g_q8_map_miss > g_q8_map_hit ? "READS THE TENSOR EVERY CALL" : "mapped");
    fprintf(stderr, "Q14MAP map-hit=%ld read-miss=%ld (%s)\n", g_q14_hit, g_q14_miss,
                g_q14_miss > g_q14_hit ? "READS THE TENSOR EVERY CALL" : "mapped");
        fprintf(stderr, "Q14RATE calls=%ld nt/call=%.2f  %.1f GMAC total in %.3f s = %.1f GMAC/s  (kernel-only, ty==14) | map_ptr %.3f s (%.1f us/call)\n",
                g_q14_calls, g_q14_calls ? (double) g_q14_ntsum / (double) g_q14_calls : 0.0,
                g_q14_macs / 1e9, g_q14_sec, g_q14_sec > 0.0 ? g_q14_macs / g_q14_sec / 1e9 : 0.0,
                g_q14_map_sec, g_q14_calls ? g_q14_map_sec / g_q14_calls * 1e6 : 0.0);
        fprintf(stderr, "HEADCHUNK n_in=2304 n_out=8192: %ld calls, %.3f s total, %.2f ms/call, %.1f ms/token (8 gen tokens)\n",
                g_head_calls, g_head_sec, g_head_calls ? g_head_sec / g_head_calls * 1e3 : 0.0, g_head_sec / 8.0 * 1e3);
        fprintf(stderr, "Q14PRE pre-kernel %.3f s (%.1f us/call) -- impl entry to the ty==14 branch\n",
                g_q14_pre, g_q14_calls ? g_q14_pre / g_q14_calls * 1e6 : 0.0);
        fprintf(stderr, "Q14Q8 int8 route taken %ld times\n", g_q14_q8);
        fprintf(stderr, "Q14NEST calls inside an omp region: %ld / %ld (%.1f%%)  -> those run the row loop SERIAL\n",
                g_q14_nested, g_q14_calls, g_q14_calls ? 100.0 * (double) g_q14_nested / (double) g_q14_calls : 0.0);
        fprintf(stderr, "QSPLIT norm=%.3f mm=%.3f clip=%.3f  (gate=%.3f rms=%.3f rank=%d)\n",
                g_q_norm, g_q_mm, g_q_clip, g_q_gate, g_q_rms, g_q_rank);
        fprintf(stderr, "QSPLIT calls=%ld  (%.3f ms/call)\n", g_q_calls,
                g_q_calls ? g_q_mm * 1e3 / (double)g_q_calls : 0.0);
    }
    fprintf(stderr, "PHASE_EXPTYPE");
    for (int i = 0; i < IN2_TYPE_SLOTS; ++i) if (g_ph_exty[i] > 0.005 || g_ph_extyn[i] > 0) fprintf(stderr, " ty%d=%.3f/%ld", i, g_ph_exty[i], g_ph_extyn[i]);
    fprintf(stderr, "\n");
    fprintf(stderr, "PHASE_TYPE");
    for (int i = 0; i < 64; ++i) if (g_ph_ty[i] > 0.005 || g_ph_tyn[i] > 0) fprintf(stderr, " ty%d=%.3f/%ld", i, g_ph_ty[i], g_ph_tyn[i]);
    /* Bytes per value were a hand-written table (34/32, 66/256, 210/256, ...) -- a second statement of every block layout,
     * which is how a wrong entry can survive while the kernel is right. Ask gguf_reader for both halves instead. */
    double bpv[64]; for (int i = 0; i < 64; ++i) { const int e = gguf_block_elems(i);
        const int64_t bb = e > 0 ? gguf_raw_size(i, e) : 0; bpv[i] = (e > 0 && bb > 0) ? (double) bb / (double) e : 0.0; }
    { double tb=0.0;
      fprintf(stderr, "\n    PHASE_BYTES");
      for (int i = 0; i < 64; ++i) if (in2_ty_macs[i] > 0.0) { const double b=in2_ty_macs[i]*(bpv[i]>0?bpv[i]:1.06); tb+=b;
          fprintf(stderr, " ty%d=%.0fMB", i, b/1e6); }
      fprintf(stderr, "  TOTAL=%.1f GB over the run\n", tb/1e9); }
    fprintf(stderr, "\n    PHASE_RATE");
    for (int i = 0; i < 64; ++i)
        if (g_ph_ty[i] > 0.005 && in2_ty_macs[i] > 0.0)
            fprintf(stderr, " ty%d=%.1fG/s", i, in2_ty_macs[i] / g_ph_ty[i] / 1e9);
    fprintf(stderr, "\n");
}

in2_ph_scope in2_ph_enter(int idx)
{
    in2_ph_scope s; s.idx = idx; s.t0 = 0.0;
    if (g_ph_on < 0) {
        g_ph_on = getenv("IN2_PHASE") != NULL;
        if (g_ph_on) atexit(in2_ph_dump);
        if (getenv("IN2_PARTS")) atexit(in2_parts_dump);
    }
    if (g_ph_on != 1) return s;
    /* Master thread only. g_ph is global while the depth counter is __thread, so letting every worker accumulate made
     * the sum (2.082 s) exceed the wall (1.18 s) -- impossible on a critical path. Counting only thread 0 measures the
     * path the token actually takes, including its wait at each barrier. */
    if (omp_get_thread_num() != 0) { g_ph_depth++; return s; }
    if (g_ph_depth == 0) s.t0 = omp_get_wtime();
    g_ph_depth++;
    return s;
}
