#ifdef _OPENMP
#include <omp.h>
#endif
/* wubu_inkling2_load.c -- EG-118 step 2: resolve the runtime tensor map.
 *
 * Step 1 (wubu_inkling2_meta.c) proved the file can be read and described. This step turns that into
 * something a forward pass can index: every tensor the graph needs, resolved to (info, file offset),
 * with a required/optional flag per family taken from the measured census rather than from a guess.
 *
 * The census, from the file itself:
 *   21 families on every layer
 *   13 more on the 12 loop layers  (loop_{attn,k,v,mlp}_{down,gain,forget} + attn_res_query)
 *    5 more on the 4 full-attention layers (5, 11, 17, 23): q/k/v input norms + k/v dynamic conv proj
 *    2 scale companions on 20 of 24 layers (ffn_{gate_up,down}_exps.scale)
 * The loop gate names map to the four message slots as attn=query, k=key, v=value, mlp=mlp, which is
 * the split the reference implementation uses (messages.unbind(-2)).
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "wubu_inkling2.h"
#include "wubu_clock.h"

/* Resolution through the step-1 naming helpers, so both steps agree on what a tensor is called. */
static int resolve_layer(gguf_ctx *ctx, int il, const char *family, int64_t base, wubu_in2_tensor_t *out,
                         int required)
{
    char name[160];
    out->info = NULL;
    out->file_offset = 0;
    out->required = required;
    if (!wubu_inkling2_layer_tensor(ctx, il, family, name, sizeof name)) return 0;
    gguf_tensor_info *ti = gguf_find_tensor(ctx, name);
    if (!ti) return 0;
    out->info = ti;
    out->file_offset = base + (int64_t)ti->data_offset;
    return 1;
}

static int resolve_global(gguf_ctx *ctx, const char *name, int64_t base, wubu_in2_tensor_t *out, int required)
{
    out->info = NULL;
    out->file_offset = 0;
    out->required = required;
    gguf_tensor_info *ti = NULL;
    if (wubu_inkling2_global_tensor(ctx, name, &ti) != 1 || !ti) return 0;
    out->info = ti;
    out->file_offset = base + (int64_t)ti->data_offset;
    return 1;
}

/* Full-attention layer set: every 6th layer from 5. Derived from the config rather than hard-coded so a
 * different Inkling size uses the same rule. */
static int is_full_attn_layer(const wubu_inkling2_cfg_t *cfg, int il)
{
    if (cfg->attn_res_block <= 1) return il == cfg->n_layer_phys - 1;
    return (il % cfg->attn_res_block) == (cfg->attn_res_block - 1);
}

int wubu_inkling2_load(gguf_ctx *ctx, const wubu_inkling2_cfg_t *cfg, wubu_inkling2_model_t *m)
{
    if (!ctx || !cfg || !m) return WUBU_INKLING2_ERR_MISSING;
    /* Pool size is pinned by src/wubu_omp_pool.c, which re-execs with OMP_NUM_THREADS set. Doing it here is too late:
     * libgomp reads the environment in its own constructor, before main. Measured: this version still issued 1,559
     * clone3 calls per 4 tokens; the constructor version issues 7. */
    memset(m, 0, sizeof *m);
    m->n_layer = cfg->n_layer_phys;

    const int64_t base = (int64_t)ctx->data_blob_offset;

    /* Globals. token_embd_norm is the embedding norm the reference applies before layer 0. */
    resolve_global(ctx, "token_embd.weight",      base, &m->tok_embd,  1);
    resolve_global(ctx, "output.weight",          base, &m->out_w,     1);
    resolve_global(ctx, "output_norm.weight",     base, &m->out_norm,  1);
    resolve_global(ctx, "output_res_query.weight", base, &m->out_res_q, 0);
    /* Optional, because the published file has no global with this name: it carries a per-block
     * blk.N.loop_msg_query.weight [d, 4] instead. Nothing in the forward path reads m->msg_query (grep:
     * resolved here and in the census only), so requiring it rejected a valid model over a tensor that
     * changes no arithmetic. Recorded as absent instead of fatal. */
    resolve_global(ctx, "loop_res_query.weight",  base, &m->msg_query, 0);
    resolve_global(ctx, "loop_kv_res_query.weight", base, &m->final_res_q, 0);

    static const char *slots[4] = { "attn", "k", "v", "mlp" };

    for (int il = 0; il < m->n_layer; ++il) {
        wubu_in2_layer_t *L = &m->layer[il];
        L->is_full_attn = is_full_attn_layer(cfg, il);
        L->is_loop_layer = (il >= cfg->loop_core_start && il < cfg->loop_core_end);

        /* 21 near-universal families. attn_norm is the exception: the 4 full-attention layers have no
         * attn_norm at all, because their per-q/k/v input norms replace it (verified: blk.5/11/17/23
         * are the only blocks without blk.N.attn_norm.weight). */
        resolve_layer(ctx, il, "attn_norm.weight",        base, &L->attn_norm, L->is_full_attn ? 0 : 1);
        resolve_layer(ctx, il, "attn_q.weight",           base, &L->wq,        1);
        resolve_layer(ctx, il, "attn_k.weight",           base, &L->wk,        1);
        resolve_layer(ctx, il, "attn_v.weight",           base, &L->wv,        1);
        resolve_layer(ctx, il, "attn_output.weight",      base, &L->wo,        1);
        resolve_layer(ctx, il, "attn_gate.weight",        base, &L->wgate,     1);
        resolve_layer(ctx, il, "attn_rel.weight",         base, &L->wrel,      1);
        resolve_layer(ctx, il, "attn_rel_bias.weight",    base, &L->rel_bias,  1);
        resolve_layer(ctx, il, "attn_q_clip.weight",      base, &L->q_clip,    1);
        resolve_layer(ctx, il, "attn_rel_clip.weight",    base, &L->rel_clip,  1);
        resolve_layer(ctx, il, "attn_sink_proj.weight",   base, &L->sink,      1);
        resolve_layer(ctx, il, "attn_k_conv.weight",      base, &L->k_conv,    1);
        resolve_layer(ctx, il, "attn_v_conv.weight",      base, &L->v_conv,    1);
        resolve_layer(ctx, il, "attn_post_conv.weight",   base, &L->attn_post_conv, 1);
        resolve_layer(ctx, il, "ffn_norm.weight",         base, &L->ffn_norm,  1);
        resolve_layer(ctx, il, "ffn_gate_up_exps.weight", base, &L->gate_up,   1);
        resolve_layer(ctx, il, "ffn_down_exps.weight",    base, &L->down,      1);
        resolve_layer(ctx, il, "ffn_gate_inp.weight",     base, &L->router,    1);
        resolve_layer(ctx, il, "exp_probs_b.bias",        base, &L->exp_bias,  1);
        resolve_layer(ctx, il, "ffn_post_conv.weight",    base, &L->ffn_post_conv, 1);
        resolve_layer(ctx, il, "ffn_res_query.weight",    base, &L->ffn_res_q, 1);
        /* Optional, because only the 12 loop-core blocks carry one. This is the tensor the published file has
         * instead of the two globals, and until now nothing resolved it: the forward asked for the global names,
         * got NULL, and silently ran every loop pass with no messages at all. */
        resolve_layer(ctx, il, "loop_msg_query.weight",   base, &L->loop_msg_query, 0);

        /* Optional: per-expert scales (20 of 24 layers) - the runtime multiplier that takes the
         * expert weights from +-hundreds down to the same range as the dense tensors. */
        if (!resolve_layer(ctx, il, "ffn_gate_up_exps.scale", base, &L->gate_up_scale, 1))
            L->gate_up_scale.required = 0;
        if (!resolve_layer(ctx, il, "ffn_down_exps.scale", base, &L->down_scale, 1))
            L->down_scale.required = 0;

        /* Depth-mix query: present on every layer except 0, so the block residual runs from layer 1
         * onward and not only inside the loop core. Resolving it only for loop layers would have
         * silently dropped the mix across layers 1..5 and 18..23. */
        resolve_layer(ctx, il, "attn_res_query.weight", base, &L->attn_res_q, il >= 1 ? 1 : 0);

        /* Loop layers: the four message gates.
         *
         * TWO SPELLINGS AGAIN. This engine's slot names are attn/k/v/mlp; the published Inkling-2-Mini
         * file names them q/k/v/ffn with a "_ctrl" infix (blk.6.loop_q_ctrl_gain.weight). The mapping is
         * derived, not assumed: k and v are spelled identically in both, and the two slot sets are the
         * same size with the same shapes ([gate_rank, d] for gain/forget, [2d, gate_rank] for down,
         * measured with gguf dims). Only two names are left unmatched on each side, so q->attn and
         * ffn->mlp follow by elimination rather than by guess. */
        static const char *slots_pub[4] = { "q", "k", "v", "ffn" };
        if (L->is_loop_layer) {
            for (int s = 0; s < 4; ++s) {
                char fam[48];
                if (!resolve_layer(ctx, il, (snprintf(fam, sizeof fam, "loop_%s_down.weight", slots[s]), fam),
                                   base, &L->loop_down[s], 1)) {
                    snprintf(fam, sizeof fam, "loop_%s_ctrl_down.weight", slots_pub[s]);
                    resolve_layer(ctx, il, fam, base, &L->loop_down[s], 1);
                }
                if (!resolve_layer(ctx, il, (snprintf(fam, sizeof fam, "loop_%s_gain.weight", slots[s]), fam),
                                   base, &L->loop_gain[s], 1)) {
                    snprintf(fam, sizeof fam, "loop_%s_ctrl_gain.weight", slots_pub[s]);
                    resolve_layer(ctx, il, fam, base, &L->loop_gain[s], 1);
                }
                if (!resolve_layer(ctx, il, (snprintf(fam, sizeof fam, "loop_%s_forget.weight", slots[s]), fam),
                                   base, &L->loop_forget[s], 1)) {
                    snprintf(fam, sizeof fam, "loop_%s_ctrl_forget.weight", slots_pub[s]);
                    resolve_layer(ctx, il, fam, base, &L->loop_forget[s], 1);
                }
            }
        }

        /* Full-attention layers: separate q/k/v input norms and the dynamic-tap conv projections. */
        if (L->is_full_attn) {
            resolve_layer(ctx, il, "attn_q_inp_norm.weight", base, &L->q_inp_norm, 1);
            resolve_layer(ctx, il, "attn_k_inp_norm.weight", base, &L->k_inp_norm, 1);
            resolve_layer(ctx, il, "attn_v_inp_norm.weight", base, &L->v_inp_norm, 1);
            resolve_layer(ctx, il, "attn_k_conv_proj.weight", base, &L->k_conv_proj, 1);
            resolve_layer(ctx, il, "attn_v_conv_proj.weight", base, &L->v_conv_proj, 1);
        }
    }

    /* Census: count absent required tensors and absent optional ones separately. A missing required
     * tensor means the forward pass would silently read zeros, so the load reports it as an error. */
    m->n_missing_required = 0;
    m->n_optional_absent = 0;

    wubu_in2_tensor_t *globals[] = { &m->tok_embd, &m->out_w, &m->out_norm,
                                     &m->out_res_q, &m->msg_query, &m->final_res_q };
    for (size_t i = 0; i < sizeof globals / sizeof globals[0]; ++i) {
        if (globals[i]->info) continue;
        if (globals[i]->required) ++m->n_missing_required; else ++m->n_optional_absent;
    }

    for (int il = 0; il < m->n_layer; ++il) {
        wubu_in2_layer_t *L = &m->layer[il];
        wubu_in2_tensor_t *fields[] = {
            &L->attn_norm, &L->wq, &L->wk, &L->wv, &L->wo, &L->wgate, &L->wrel, &L->rel_bias,
            &L->q_clip, &L->rel_clip, &L->sink, &L->k_conv, &L->v_conv, &L->attn_post_conv,
            &L->ffn_norm, &L->gate_up, &L->down, &L->router, &L->exp_bias, &L->ffn_post_conv,
            &L->ffn_res_q, &L->gate_up_scale, &L->down_scale,
        };
        static const char *fnames[] = {
            "attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "attn_gate", "attn_rel",
            "attn_rel_bias", "attn_q_clip", "attn_rel_clip", "attn_sink_proj", "attn_k_conv",
            "attn_v_conv", "attn_post_conv", "ffn_norm", "ffn_gate_up_exps", "ffn_down_exps",
            "ffn_gate_inp", "exp_probs_b", "ffn_post_conv", "ffn_res_query", "gate_up_scale",
            "down_scale",
        };
        for (size_t i = 0; i < sizeof fields / sizeof fields[0]; ++i) {
            if (fields[i]->info) continue;
            if (fields[i]->required) {
                ++m->n_missing_required;
                if (getenv("IN2_VERBOSE")) fprintf(stderr, "  MISSING blk.%d.%s\n", il, fnames[i]);
            } else ++m->n_optional_absent;
        }
        if (L->is_loop_layer) {
            wubu_in2_tensor_t *lf[] = { &L->attn_res_q };
            for (size_t i = 0; i < sizeof lf / sizeof lf[0]; ++i)
                if (!lf[i]->info && lf[i]->required) ++m->n_missing_required;
            for (int s = 0; s < 4; ++s) {
                wubu_in2_tensor_t *g[] = { &L->loop_down[s], &L->loop_gain[s], &L->loop_forget[s] };
                for (int k = 0; k < 3; ++k)
                    if (!g[k]->info && g[k]->required) ++m->n_missing_required;
            }
        }
        if (L->is_full_attn) {
            wubu_in2_tensor_t *f[] = { &L->q_inp_norm, &L->k_inp_norm, &L->v_inp_norm,
                                       &L->k_conv_proj, &L->v_conv_proj };
            static const char *fn[] = { "attn_q_inp_norm", "attn_k_inp_norm", "attn_v_inp_norm",
                                        "attn_k_conv_proj", "attn_v_conv_proj" };
            for (size_t i = 0; i < sizeof f / sizeof f[0]; ++i)
                if (!f[i]->info && f[i]->required) {
                    ++m->n_missing_required;
                    if (getenv("IN2_VERBOSE")) fprintf(stderr, "  MISSING blk.%d.%s\n", il, fn[i]);
                }
        }
    }

    return m->n_missing_required ? WUBU_INKLING2_ERR_MISSING_TENSOR : WUBU_INKLING2_OK;
}

void wubu_inkling2_model_print(const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg)
{
    static const char *cls[3] = { "pre/post", "loop    ", "full    " };
    printf("physical layers %d (logical %d), core %d..%d x%d loops\n",
           m->n_layer, cfg->n_layer, cfg->loop_core_start, cfg->loop_core_end - 1, cfg->n_loops);
    for (int il = 0; il < m->n_layer; ++il) {
        const wubu_in2_layer_t *L = &m->layer[il];
        int n = 0, nopt = 0;
        const wubu_in2_tensor_t *f[] = {
            &L->attn_norm, &L->wq, &L->wk, &L->wv, &L->wo, &L->wgate, &L->wrel, &L->rel_bias,
            &L->q_clip, &L->rel_clip, &L->sink, &L->k_conv, &L->v_conv, &L->attn_post_conv,
            &L->ffn_norm, &L->gate_up, &L->down, &L->router, &L->exp_bias, &L->ffn_post_conv,
            &L->ffn_res_q, &L->attn_res_q,
        };
        for (size_t i = 0; i < sizeof f / sizeof f[0]; ++i) if (f[i]->info) ++n;
        for (int s = 0; s < 4; ++s) {
            if (L->loop_down[s].info) ++n;
            if (L->loop_gain[s].info) ++n;
            if (L->loop_forget[s].info) ++n;
        }
        if (L->gate_up_scale.info) ++nopt;
        if (L->down_scale.info) ++nopt;
        if (L->q_inp_norm.info) ++n;
        printf("  blk.%02d %s %2d resolved (+%d scales) %s%s\n", il, cls[L->is_full_attn ? 2 : (L->is_loop_layer ? 1 : 0)],
               n, nopt, L->is_loop_layer ? "loop " : "", L->is_full_attn ? "full-attn" : "");
    }
    printf("missing required: %d   optional absent: %d\n", m->n_missing_required, m->n_optional_absent);
}

/* Map the whole GGUF once instead of seeking and reading per call.
 *
 * The engine was reading the model from disk PER ROW: in2_dequant_slice mallocs, _fseeki64 + fread, dequantises,
 * frees. Fusing dequantisation into the dot made that worse, not better - one read per row means 8 experts x
 * (2304 + 2304) rows = 36,864 reads per layer, x 20 sliding layers x 3 loop passes = 2,211,840 seek+read pairs
 * plus mallocs for every single token. At 20-50 us per pair that is 44-111 s, which is the measured 77 s/token:
 * the engine was never compute-bound, it was syscall-bound, and it delivered 0.17 GFLOP/s (0.2% of one core's
 * AVX2 peak) with an effective 14 MB/s of weight bandwidth against 40-60 GB/s of DDR5.
 *
 * A read-only mapping turns every one of those into a memcpy from the page cache. The file is 8.4 GB and the box
 * has 16 GB, so after the first pass it stays resident; if the OS does evict, it faults back a 4 KB page rather
 * than paying a seek. Falls back to the seek/fread path if mapping is unavailable, so behaviour is unchanged
 * where it cannot work. */
#ifdef _WIN32
static HANDLE  g_map_h = NULL;
static const unsigned char *g_view = NULL;
static int64_t g_view_size = 0;
/* Fault the mapped model in as one batched request instead of one page fault at a time. A decode step touches ~1.5 GB
 * of weights; when the mapping is larger than the working set Windows trims it between steps and every re-touch costs a
 * soft fault - measured 83,000-107,000 faults per step on this model, with zero disk reads, because the pages are in the
 * file cache and only the PTEs are gone. PrefetchVirtualMemory is the supported way to install those PTEs in bulk.
 * Returns the number of bytes the OS accepted, so the caller can tell "not supported" (0) from "done". */
static int in2_try_map(gguf_ctx *ctx);   /* defined below; prefetch_all may run before the first tensor read */

int64_t wubu_inkling2_prefetch_all(gguf_ctx *ctx)
{
#ifdef _WIN32
    /* The mapping is created lazily on the first tensor read, so a caller that runs before any tensor access would
     * otherwise prefetch nothing at all. Map now if needed. */
    if (!g_view && ctx) in2_try_map(ctx);
    if (!g_view || g_view_size <= 0) return 0;
    /* WIN32_MEMORY_RANGE_ENTRY / PrefetchVirtualMemory need _WIN32_WINNT >= 0x0602, which this mingw default does not
     * define, so declare the ABI here and resolve the entry point at runtime. That also degrades cleanly on a system
     * without the API instead of failing to link. */
    typedef struct { PVOID VirtualAddress; SIZE_T NumberOfBytes; } wubu_mem_range;
    typedef BOOL (WINAPI *wubu_pvm_fn)(HANDLE, ULONG_PTR, wubu_mem_range *, ULONG);
    static wubu_pvm_fn pvm = (wubu_pvm_fn) (void *) 0;
    static int probed = 0;
    if (!probed) {
        HMODULE k = GetModuleHandleA("kernel32.dll");
        pvm = k ? (wubu_pvm_fn) (void *) GetProcAddress(k, "PrefetchVirtualMemory") : NULL;
        probed = 1;
    }
    if (!pvm) return 0;
    wubu_mem_range range;
    range.VirtualAddress = (PVOID) g_view;
    range.NumberOfBytes = (SIZE_T) g_view_size;
    /* Advisory: under memory pressure the OS may fault in only part of the range, so the return value is a success flag
     * rather than a byte count. */
    return pvm(GetCurrentProcess(), 1, &range, 0) ? g_view_size : 0;
#else
    return 0;
#endif


}
static int     g_map_state = 0;   /* 0 = untried, 1 = mapped, -1 = unavailable */

static int in2_try_map(gguf_ctx *ctx)
{
    if (g_map_state) return g_map_state > 0;
    g_map_state = -1;
    if (getenv("IN2_NO_MAP")) return 0;   /* A/B: sequential read into a buffer instead of faulting mapped pages */
    if (getenv("IN2_MAPTRACE")) fprintf(stderr, "MAP attempt file=%p\n", (void *)ctx->file);
    if (!ctx->file) return 0;
    const int fd = _fileno(ctx->file);
    if (fd < 0) return 0;
    const intptr_t osf = _get_osfhandle(fd);
    if (osf == -1) return 0;
    const int64_t size = _filelengthi64(fd);
    if (size <= 0) return 0;
    g_map_h = CreateFileMappingA((HANDLE)osf, NULL, PAGE_READONLY,
                                 (DWORD)((uint64_t)size >> 32), (DWORD)((uint64_t)size & 0xffffffffu), NULL);
    if (!g_map_h) return 0;
    g_view = (const unsigned char *)MapViewOfFile(g_map_h, FILE_MAP_READ, 0, 0, 0);
    if (!g_view) { CloseHandle(g_map_h); g_map_h = NULL; return 0; }
    g_view_size = size;
    g_map_state = 1;
    if (getenv("IN2_MAPTRACE")) fprintf(stderr, "MAP ok size=%lld view=%p\n", (long long)size, (void *)g_view);
    return 1;
}
#endif

/* Direct view of a tensor in the file mapping. The kernels take a const row pointer and a stride, so they can read
 * the mapping in place - copying each matrix out first was ~1.7 GB per decode token of pure memcpy on data that is
 * already mapped and never modified. NULL when the mapping is unavailable, in which case callers fall back to read. */
#if !defined(_WIN32)
/* Read-only view of the model file. Declared here, before every reader, so prefetch_all and map_ptr
 * both see one set of bounds. */
static const unsigned char *g_view = NULL;
static int64_t g_view_size = 0;
static int     g_map_state = 0;   /* 0 = untried, 1 = mapped, -1 = unavailable */
static int in2_try_map(gguf_ctx *ctx);   /* defined below; prefetch_all runs first */

/* POSIX mapping: the same mechanism the Windows path uses, spelled the way this OS spells it.
 * A read-only MAP_PRIVATE view of the whole model file lets the row kernels read in place -- copying a
 * matrix out first costs ~1.7 GB of memcpy per decode token on data that is already mapped and never
 * written. posix_madvise(POSIX_MADV_WILLNEED) is the prefetch: POSIX-standard, no feature macro, and
 * advisory in exactly the way PrefetchVirtualMemory is (so success is the range size and refusal 0). */
#include <sys/mman.h>
#include <unistd.h>

int64_t wubu_inkling2_prefetch_all(gguf_ctx *ctx)
{
    if (!g_view && ctx) in2_try_map(ctx);
    if (!g_view || g_view_size <= 0) return 0;
    if (posix_madvise((void *)g_view, (size_t)g_view_size, POSIX_MADV_WILLNEED) != 0) return 0;
    return g_view_size;
}

static int in2_try_map(gguf_ctx *ctx)
{
    if (g_map_state) return g_map_state > 0;
    g_map_state = -1;
    if (getenv("IN2_NO_MAP")) return 0;   /* A/B: sequential read instead of faulting mapped pages */
    if (getenv("IN2_MAPTRACE")) fprintf(stderr, "MAP attempt file=%p\n", ctx ? (void *)ctx->file : NULL);
    if (!ctx || !ctx->file) return 0;
    const int fd = fileno(ctx->file);
    if (fd < 0) return 0;
    const off_t size = lseek(fd, 0, SEEK_END);
    if (size <= 0) return 0;
    /* NOTE: madvise(MADV_WILLNEED) here was measured as noise (2.312/2.341 s against 2.318/2.438 s without) and
     * MAP_POPULATE was worse (2.507/2.564 s). The data_blob mapping in gguf_reader.c already issues WILLNEED, so this
     * one added nothing. Removed rather than kept as a plausible-looking optimisation that changes no measurement. */
    void *v = mmap(NULL, (size_t)size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (v == MAP_FAILED) return 0;
    g_view = (const unsigned char *)v;
    g_view_size = (int64_t)size;
    g_map_state = 1;
    if (getenv("IN2_MAPTRACE")) fprintf(stderr, "MAP ok size=%lld view=%p\n", (long long)g_view_size, v);
    return 1;
}
#endif

/* Bounds-checked mapping. wubu_inkling2_map_ptr validates only that the START is inside the view, so a per-expert slab
 * whose extent runs past the end of the file is handed back as a legal pointer -- and the bytes the kernel then reads
 * are whatever the page after the mapping happens to hold, not the tensor. This variant rejects the whole slice. */
const unsigned char *wubu_inkling2_map_ptr(gguf_ctx *ctx, const wubu_in2_tensor_t *t);
const unsigned char *wubu_inkling2_map_ptr_n(gguf_ctx *ctx, const wubu_in2_tensor_t *t, size_t nbytes)
{
    if (!in2_try_map(ctx)) return NULL;
    const unsigned char *p = wubu_inkling2_map_ptr(ctx, t);
    if (!p) return NULL;
    if (g_view_size <= 0) return NULL;
    if (t->file_offset < 0) return NULL;
    if ((uint64_t)t->file_offset + (uint64_t)nbytes > (uint64_t)g_view_size) return NULL;
    return p;
}

const unsigned char *wubu_inkling2_map_ptr(gguf_ctx *ctx, const wubu_in2_tensor_t *t)
{
#ifdef _WIN32
    if (!ctx || !t || !t->info || t->file_offset < 0) return NULL;
    if (!in2_try_map(ctx)) return NULL;
    if (t->file_offset > g_view_size) return NULL;
    return g_view + t->file_offset;
#else
    /* POSIX: same check against the mmap'd view. */
    if (!ctx || !t || !t->info) return NULL;
    if (!in2_try_map(ctx)) return NULL;
    if (t->file_offset < 0 || t->file_offset > g_view_size) return NULL;
    return g_view + t->file_offset;
#endif
#if 0
    (void)ctx; (void)t;
    return NULL;
#endif
}

int wubu_inkling2_read(gguf_ctx *ctx, const wubu_in2_tensor_t *t, void *dst, int64_t nbytes)
{
    if (!ctx || !t || !t->info) return WUBU_INKLING2_ERR_MISSING_TENSOR;
#ifdef _WIN32
    if (t->file_offset >= 0 && in2_try_map(ctx)) {
        if (t->file_offset > g_view_size || nbytes < 0 || t->file_offset + nbytes > g_view_size)
            return WUBU_INKLING2_ERR_IO;
        memcpy(dst, g_view + t->file_offset, (size_t)nbytes);
        return WUBU_INKLING2_OK;
    }
#endif
    /* 64-bit seek: offsets in this file exceed 2 GB and a 32-bit seek silently reads the wrong bytes.
     *
     * pread, NOT fseek+fread. The MoE lanes dequantise experts in an OpenMP team over ONE shared FILE*, and
     * fseek/fread share a single file position: two threads interleave, each lands on the other's bytes, and a
     * whole 256-element block decodes from another expert's data. The result is garbage that is frequently NaN,
     * varies from run to run, and returns OK because every individual fread succeeded. pread carries the offset in
     * the call, so it cannot be raced, and it leaves the stream position untouched for the sequential paths. */
    const int fd = fileno(ctx->file);
    if (fd >= 0) {
        int64_t got = 0;
        while (got < nbytes) {
            const ssize_t r = pread(fd, (char *)dst + got, (size_t)(nbytes - got), (off_t)(t->file_offset + got));
            if (r <= 0) return WUBU_INKLING2_ERR_IO;
            got += r;
        }
        return WUBU_INKLING2_OK;
    }
    if (wubu_fseek64(ctx->file, t->file_offset, SEEK_SET) != 0) return WUBU_INKLING2_ERR_IO;
    if (fread(dst, 1, (size_t)nbytes, ctx->file) != (size_t)nbytes) return WUBU_INKLING2_ERR_IO;
    return WUBU_INKLING2_OK;
}

/* Read at a byte offset inside a tensor. Same mmap/seek rules as the whole-tensor reader, which is 64-bit on
 * purpose: offsets in this file exceed 2 GB. */
static int in2_read_off(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t off, void *dst, int64_t nbytes)
{
    if (!ctx || !t || !t->info) return WUBU_INKLING2_ERR_MISSING_TENSOR;
    const int64_t base = t->file_offset + off;
#ifdef _WIN32
    if (t->file_offset >= 0 && in2_try_map(ctx)) {
        if (base < 0 || nbytes < 0 || base + nbytes > g_view_size) return WUBU_INKLING2_ERR_IO;
        memcpy(dst, g_view + base, (size_t)nbytes);
        return WUBU_INKLING2_OK;
    }
#endif
    const int fd = fileno(ctx->file);
    if (fd >= 0) {
        int64_t got = 0;
        while (got < nbytes) {
            const ssize_t r = pread(fd, (char *)dst + got, (size_t)(nbytes - got), (off_t)(base + got));
            if (r <= 0) return WUBU_INKLING2_ERR_IO;
            got += r;
        }
        return WUBU_INKLING2_OK;
    }
    if (wubu_fseek64(ctx->file, base, SEEK_SET) != 0) return WUBU_INKLING2_ERR_IO;
    if (fread(dst, 1, (size_t)nbytes, ctx->file) != (size_t)nbytes) return WUBU_INKLING2_ERR_IO;
    return WUBU_INKLING2_OK;
}

/* Dequantise ONE row of a 2-D tensor. Row `r` of a ggml block format starts on a block boundary whenever the row
 * length is a multiple of the block size, so this produces exactly the floats the whole-tensor dequant would put in
 * that slice - it is a memory-traffic change, not an arithmetic one. Embedding lookups used to dequantise the entire
 * 201024 x 2304 matrix (1.85 GB) to read a single 2304-float row, on every token, and it could never be cached
 * because it is far past any sane cache budget. */
int wubu_inkling2_read_row_f32(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t row, float *dst, int64_t max_elems)
{
    if (!ctx || !t || !t->info || !dst || row < 0) return WUBU_INKLING2_ERR_MISSING_TENSOR;
    const gguf_tensor_info *ti = t->info;
    if (ti->n_dims != 2) return WUBU_INKLING2_ERR_SHAPE;
    const int64_t n = ti->dims[0];
    if (n > max_elems || row >= ti->dims[1]) return WUBU_INKLING2_ERR_SHAPE;

    if (ti->ggml_type == 0)   /* F32: the row is a plain slice */
        return in2_read_off(ctx, t, row * n * 4, dst, n * 4);

    /* Row-addressability without a block-size table: the tensor's total raw size must be exactly rows x row_bytes. If
     * the row length were not a whole number of blocks, gguf_raw_size would round up and that identity would fail, so
     * the caller falls back to the whole-tensor path instead of reading misaligned blocks. */
    const int64_t row_bytes = gguf_raw_size(ti->ggml_type, n);
    const int64_t total_bytes = gguf_raw_size(ti->ggml_type, n * ti->dims[1]);
    if (row_bytes <= 0 || total_bytes != row_bytes * ti->dims[1]) return WUBU_INKLING2_ERR_SHAPE;
    unsigned char *raw = (unsigned char *)malloc((size_t)row_bytes);
    if (!raw) return WUBU_INKLING2_ERR_IO;
    int rc = in2_read_off(ctx, t, row * row_bytes, raw, row_bytes);
    if (rc == WUBU_INKLING2_OK) gguf_dequantize(raw, ti->ggml_type, n, dst);
    free(raw);
    return rc;
}

int wubu_inkling2_read_f32(gguf_ctx *ctx, const wubu_in2_tensor_t *t, float *dst, int64_t max_elems)
{
    if (!ctx || !t || !t->info || !dst) return WUBU_INKLING2_ERR_MISSING_TENSOR;
    const gguf_tensor_info *ti = t->info;
    int64_t ne = 1;
    for (int d = 0; d < ti->n_dims; ++d) ne *= ti->dims[d];
    if (ne > max_elems) return WUBU_INKLING2_ERR_SHAPE;

    if (ti->ggml_type == 0) {  /* F32: straight read */
        return wubu_inkling2_read(ctx, t, dst, ne * 4);
    }
    const int64_t nbytes = gguf_raw_size(ti->ggml_type, ne);
    if (nbytes <= 0) return WUBU_INKLING2_ERR_UNKNOWN_TYPE;
    unsigned char *raw = (unsigned char *)malloc((size_t)nbytes);
    if (!raw) return WUBU_INKLING2_ERR_IO;
    int rc = wubu_inkling2_read(ctx, t, raw, nbytes);
    if (rc == WUBU_INKLING2_OK) gguf_dequantize(raw, ti->ggml_type, ne, dst);
    free(raw);
    return rc;
}
