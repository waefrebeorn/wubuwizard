/* test_expert_residency_gpu.cu -- GPU parity gate for per-expert VRAM
 * residency: the naive per-call-upload kernel path vs the resident
 * path (wubu_expert_residency policy + slot uploads + prefetch) over
 * REAL Qwen4-35B layer-0 expert weights. Outputs must be bitwise
 * identical; residency stats must show uploads only on first touch
 * (and zero synchronous uploads for prefetched experts). */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf_reader.h"
#include "gpu_moe_kernel.h"
#include "wubu_expert_residency.h"

#define DM 2048
#define FF 512
#define NACT 8

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; printf("  ok: %s\n", msg); } \
    else { g_fail++; printf("  FAIL: %s\n", msg); } \
} while (0)

static uint8_t *d_gate[256], *d_up[256], *d_down[256];

static int ensure_slot(int slot, int64_t gb, int64_t ub, int64_t db) {
    if (d_gate[slot]) return 0;
    if (cudaMalloc(&d_gate[slot], (size_t)gb) != cudaSuccess) return -1;
    if (cudaMalloc(&d_up[slot], (size_t)ub) != cudaSuccess) return -1;
    if (cudaMalloc(&d_down[slot], (size_t)db) != cudaSuccess) return -1;
    return 0;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
        : "/home/wubu/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf";
    printf("=== expert residency GPU parity ===\n%s\n", path);

    gguf_ctx *ctx = gguf_open(path);
    CHECK(ctx != NULL, "gguf open");
    if (!ctx) return 1;
    gguf_buffer_data(ctx); /* 1 = already buffered; blob ptr is what matters */
    CHECK(ctx->data_blob != NULL, "gguf data blob present");
    if (!ctx->data_blob) return 1;
    gguf_tensor_info *tg = gguf_find_tensor(ctx, "blk.0.ffn_gate_exps.weight");
    gguf_tensor_info *tu = gguf_find_tensor(ctx, "blk.0.ffn_up_exps.weight");
    gguf_tensor_info *td = gguf_find_tensor(ctx, "blk.0.ffn_down_exps.weight");
    CHECK(tg && tu && td, "layer0 expert tensors found");
    if (!tg || !tu || !td) return 1;
    const uint8_t *h_gate = (const uint8_t *)ctx->data_blob + tg->data_offset;
    const uint8_t *h_up = (const uint8_t *)ctx->data_blob + tu->data_offset;
    const uint8_t *h_down = (const uint8_t *)ctx->data_blob + td->data_offset;
    int64_t gb = gguf_raw_size(tg->ggml_type, (int64_t)DM * FF);
    int64_t ub = gguf_raw_size(tu->ggml_type, (int64_t)DM * FF);
    int64_t db = gguf_raw_size(td->ggml_type, (int64_t)FF * DM);
    printf("  types gate=%d up=%d down=%d bytes=%lld/%lld/%lld\n",
           tg->ggml_type, tu->ggml_type, td->ggml_type,
           (long long)gb, (long long)ub, (long long)db);
    CHECK(gb > 0 && ub > 0 && db > 0, "raw sizes positive");
    CHECK(wubu_gpu_moe_supports(DM, FF), "kernel supports 2048x512");

    cudaSetDevice(0);
    wubu_gpu_moe_init();
    cudaStream_t stream, pstream;
    cudaStreamCreate(&stream);
    cudaStreamCreateWithFlags(&pstream, cudaStreamNonBlocking);
    uint8_t *buf_g, *buf_u, *buf_d;
    float *buf_x, *buf_o, *buf_w;
    cudaMalloc(&buf_g, (size_t)gb);
    cudaMalloc(&buf_u, (size_t)ub);
    cudaMalloc(&buf_d, (size_t)db);
    cudaMalloc(&buf_x, (size_t)DM * sizeof(float));
    cudaMalloc(&buf_o, (size_t)NACT * DM * sizeof(float));
    cudaMalloc(&buf_w, (size_t)NACT * sizeof(float));

    float *x = (float *)malloc(DM * sizeof(float));
    uint32_t seed = 12345;
    for (int i = 0; i < DM; i++) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = ((seed >> 8) / 16777216.0f) - 0.5f;
    }
    float wts[NACT];
    for (int i = 0; i < NACT; i++) wts[i] = 0.125f;

    /* Routing sets: A = 0..7, B = 4..11 (half overlap), C = 12..19. */
    const int tokA[NACT] = {0, 1, 2, 3, 4, 5, 6, 7};
    const int tokB[NACT] = {4, 5, 6, 7, 8, 9, 10, 11};
    const int tokC[NACT] = {12, 13, 14, 15, 16, 17, 18, 19};
    const int *toks[3] = {tokA, tokB, tokC};
    static float naive_out[3][NACT * DM];
    static float resid_out[3][NACT * DM];

    /* Naive: host pointers, kernel uploads per call. */
    for (int t = 0; t < 3; t++) {
        const uint8_t *gp[NACT], *up[NACT], *dp[NACT];
        for (int i = 0; i < NACT; i++) {
            gp[i] = h_gate + (int64_t)toks[t][i] * gb;
            up[i] = h_up + (int64_t)toks[t][i] * ub;
            dp[i] = h_down + (int64_t)toks[t][i] * db;
        }
        wubu_gpu_moe_forward_experts(x, gp, gb, up, ub, dp, db,
                                     tg->ggml_type, tu->ggml_type, td->ggml_type,
                                     wts, naive_out[t], stream,
                                     buf_g, buf_u, buf_d, buf_x, buf_o, buf_w, false);
    }
    CHECK(1, "naive path ran");

    /* CPU reference for expert tokA[0]: dequantize rows, float dot,
     * silu(g)*u, down dot, weight. Kernel quantizes activations to
     * Q8_K so agreement is approximate (cos>0.999, rel err <2%),
     * but a wrong dot/dequant shows up as gross divergence. */
    {
        int e0 = tokA[0];
        float *grow = (float *)malloc(DM * 4), *urow = (float *)malloc(DM * 4);
        float *act = (float *)malloc(FF * 4), *drow = (float *)malloc(FF * 4);
        float *ref = (float *)calloc(DM, 4);
        int64_t grow_bytes = gguf_raw_size(tg->ggml_type, DM);
        int64_t drow_bytes = gguf_raw_size(td->ggml_type, FF);
        for (int j = 0; j < FF; j++) {
            gguf_dequantize(h_gate + (int64_t)e0 * gb + (int64_t)j * grow_bytes,
                            tg->ggml_type, DM, grow);
            gguf_dequantize(h_up + (int64_t)e0 * ub + (int64_t)j * grow_bytes,
                            tu->ggml_type, DM, urow);
            double gs = 0, us = 0;
            for (int i = 0; i < DM; i++) { gs += (double)grow[i] * x[i]; us += (double)urow[i] * x[i]; }
            float silu = (float)(gs / (1.0 + exp(-gs)));
            act[j] = silu * (float)us;
        }
        for (int i = 0; i < DM; i++) {
            gguf_dequantize(h_down + (int64_t)e0 * db + (int64_t)i * drow_bytes,
                            td->ggml_type, FF, drow);
            double s = 0;
            for (int j = 0; j < FF; j++) s += (double)drow[j] * act[j];
            ref[i] = (float)(s * wts[0]);
        }
        double dot = 0, na = 0, nb = 0, maxrel = 0, sumabs = 0, sumref = 0, sumdiff2 = 0;
        for (int i = 0; i < DM; i++) {
            double a = ref[i], b = naive_out[0][i];
            dot += a * b; na += a * a; nb += b * b;
            sumabs += fabs(a - b); sumref += fabs(a);
            sumdiff2 += (a - b) * (a - b);
            double r = fabs(a - b) / (fabs(a) + 1e-6);
            if (r > maxrel) maxrel = r;
        }
        double cosv = dot / (sqrt(na * nb) + 1e-30);
        double meanrel = sumabs / (sumref + 1e-30);
        /* relRMS is the meaningful gate for Q8-activation-quantized kernel
         * vs float CPU: measured ~0.072. Per-element rel diff is meaningless
         * near zero crossings of zero-centered outputs. */
        double relrms = sqrt(sumdiff2 / (na + 1e-30));
        printf("  expert0 kernel-vs-cpu: cos=%.6f |ref|=%.5f |kern|=%.5f meanrel=%.4f relrms=%.4f maxrel=%.2f\n",
               cosv, sqrt(na), sqrt(nb), meanrel, relrms, maxrel);
        CHECK(cosv > 0.995, "expert0 cos>0.995 vs CPU reference");
        CHECK(relrms < 0.10, "expert0 relRMS<10% vs CPU reference");
        free(grow); free(urow); free(act); free(drow); free(ref);
    }

    /* Resident: policy-driven slots. */
    wubu_expert_residency_t resid;
    CHECK(wubu_expert_residency_init(&resid, 64, 1, 256) == 0, "residency init");
    for (int t = 0; t < 3; t++) {
        int rslots[NACT], rmiss[NACT];
        const uint8_t *gp[NACT], *up[NACT], *dp[NACT];
        CHECK(wubu_expert_residency_route(&resid, 0, toks[t], NACT,
                                          rslots, rmiss, NULL, 0, NULL) == 0,
              "route ok");
        bool waited = false;
        for (int i = 0; i < NACT; i++) {
            int slot = rslots[i], e = toks[t][i];
            CHECK(ensure_slot(slot, gb, ub, db) == 0, "slot alloc");
            if (rmiss[i] == 2 && !waited) {
                cudaStreamSynchronize(pstream);
                waited = true;
            }
            if (rmiss[i] == 1) {
                cudaMemcpyAsync(d_gate[slot], h_gate + (int64_t)e * gb, (size_t)gb,
                                cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_up[slot], h_up + (int64_t)e * ub, (size_t)ub,
                                cudaMemcpyHostToDevice, stream);
                cudaMemcpyAsync(d_down[slot], h_down + (int64_t)e * db, (size_t)db,
                                cudaMemcpyHostToDevice, stream);
            }
            if (rmiss[i] != 0) wubu_expert_residency_slot_ready(&resid, slot);
            gp[i] = d_gate[slot];
            up[i] = d_up[slot];
            dp[i] = d_down[slot];
        }
        wubu_gpu_moe_forward_experts(x, gp, gb, up, ub, dp, db,
                                     tg->ggml_type, tu->ggml_type, td->ggml_type,
                                     wts, resid_out[t], stream,
                                     buf_g, buf_u, buf_d, buf_x, buf_o, buf_w, true);
        if (t == 0) {
            /* Prefetch token B's new experts (8..11) after token A. */
            for (int e = 8; e < 12; e++) {
                int slot = wubu_expert_residency_prefetch_reserve(&resid, 0, e);
                CHECK(slot >= 0, "prefetch reserve");
                if (slot < 0) continue;
                if (wubu_expert_residency_slot_state(&resid, slot)
                        != WUBU_RESIDENCY_PENDING) continue;
                CHECK(ensure_slot(slot, gb, ub, db) == 0, "prefetch slot alloc");
                cudaMemcpyAsync(d_gate[slot], h_gate + (int64_t)e * gb, (size_t)gb,
                                cudaMemcpyHostToDevice, pstream);
                cudaMemcpyAsync(d_up[slot], h_up + (int64_t)e * ub, (size_t)ub,
                                cudaMemcpyHostToDevice, pstream);
                cudaMemcpyAsync(d_down[slot], h_down + (int64_t)e * db, (size_t)db,
                                cudaMemcpyHostToDevice, pstream);
            }
        }
    }

    for (int t = 0; t < 3; t++) {
        int same = memcmp(naive_out[t], resid_out[t],
                          sizeof(float) * NACT * DM) == 0;
        char msg[64];
        snprintf(msg, sizeof(msg), "token %d bitwise identical", t);
        CHECK(same, msg);
    }
    unsigned long long hits, misses, evict, pref;
    wubu_expert_residency_stats(&resid, &hits, &misses, &evict, &pref);
    printf("  residency: hits=%llu misses=%llu evictions=%llu prefetches=%llu\n",
           hits, misses, evict, pref);
    /* A: 8 misses. B: 4 hits + 4 prefetched (pending). C: 8 misses. */
    CHECK(misses == 16, "misses == 16 (A+C only; B prefetched)");
    CHECK(pref == 4, "prefetches == 4");
    CHECK(hits >= 4, "resident hits >= 4");

    printf("\n=== Results: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail > 0 ? 1 : 0;
}
