// Quick test: verify Q4_K and Q6_K vec_dot against F32 SGEMM
#include "gguf_reader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void test_one(gguf_ctx *ctx, const char *tensor_name) {
    gguf_tensor_info *t = gguf_find_tensor(ctx, tensor_name);
    if (!t) { printf("  %s: NOT FOUND\n", tensor_name); return; }
    
    int64_t n_rows = t->dims[0];
    int64_t n_cols = t->dims[1];
    int64_t n_elems = n_rows * n_cols;
    const uint8_t *qdata = (const uint8_t *)ctx->data_blob + t->data_offset;
    
    float *W = (float *)malloc(n_elems * sizeof(float));
    gguf_read_tensor_f32(ctx, t, W, n_elems);
    
    float *x = (float *)malloc(n_rows * sizeof(float));
    srand(12345);
    for (int i = 0; i < n_rows; i++) x[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    
    float *ref = (float *)calloc(n_cols, sizeof(float));
    #pragma omp parallel for
    for (int j = 0; j < n_cols; j++) {
        double sum = 0.0;
        for (int i = 0; i < n_rows; i++) sum += (double)x[i] * (double)W[j * n_rows + i];
        ref[j] = (float)sum;
    }
    
    float *qy = (float *)calloc(n_cols, sizeof(float));
    quantized_matmul(x, qdata, t->ggml_type, n_rows, n_cols, 0, qy);
    
    double dot = 0, n1 = 0, n2 = 0, max_err = 0;
    for (int j = 0; j < n_cols; j++) {
        dot += (double)ref[j] * (double)qy[j];
        n1  += (double)ref[j] * (double)ref[j];
        n2  += (double)qy[j]  * (double)qy[j];
        double err = fabs((double)ref[j] - (double)qy[j]);
        if (err > max_err) max_err = err;
    }
    double cos_sim = dot / (sqrt(n1) * sqrt(n2));
    
    printf("  %s (type=%d, [%ldx%ld]): cos-sim=%.10f max_err=%.6f\n",
           tensor_name, t->ggml_type, (long)n_rows, (long)n_cols, cos_sim, max_err);
    
    free(W); free(x); free(ref); free(qy);
}

/* ---- self-contained Q8_0 gate: no model file, so this half always runs -------------------------------
 *
 * q8_0_vec_dot() used to walk its blocks with a literal `i * 34` in three separate branches (AVX2, aarch64,
 * scalar); it now asks gguf_block_bytes()/gguf_block_elems() once per call. This checks the arithmetic against a
 * reference computed from the same bytes, so a wrong stride shows up as a wrong number rather than as a segfault
 * somewhere downstream.
 *
 * Block layout: 2-byte fp16 scale then 32 int8 quant values. A scale of 0.5 is exactly representable in fp16
 * (0x3800), which keeps the reference exact integer arithmetic scaled by 0.25.
 */
extern void q8_0_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);

static int test_q8_0_synthetic(void)
{
    enum { NB = 8, NELEM = NB * 32 };
    unsigned char w[NB * 34], x[NB * 34];
    for (int b = 0; b < NB; ++b) {
        w[b * 34 + 0] = 0x00; w[b * 34 + 1] = 0x38;   /* fp16 0.5 */
        x[b * 34 + 0] = 0x00; x[b * 34 + 1] = 0x38;   /* fp16 0.5 */
        for (int j = 0; j < 32; ++j) {
            w[b * 34 + 2 + j] = (unsigned char) (int8_t) (((b * 37 + j * 11) % 255) - 127);
            x[b * 34 + 2 + j] = (unsigned char) (int8_t) (((b * 53 + j * 7) % 255) - 127);
        }
    }
    double expect = 0.0;
    for (int b = 0; b < NB; ++b)
        for (int j = 0; j < 32; ++j)
            expect += 0.25 * ((double) (int8_t) w[b * 34 + 2 + j] * (double) (int8_t) x[b * 34 + 2 + j]);

    float got = 0.0f;
    q8_0_vec_dot(NELEM, &got, 0, w, 0, x, 0, 1);

    const double denom = (expect != 0.0) ? fabs(expect) : 1.0;
    const double rel = fabs((double) got - expect) / denom;
    if (rel > 1e-4) {
        printf("FAIL: q8_0_vec_dot synthetic: got %.6f expect %.6f (rel %.3e)\n", (double) got, expect, rel);
        return 1;
    }
    printf("PASS: q8_0_vec_dot synthetic (%d blocks, got %.6f, rel %.3e)\n", NB, (double) got, rel);
    return 0;
}

int main(int argc, char **argv) {
    int failures = test_q8_0_synthetic();

    /* The model-based half needs a GGUF that this box does not carry; say so and skip instead of returning a silent 1
     * from a program whose output was being discarded anyway (the recipe only compiled it). */
    const char *model = (argc > 1) ? argv[1] : getenv("IN2_MODEL");
    if (!model) model = "/models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf";
    gguf_ctx *ctx = gguf_open(model);
    if (!ctx) {
        printf("PREREQ MISSING: %s (skipping the GGUF tensor comparisons)\n", model);
        if (failures) { printf("FAIL: test_vec_dot_types\n"); return 1; }
        return 77;
    }
    gguf_buffer_data(ctx);
    
    // Test Q5_K, Q6_K, Q4_K
    test_one(ctx, "blk.0.attn_qkv.weight");     // Q5_K [2048,8192]
    test_one(ctx, "blk.0.ssm_out.weight");        // Q6_K [4096,2048]
    test_one(ctx, "blk.0.attn_q.weight");         // Q5_K [2048,8192]
    test_one(ctx, "output.weight");                // Q4_K [50272,2048]
    
    gguf_close(ctx);
    printf("Done.\n");
    return failures ? 1 : 0;
}
