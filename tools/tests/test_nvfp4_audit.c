/* NVFP4 audit gate: brain dequantize_row_nvfp4 + dot_row_nvfp4(_fast)
 * vs an independent reference implementing llama.cpp's
 * dequantize_row_nvfp4 (ggml-quants.c) semantics, on random blocks
 * with edge-case scale bytes. Dequant must be BITWISE identical;
 * dots must agree to float rounding. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

void dequantize_row_nvfp4(const unsigned char *data, float *output, long n_elems);
void dot_row_nvfp4(const unsigned char *data, const float *x, long n_elems, float *out);
void dot_row_nvfp4_fast(const unsigned char *data, const float *x, long n_elems, float *out);

/* --- llama.cpp oracle (ggml-quants.c / ggml-impl.h semantics) --- */
static const int8_t kvalues_mxfp4[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
static inline float ggml_ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int exp = (x >> 3) & 0xF;
    int man = x & 0x7;
    float raw;
    if (exp == 0) raw = ldexpf((float) man, -9);
    else raw = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    return raw * 0.5f;
}
static void llama_dequantize_row_nvfp4(const uint8_t *x, float *y, int64_t k) {
    const int qk = 64, qk_sub = 16, n_sub = 4;
    const int nb = k / qk;
    for (int i = 0; i < nb; i++) {
        const uint8_t *blk = x + i * 36;
        for (int s = 0; s < n_sub; s++) {
            const float d = ggml_ue4m3_to_fp32(blk[s]);
            float *yb = y + i*qk + s*qk_sub;
            const uint8_t *qs = blk + 4 + s*(qk_sub/2);
            for (int j = 0; j < qk_sub/2; ++j) {
                const int8_t v0 = kvalues_mxfp4[qs[j] & 0x0F];
                const int8_t v1 = kvalues_mxfp4[qs[j] >> 4];
                yb[j + 0] = v0*d;
                yb[j + qk_sub/2] = v1*d;
            }
        }
    }
}

static uint64_t rs;
static uint8_t rnd8(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint8_t)(rs >> 33); }

int main(void) {
    enum { NB = 64, N = NB * 64 };
    uint8_t *data = malloc((size_t)NB * 36);
    float *x = malloc(N * sizeof(float));
    rs = 0x243f6a8885a308d3ULL;
    for (size_t i = 0; i < (size_t)NB * 36; i++) data[i] = rnd8();
    for (int i = 0; i < N; i++) {
        rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
        x[i] = ((rs >> 11) / 9007199254740992.0) * 2.0f - 1.0f;
    }
    const uint8_t edges[4] = {0x00, 0x7F, 0xFF, 0x38};
    for (int b = 0; b < 4; b++) data[b * 36 + 0] = edges[b];

    static float a[N], b2[N];
    dequantize_row_nvfp4(data, a, N);
    llama_dequantize_row_nvfp4(data, b2, N);
    int bad = 0;
    for (int i = 0; i < N; i++) if (memcmp(&a[i], &b2[i], 4) != 0) bad++;
    printf("dequant: %d/%d bitwise mismatches vs llama oracle\n", bad, N);

    double ref = 0;
    for (int i = 0; i < N; i++) ref += (double)b2[i] * x[i];
    float o1 = 0, o2 = 0;
    dot_row_nvfp4(data, x, N, &o1);
    dot_row_nvfp4_fast(data, x, N, &o2);
    double r1 = fabs(o1 - ref) / (fabs(ref) + 1e-30);
    double r2 = fabs(o2 - ref) / (fabs(ref) + 1e-30);
    printf("dot scalar rel=%.3e fast rel=%.3e\n", r1, r2);

    int ok = (bad == 0) && r1 < 1e-5 && r2 < 1e-4;
    printf("NVFP4 audit: %s\n", ok ? "PASS" : "FAIL");
    return !ok;
}
