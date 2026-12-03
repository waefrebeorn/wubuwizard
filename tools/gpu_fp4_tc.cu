/* NVFP4 tensor cores on Blackwell, fed with this model's own ty40 weights.
 *
 * The scalar kernel does 55 G weights/s. Blackwell FP4 tensor cores are specified at 3-5x FP16, and ty40 is ALREADY NVFP4
 * with per-16 UE4M3 block scales -- so the file's own bytes are the operand, and the only work is repacking them into the
 * layout cuBLASLt requires plus swizzling the scales.
 *
 * The contract, from cfregly/ai-performance-engineering code/ch09/optimized_cublaslt_gemm_fp4.cu (validated cuBLASLt 13.4 on
 * sm_103) and NVIDIA's cuBLAS 13.1 docs:
 *   - TN only: TRANSB=N, TRANSA=T, K-major operands, FP16 out. N/N returns CUBLAS_STATUS_NOT_SUPPORTED.
 *   - scales in the VEC16_UE4M3 SF swizzle (512-byte tiles of 128 rows x 4 SF-K).
 *   - both operands are E2M1, so the ACTIVATIONS are 4-bit quantised too. That is the accuracy question, and it is why this
 *     probe reports parity against a reference that applies the same quantisation.
 *
 * Build: /usr/local/cuda-13.5/bin/nvcc -arch=sm_120 -O3 tools/gpu_fp4_tc.cu -o tools/gpu_fp4_tc \\
 *            -L/usr/local/cuda-13.5/lib64 -lcublasLt -lcudart -Xlinker -rpath -Xlinker /usr/local/cuda-13.5/lib64
 * Run:   ./tools/gpu_fp4_tc <gguf> <abs_offset> <rows> <K>
 */
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cuda_fp4.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define BLK 36      /* NVFP4 block in this file: 4 UE4M3 scales + 32 nibble bytes = 64 values */
#define NE  64
#ifndef FP4_SF
#define FP4_SF 1.0f   /* scale factor applied to both operands; 1.0 is exact against the tree decoder */
#endif
#define SFB 16      /* elements per scale */

static const float KV[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

static float ue4m3(unsigned x)
{
    if (x == 0 || x == 0x7F) return 0.0f;
    const int ex = (x >> 3) & 0xF, man = x & 7;
    if (ex == 0) return (float) man / 512.0f * 0.5f;
    const float base = 1.0f + (float) man / 8.0f;
    const int e = ex - 7;
    return (e >= 0 ? base * (float) (1u << e) : base / (float) (1u << -e)) * 0.5f;
}

/* UE4M3 encode, nearest: exponent then mantissa. Only used for the activation operand, where the scale is chosen as
 * max|x|/6 so the largest value lands on the top rung of the E2M1 ladder. */
static unsigned ue4m3_enc(float v)
{
    if (v <= 0.0f) return 0;
    int e = 0;
    float base = v;
    while (base >= 2.0f) { base /= 2.0f; ++e; }
    while (base < 1.0f) { base *= 2.0f; --e; }
    const int ex = e + 8;   /* decode is (1+man/8)*2^(ex-7)*0.5, so a mantissa in [1,2) needs ex = e+8 */
    if (ex <= 0) return (unsigned) lrintf(v / (0.5f / 512.0f));   /* subnormal: step is 0.5/512 */
    if (ex >= 15) return 0x7E;
    const int man = (int) lrintf((base - 1.0f) * 8.0f);
    return (unsigned) ((ex << 3) | (man > 7 ? 7 : man));
}

/* VEC16_UE4M3 swizzle: 512-byte tile of 128 rows x 4 SF-K. Requires rows%128==0 and (K/16)%4==0. */
static size_t sfoff(int r, int sk, int K)
{
    const int RK = (K / SFB) / 4;
    return (size_t) (r / 128) * 512 * RK + (size_t) (sk / 4) * 512 + (size_t) (r % 32) * 16 +
           (size_t) ((r % 128) / 32) * 4 + (size_t) (sk % 4);
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(4);} } while (0)
#define LT(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLASLt %s:%d status=%d\n", __FILE__, __LINE__, (int) s_); exit(5);} } while (0)

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: %s <gguf> <offset> <rows> <K>\n", argv[0]); return 2; }
    const long long off = atoll(argv[2]);
    const int M = atoi(argv[3]), K = atoi(argv[4]);
    const int N = 128;                      /* cuBLASLt NVFP4 wants N%128==0; 128 activations = one batched forward */
    if (M % 128 || K % 64 || (K / SFB) % 4) { fprintf(stderr, "shape must be M%%128, K%%64, (K/16)%%4\n"); return 2; }

    const int nb = K / NE, SFK = K / SFB;
    const size_t row_bytes = (size_t) nb * BLK;

    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    fseek(f, (long) off, SEEK_SET);
    unsigned char *W = (unsigned char *) malloc(row_bytes * (size_t) M);
    if (fread(W, 1, row_bytes * (size_t) M, f) != row_bytes * (size_t) M) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);

    /* ---- repack A: this file's NVFP4 -> K-major E2M1 pairs, scales into the SF swizzle ---- */
    unsigned char *Aq = (unsigned char *) calloc((size_t) M * (size_t) (K / 2), 1);
    unsigned char *As = (unsigned char *) calloc((size_t) M * (size_t) SFK, 1);
    for (int m = 0; m < M; ++m) {
        const unsigned char *row = W + (size_t) m * row_bytes;
        for (int b = 0; b < nb; ++b) {
            const unsigned char *blk = row + (size_t) b * BLK;
            for (int s = 0; s < 4; ++s) {
                const unsigned char *sub = blk + 4 + s * 8;
                unsigned char codes[16];
                for (int j = 0; j < 8; ++j) { codes[j] = sub[j] & 0x0F; codes[j + 8] = (sub[j] >> 4) & 0x0F; }
                /* The scale byte's top bit is a SIGN, not part of an unsigned exponent: 87 of 288 bytes sampled from this
                 * tensor exceed 0x7F, and a negative scale is the same numbers as a positive scale on flipped codes
                 * (value = -d*KV[c] = d*KV[c^8]). Applied here so the codes carry the sign and the scale stays positive. */
                const int sneg = 0;   /* the TREE decoder (dot_row_nvfp4_fast) reads scales unsigned; measured against it directly, so no sign */
                if (sneg) for (int j = 0; j < 16; ++j) codes[j] ^= 8;
                const int base = (b * NE) + s * SFB;          /* element index within the row */
                for (int i = 0; i < 16; i += 2) {
                    unsigned char *p = &Aq[(size_t) m * (size_t) (K / 2) + (size_t) (base + i) / 2];
                    *p = (unsigned char) ((codes[i] & 0x0F) | ((codes[i + 1] & 0x0F) << 4));
                }
                /* The hardware decodes a code as the E2M1 ladder {0,.5,1,1.5,2,3,4,6}, which is exactly HALF this file's
                 * ladder {0,1,2,3,4,6,8,12}. Doubling the block scale restores the file's value exactly (an exponent +1 in a
                 * UE4M3 byte is lossless), so the operands cuBLASLt sees are the numbers the checkpoint means. */
                /* MEASURED: Blackwell's E2M1 table is this file's ladder {0,1,2,3,4,6,8,12} exactly -- not the {0,.5,1,1.5,2,3,4,6} given
                 * in the published E2M1 description. With a correct encoder the no-doubling result is exact, and an earlier x2
                 * here was compensating an encoder that stored every scale at half its value. */
                As[(size_t) m * SFK + b * 4 + s] = (unsigned char) ue4m3_enc((float) FP4_SF * ue4m3(blk[s]));
            }
        }
    }
    unsigned char *Asw = (unsigned char *) calloc((size_t) M * SFK, 1);
    for (int m = 0; m < M; ++m)
        for (int sk = 0; sk < SFK; ++sk) Asw[sfoff(m, sk, K)] = As[(size_t) m * SFK + sk];

    /* ---- activations: 128 columns, all the same x, quantised to E2M1 with a per-16 UE4M3 scale ---- */
    float *x = (float *) malloc((size_t) K * sizeof(float));
    for (int i = 0; i < K; ++i) x[i] = sinf(0.013f * (float) i) * 0.35f;
    unsigned char *Bq = (unsigned char *) calloc((size_t) N * (size_t) (K / 2), 1);
    unsigned char *Bs = (unsigned char *) calloc((size_t) N * (size_t) SFK, 1);
    float *xq = (float *) calloc((size_t) K, sizeof(float));         /* the dequantised activations, for the reference */
    for (int n = 0; n < N; ++n) {
        for (int sk = 0; sk < SFK; ++sk) {
            float mx = 1e-9f;
            for (int j = 0; j < SFB; ++j) { const float a = fabsf(x[sk * SFB + j]); if (a > mx) mx = a; }
            const float d = mx / 6.0f;                     /* top rung of the E2M1 ladder */
            const unsigned se = ue4m3_enc(d);
            const float sd = ue4m3(se);
            unsigned char codes[16];
            for (int j = 0; j < SFB; ++j) {
                const float v = x[sk * SFB + j] / (sd > 0 ? sd : 1.0f);
                int best = 0; float bd = 1e30f;
                for (int c = 0; c < 16; ++c) { const float dd = fabsf(KV[c] - v); if (dd < bd) { bd = dd; best = c; } }
                codes[j] = (unsigned char) best;
                if (n == 0) xq[sk * SFB + j] = KV[best] * sd;
            }
            for (int i = 0; i < 16; i += 2)
                Bq[(size_t) n * (size_t) (K / 2) + (size_t) (sk * SFB + i) / 2] =
                    (unsigned char) ((codes[i] & 0x0F) | ((codes[i + 1] & 0x0F) << 4));
            Bs[(size_t) n * SFK + sk] = (unsigned char) ue4m3_enc((float) FP4_SF * sd);
        }
    }
    unsigned char *Bsw = (unsigned char *) calloc((size_t) N * SFK, 1);
    for (int n = 0; n < N; ++n)
        for (int sk = 0; sk < SFK; ++sk) Bsw[sfoff(n, sk, K)] = Bs[(size_t) n * SFK + sk];

    /* ---- synthetic mode: every scale distinct per row group, every code a known value ----
     * With the file parse removed, an SF row mix-up cannot hide: the result for row m is d(m) * KV[code] * sum(x), so a wrong
     * assignment shows up as an exact ratio between two scale values rather than as noise. */
    /* Encoder round-trip gate. ue4m3 decodes (1+man/8)*2^(ex-7)*0.5, so ex = e+8 for a mantissa in [1,2) -- an encoder that
     * uses e+7 silently stores every scale at HALF its value, which shows up as a constant ratio error in every comparison
     * and is easy to misread as a layout bug. Fail loudly instead. */
    {
        int rt_bad = 0;
        for (int b2 = 0; b2 < 0x7F; ++b2) {
            const float v = ue4m3(b2);
            const float back = ue4m3(ue4m3_enc(v));
            if (v > 0 && fabsf(back - v) > 1e-6f * fabsf(v) && ++rt_bad <= 3)
                printf("  ENC ROUNDTRIP 0x%02x: %.6f -> %.6f\n", b2, v, back);
        }
        printf("ue4m3 encoder round-trip: %d failures over 0x00..0x7e\n", rt_bad);
    }
    const int synth = (argc > 5 && strcmp(argv[5], "synth") == 0);
    if (synth) {
        for (int m = 0; m < M; ++m) {
            const unsigned char sc = (unsigned char) (0x30 | (m % 8));    /* 8 distinct UE4M3 bytes, cycling per row */
            /* DISTINCT code per element (e % 16). A uniform 0x66 byte cannot catch a low/high pairing error, because both
             * nibbles are the same code -- that is exactly the blind spot that let real rows 2+ disagree while synth rows 0-7
             * matched. Packed as element 2i low, element 2i+1 high. */
            /* Element order within a 16-value sub-block: the file means element j in the LOW nibble and element j+8 in the
             * HIGH nibble of byte j. Pack code 6 for j<8 and code 1 for j>=8 so the two candidate orders (split vs interleaved)
             * give different answers and the comparison can tell them apart. */
            for (int b2 = 0; b2 < nb; ++b2)
                for (int sb = 0; sb < 4; ++sb) {
                    const int base = b2 * NE + sb * SFB;
                    for (int j = 0; j < 8; ++j) {
                        const unsigned char lo = 6, hi = 1;
                        Aq[(size_t) m * (size_t) (K / 2) + (size_t) (base + 2 * j) / 2] =
                            (unsigned char) (lo | (hi << 4));   /* byte j of the sub-block: low = elem j, high = elem j+8 */
                    }
                }
            for (int sk = 0; sk < SFK; ++sk) As[(size_t) m * SFK + sk] = sc;
        }
        for (int m = 0; m < M; ++m)
            for (int sk = 0; sk < SFK; ++sk) Asw[sfoff(m, sk, K)] = As[(size_t) m * SFK + sk];
        printf("synth: A codes=6 (KV=8), scales=0x30|(m%%8)\n");
    }

    { FILE *fx = fopen("/tmp/xq.bin", "wb"); if (fx) { fwrite(xq, sizeof(float), (size_t) K, fx); fclose(fx); } }

    /* ---- "tables" mode: MEASURE the hardware's own decoders instead of deriving them ----
     * Row r carries exactly one non-zero element (element 0, code 7) and a scale byte of r for sub-block 0, everything else
     * zero. With x = [1, 0, 0, ...] the GEMM output for row r is exactly hw_e2m1(7) * hw_ue4m3(r), which reads the card's
     * tables straight out. A second sweep fixes the scale at 0x38 and varies the code, giving hw_e2m1(c) the same way. */
    const int tables = (argc > 5 && strcmp(argv[5], "tables") == 0);
    if (tables) {
        if (M < 256) { fprintf(stderr, "tables mode needs M >= 256 (128 scale bytes + 16 codes)\n"); return 2; }
        memset(Aq, 0, (size_t) M * (size_t) (K / 2));
        memset(As, 0, (size_t) M * SFK);
        for (int m = 0; m < 128; ++m) {                      /* rows 0..127: scale byte = m, code 7 at element 0 */
            Aq[(size_t) m * (size_t) (K / 2)] = 0x07;        /* byte 0: low nibble = element 0 */
            As[(size_t) m * SFK] = (unsigned char) m;
        }
        for (int m = 128; m < 144; ++m) {                    /* rows 128..143: scale 0x38, code = m-128 */
            Aq[(size_t) m * (size_t) (K / 2)] = (unsigned char) ((m - 128) & 0x0F);
            As[(size_t) m * SFK] = 0x38;
        }
        memset(Asw, 0, (size_t) M * SFK);
        for (int m = 0; m < 144; ++m)
            for (int sk = 0; sk < SFK; ++sk) Asw[sfoff(m, sk, K)] = As[(size_t) m * SFK + sk];
        /* x: element 0 = 1.0 (code 1), everything else 0, scale 0x38 so hw factor is 1 */
        memset(Bq, 0, (size_t) N * (size_t) (K / 2));
        memset(Bs, 0, (size_t) N * SFK);
        for (int n = 0; n < N; ++n) {
            Bq[(size_t) n * (size_t) (K / 2)] = 0x01;
            for (int sk = 0; sk < SFK; ++sk) Bs[(size_t) n * SFK + sk] = 0x38;
        }
        memset(Bsw, 0, (size_t) N * SFK);
        for (int n = 0; n < N; ++n)
            for (int sk = 0; sk < SFK; ++sk) Bsw[sfoff(n, sk, K)] = Bs[(size_t) n * SFK + sk];
    }

    /* ---- "skmap" mode: one non-zero element per row, placed at a different 16-value sub-block for each row, x all ones.
     * Every row must then produce the SAME value. Any row that does not is a sub-block (sfk) mapping error -- the dimension
     * the earlier tests never exercised, because they all put their data in sub-block 0. */
    /* "uniformB": keep the real weights but give the activation operand ONE scale for the whole row, so a wrong B-side scale
     * swizzle cannot show up (all sub-blocks carry the same value either way). If parity improves here, the defect is in the
     * B swizzle, not in A. */
    const int uniformB = (argc > 5 && strcmp(argv[5], "uniformB") == 0);
    const int skmap = (argc > 5 && strcmp(argv[5], "skmap") == 0);
    if (skmap) {
        memset(Aq, 0, (size_t) M * (size_t) (K / 2));
        memset(As, 0, (size_t) M * SFK);
        for (int m = 0; m < SFK && m < M; ++m) {
            const int e = m * SFB;                        /* element 16*m */
            Aq[(size_t) m * (size_t) (K / 2) + (size_t) e / 2] = 0x07;
            As[(size_t) m * SFK + m] = 0x38;
        }
        memset(Asw, 0, (size_t) M * SFK);
        for (int m = 0; m < M; ++m)
            for (int sk = 0; sk < SFK; ++sk) Asw[sfoff(m, sk, K)] = As[(size_t) m * SFK + sk];
        memset(Bq, 0, (size_t) N * (size_t) (K / 2));
        memset(Bs, 0, (size_t) N * SFK);
        for (int n = 0; n < N; ++n) {
            for (int e = 0; e < K; e += 2) Bq[(size_t) n * (size_t) (K / 2) + (size_t) e / 2] = 0x11;  /* code 1 both */
            for (int sk = 0; sk < SFK; ++sk) Bs[(size_t) n * SFK + sk] = 0x38;
        }
        memset(Bsw, 0, (size_t) N * SFK);
        for (int n = 0; n < N; ++n)
            for (int sk = 0; sk < SFK; ++sk) Bsw[sfoff(n, sk, K)] = Bs[(size_t) n * SFK + sk];
    }

    /* ---- device ---- */
    unsigned char *dA, *dB, *dAs, *dBs;
    __half *dC;
    CK(cudaMalloc(&dA, (size_t) M * (size_t) (K / 2)));
    CK(cudaMalloc(&dB, (size_t) N * (size_t) (K / 2)));
    CK(cudaMalloc(&dAs, (size_t) M * SFK));
    CK(cudaMalloc(&dBs, (size_t) N * SFK));
    CK(cudaMalloc(&dC, (size_t) M * N * sizeof(__half)));
    CK(cudaMemcpy(dA, Aq, (size_t) M * (size_t) (K / 2), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dB, Bq, (size_t) N * (size_t) (K / 2), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dAs, Asw, (size_t) M * SFK, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dBs, Bsw, (size_t) N * SFK, cudaMemcpyHostToDevice));
    CK(cudaMemset(dC, 0, (size_t) M * N * sizeof(__half)));

    cublasLtHandle_t lt;
    LT(cublasLtCreate(&lt));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    cublasLtMatmulDesc_t desc;
    LT(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof sm));
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof sm));
    void *pas = dAs, *pbs = dBs;
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pas, sizeof pas));
    LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pbs, sizeof pbs));

    cublasLtMatrixLayout_t la, lb, lc;
    LT(cublasLtMatrixLayoutCreate(&la, CUDA_R_4F_E2M1, K, M, K));
    LT(cublasLtMatrixLayoutCreate(&lb, CUDA_R_4F_E2M1, K, N, K));
    LT(cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, M, N, M));

    float alpha = 1.0f, beta = 0.0f;
    size_t ws = 32ull << 20;
    void *dws = NULL;
    CK(cudaMalloc(&dws, ws));
    cublasLtMatmulPreference_t pref;
    LT(cublasLtMatmulPreferenceCreate(&pref));
    LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws));

    cublasLtMatmulHeuristicResult_t hr[8] = {};
    int got = 0;
    cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, lc, lc, pref, 8, hr, &got);
    printf("heuristic status=%d algorithms=%d\n", (int) hs, got);
    if (hs != CUBLAS_STATUS_SUCCESS || got == 0) {
        printf("RESULT: cuBLASLt offered no NVFP4 algorithm for this shape on this driver\n");
        return 3;
    }

    CK(cudaDeviceSynchronize());
    const int reps = 50;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    LT(cublasLtMatmul(lt, desc, &alpha, dA, la, dB, lb, &beta, dC, lc, dC, lc, &hr[0].algo, dws, ws, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaEventRecord(e0, st));
    for (int i = 0; i < reps; ++i)
        LT(cublasLtMatmul(lt, desc, &alpha, dA, la, dB, lb, &beta, dC, lc, dC, lc, &hr[0].algo, dws, ws, st));
    CK(cudaEventRecord(e1, st));
    CK(cudaStreamSynchronize(st));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    ms /= reps;

    const double weights = (double) M * K;
    printf("tensor-core GEMM  M=%d N=%d K=%d  %.3f ms/call\n", M, N, K, ms);
    printf("  %.1f G weights/s at N=128 (batch of 128 activations)\n", weights * N / (ms / 1e3) / 1e9);
    printf("  %.1f G weights/s per activation column\n", weights * N / (ms / 1e3) / 1e9 / N);
    printf("  comparisons: scalar kernel 55 G w/s | IQ1_S 122 | queued layer 123\n");

    if (skmap) {
        __half *Cm = (__half *) malloc((size_t) M * N * sizeof(__half));
        CK(cudaMemcpy(Cm, dC, (size_t) M * N * sizeof(__half), cudaMemcpyDeviceToHost));
        int bad = 0; double ref = __half2float(Cm[0]);
        for (int m = 0; m < SFK; ++m) {
            const double v = __half2float(Cm[(size_t) m]);
            if (fabs(v - ref) > 1e-3 * (fabs(ref) + 1e-6)) { if (++bad <= 12) printf("  sk=%d -> %.6f (want %.6f)\n", m, v, ref); }
        }
        printf("skmap: %d/%d sub-blocks produce the expected value (ref %.6f)\n", SFK - bad, SFK, ref);
        return 0;
    }

    if (tables) {
        __half *Ct = (__half *) malloc((size_t) M * N * sizeof(__half));
        CK(cudaMemcpy(Ct, dC, (size_t) M * N * sizeof(__half), cudaMemcpyDeviceToHost));
        printf("TABLE\n");
        for (int m = 0; m < 144; ++m) printf("T %d %.9g\n", m, __half2float(Ct[(size_t) m]));
        printf("ENDTABLE\n");
        return 0;
    }

    if (synth) {
        __half *Cs = (__half *) malloc((size_t) M * N * sizeof(__half));
        CK(cudaMemcpy(Cs, dC, (size_t) M * N * sizeof(__half), cudaMemcpyDeviceToHost));
        double xsum = 0; for (int i2 = 0; i2 < K; ++i2) xsum += xq[i2];
        printf("sum(xq)=%.4f\n", xsum);
        for (int m = 0; m < 8; ++m) {
            const unsigned char sc = (unsigned char) (0x30 | (m % 8));
            const double want = (double) ue4m3(sc) * 8.0 * xsum;
            printf("  row %d scale=0x%02x got=%.3f want=%.3f ratio=%.4f\n", m, sc, __half2float(Cs[m]), want,
                   want != 0 ? __half2float(Cs[m]) / want : 0.0);
        }
        return 0;
    }

    /* ---- parity on column 0: reference decodes OUR file bytes and OUR quantised activations ---- */
    __half *C = (__half *) malloc((size_t) M * N * sizeof(__half));
    CK(cudaMemcpy(C, dC, (size_t) M * N * sizeof(__half), cudaMemcpyDeviceToHost));
    { FILE *fy = fopen("/tmp/gpu_y.bin", "wb");   /* column-major C: element (m,0) is at index m */
      if (fy) { for (int m0 = 0; m0 < M; ++m0) { float v = __half2float(C[(size_t) m0]); fwrite(&v, sizeof v, 1, fy); } fclose(fy); } }
    double mx_rel = 0, mx_abs = 0;
    int bad = 0;
    for (int m = 0; m < M; ++m) {
        const unsigned char *row = W + (size_t) m * row_bytes;
        double acc = 0;
        for (int b = 0; b < nb; ++b) {
            const unsigned char *blk = row + (size_t) b * BLK;
            for (int s = 0; s < 4; ++s) {
                const double d = ue4m3(blk[s] & 0x7F);
                const int sg = (blk[s] & 0x80) ? -1 : 1;
                const unsigned char *sub = blk + 4 + s * 8;
                double part = 0;
                for (int j = 0; j < 8; ++j) {
                    part += sg * KV[sub[j] & 0x0F] * (double) xq[b * NE + s * SFB + j];
                    part += sg * KV[(sub[j] >> 4) & 0x0F] * (double) xq[b * NE + s * SFB + 8 + j];
                }
                acc += d * part;
            }
        }
        /* C is COLUMN-major with ldc=M, so element (m,0) is at index 0*M + m = m. Reading m*N (row-major) is what made row 0
         * match and every other row look like garbage: only m=0 is the same address in both layouts. */
        const double got_v = __half2float(C[(size_t) m]);
        const double absd = fabs(got_v - acc);
        const double reld = fabs(acc) > 1e-9 ? absd / fabs(acc) : absd;
        if (absd > mx_abs) mx_abs = absd;
        if (reld > mx_rel) mx_rel = reld;
        if (!isfinite(got_v)) ++bad;
    }
    printf("parity col0 vs reference: rel=%.3e max|d|=%.6f non-finite=%d -> %s\n", mx_rel, mx_abs, bad,
           (mx_rel < 5e-3 && bad == 0) ? "PARITY OK" : "PARITY FAIL");
    /* Which rows are exact, and do the failures have structure? A pass/fail map over the first 128 rows tells more than a
     * single aggregate: the SF swizzle groups rows as r, r+32, r+64, r+96 inside each 512-byte tile, so a wrong group
     * offset paints a recognisable pattern. */
    {
        int npass = 0;
        char map[129]; map[128] = 0;
        for (int m2 = 0; m2 < 128; ++m2) {
            const unsigned char *row = W + (size_t) m2 * row_bytes;
            double acc = 0;
            for (int b2 = 0; b2 < nb; ++b2) {
                const unsigned char *blk = row + (size_t) b2 * BLK;
                for (int s2 = 0; s2 < 4; ++s2) {
                    const double d = ue4m3(blk[s2] & 0x7F);
                    const int sg = (blk[s2] & 0x80) ? -1 : 1;
                    const unsigned char *sub = blk + 4 + s2 * 8;
                    double part = 0;
                    for (int j = 0; j < 8; ++j) {
                        part += sg * KV[sub[j] & 0x0F] * (double) xq[b2 * NE + s2 * SFB + j];
                        part += sg * KV[(sub[j] >> 4) & 0x0F] * (double) xq[b2 * NE + s2 * SFB + 8 + j];
                    }
                    acc += d * part;
                }
            }
            const double g = __half2float(C[(size_t) m2]);
            const int ok = fabs(acc) > 1e-9 ? (fabs(g - acc) / fabs(acc) < 5e-3) : (fabs(g - acc) < 5e-3);
            map[m2] = ok ? '.' : '#';
            npass += ok;
        }
        printf("rows 0..127 exact: %d/128   (. = match, # = off)\n%s\n", npass, map);
        /* Error distribution over ALL rows. A single max|d| is dominated by the largest output in the tensor and says nothing
         * about whether the kernel is right; buckets against each row's own magnitude do. */
        int b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0;
        double sum_abs = 0, sum_ref = 0;
        for (int m3 = 0; m3 < M; ++m3) {
            const unsigned char *row = W + (size_t) m3 * row_bytes;
            double acc = 0;
            for (int b2_ = 0; b2_ < nb; ++b2_) {
                const unsigned char *blk = row + (size_t) b2_ * BLK;
                for (int s2 = 0; s2 < 4; ++s2) {
                    const double d = ue4m3(blk[s2] & 0x7F);
                    const int sg = (blk[s2] & 0x80) ? -1 : 1;
                    const unsigned char *sub = blk + 4 + s2 * 8;
                    double part = 0;
                    for (int j = 0; j < 8; ++j) {
                        part += sg * KV[sub[j] & 0x0F] * (double) xq[b2_ * NE + s2 * SFB + j];
                        part += sg * KV[(sub[j] >> 4) & 0x0F] * (double) xq[b2_ * NE + s2 * SFB + 8 + j];
                    }
                    acc += d * part;
                }
            }
            const double g = __half2float(C[(size_t) m3]);
            const double re = fabs(acc) > 1e-9 ? fabs(g - acc) / fabs(acc) : (fabs(g - acc) < 1e-9 ? 0.0 : 1e9);
            sum_abs += fabs(g - acc); sum_ref += fabs(acc);
            if (re < 1e-3) ++b1; else if (re < 1e-2) ++b2; else if (re < 5e-2) ++b3;
            else if (re < 2e-1) ++b4; else ++b5;
        }
        printf("error buckets: <1e-3 %d | <1e-2 %d | <5e-2 %d | <2e-1 %d | worse %d   (of %d)\n",
               b1, b2, b3, b4, b5, M);
        printf("sum|got-ref|/sum|ref| = %.3e\n", sum_ref > 0 ? sum_abs / sum_ref : 0.0);
    }
    /* Ratio probe: the model's ladder is {0,1,2,3,4,6,8,12} = 2 x the E2M1 ladder {0,.5,1,1.5,2,3,4,6}, so if the packing
     * is right the ratio should be a CONSTANT (2, or 4 if both operands carry it) rather than noise. */
    for (int m = 0; m < 4; ++m) {
        const unsigned char *row = W + (size_t) m * row_bytes;
        double acc = 0;
        for (int b = 0; b < nb; ++b) {
            const unsigned char *blk = row + (size_t) b * BLK;
            for (int s = 0; s < 4; ++s) {
                const double d = ue4m3(blk[s] & 0x7F); const int sg = (blk[s] & 0x80) ? -1 : 1;
                const unsigned char *sub = blk + 4 + s * 8;
                double part = 0;
                for (int j = 0; j < 8; ++j) {
                    part += sg * KV[sub[j] & 0x0F] * (double) xq[b * NE + s * SFB + j];
                    part += sg * KV[(sub[j] >> 4) & 0x0F] * (double) xq[b * NE + s * SFB + 8 + j];
                }
                acc += d * part;
            }
        }
        const double g = __half2float(C[(size_t) m]);
        printf("  row %d: got=%.4f ref=%.4f ratio=%.4f\n", m, g, acc, (fabs(acc) > 1e-9 ? g / acc : 0.0));
    }
    return 0;
}
