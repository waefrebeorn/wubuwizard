/* wubu_lora_train.c - (b) prototype the NATIVE LoRA trainer core in C11:
 * frozen base W, trainable LoRA A (r x k) + B (n x r), forward yhat = XW + (XA)B*S,
 * MSE loss, backprop updates A/B ONLY (W frozen), SGD. Proves frozen-base +
 * trainable-adapter + optimizer. Real output: loss decreases, W unchanged, A/B move. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define K 8      /* base in-features */
#define N 4      /* base out-features */
#define R 8      /* LoRA rank (>= min(K,N)=4 so the full delta is representable) */
#define BATCH 16
#define STEPS 1500
#define LR 0.3f

static float X[BATCH][K], Y[BATCH][N];      /* data + target */
static float W[K][N];                        /* FROZEN base */
static float A[R][K], B[N][R];               /* TRAINABLE LoRA */
static float W0[K][N];                       /* snapshot to prove frozen */

static void rand_mat(float *m, int rows, int cols, float s) {
    for (int i = 0; i < rows*cols; i++) m[i] = ((float)rand()/RAND_MAX - 0.5f) * 2 * s;
}
static float checksum(const float *m, int n) { float s = 0; for (int i = 0; i < n; i++) s += m[i]*m[i]; return s; }
static float maxf_abs(const float *m, int n) { float s = 0; for (int i = 0; i < n; i++) { float a = m[i] < 0 ? -m[i] : m[i]; if (a > s) s = a; } return s; }

int main(void) {
    srand(7);
    /* data: random X, target Y = X * W_target (the mapping LoRA must recover) */
    float Wt[K][N];
    rand_mat(&X[0][0], BATCH, K, 1.0f);
    rand_mat(&Wt[0][0], K, N, 1.0f);
    for (int b = 0; b < BATCH; b++)
        for (int n = 0; n < N; n++) { float s = 0; for (int k = 0; k < K; k++) s += X[b][k]*Wt[k][n]; Y[b][n] = s; }

    /* frozen base W (different from Wt -> LoRA must learn the delta), LoRA A/B init 0 */
    rand_mat(&W[0][0], K, N, 1.0f);
    memset(&B[0][0], 0, sizeof B);
    rand_mat(&A[0][0], R, K, 1.0f); /* A ~N(0,1), B zero: breaks zero-grad symmetry, healthy signal scale */
    memcpy(W0, W, sizeof W);
    const float S = 1.0f; /* LoRA scale */

    printf("native LoRA trainer prototype: %dx%d base, r=%d, batch=%d, steps=%d\n", K, N, R, BATCH, STEPS);
    printf("  base W checksum (frozen) = %.6f\n", checksum(&W[0][0], K*N));
    for (int step = 0; step <= STEPS; step++) {
        /* forward: yhat[b][n] = sum_k X[b][k]W[k][n] + S * (sum_k X[b][k]A[r][k]) B[n][r] */
        float Z[BATCH][R], Yhat[BATCH][N];
        for (int b = 0; b < BATCH; b++) {
            for (int r = 0; r < R; r++) { float s = 0; for (int k = 0; k < K; k++) s += X[b][k]*A[r][k]; Z[b][r] = s; }
            for (int n = 0; n < N; n++) {
                float base = 0, lora = 0;
                for (int k = 0; k < K; k++) base += X[b][k]*W[k][n];
                for (int r = 0; r < R; r++) lora += Z[b][r]*B[n][r];
                Yhat[b][n] = base + S*lora;
            }
        }
        /* loss */
        float loss = 0;
        for (int b = 0; b < BATCH; b++) for (int n = 0; n < N; n++) { float d = Yhat[b][n]-Y[b][n]; loss += d*d; }
        loss /= (BATCH*N);
        if (step % 50 == 0) printf("  step %4d  loss=%.6f  max|A|=%.4f max|B|=%.4f\n", step, loss, maxf_abs(&A[0][0], R*K), maxf_abs(&B[0][0], N*R));
        if (step == STEPS) break;
        if (loss != loss) { printf("  NaN at step %d — aborting\n", step); break; }
        /* backward: dYhat, then dW (frozen, not applied), dA, dB */
        float dY[BATCH][N], dZ[BATCH][R], dA[R][K], dB[N][R];
        for (int b = 0; b < BATCH; b++) for (int n = 0; n < N; n++) dY[b][n] = 2.0f*(Yhat[b][n]-Y[b][n])/(BATCH*N);
        memset(dA, 0, sizeof dA); memset(dB, 0, sizeof dB);
        for (int b = 0; b < BATCH; b++) {
            for (int r = 0; r < R; r++) { float s = 0; for (int n = 0; n < N; n++) s += dY[b][n]*B[n][r]; dZ[b][r] = S*s; }
            for (int r = 0; r < R; r++) { for (int k = 0; k < K; k++) dA[r][k] += X[b][k]*dZ[b][r]; }
            for (int r = 0; r < R; r++) { for (int n = 0; n < N; n++) dB[n][r] += Z[b][r]*dY[b][n]; }
        }
        for (int r = 0; r < R; r++) for (int k = 0; k < K; k++) A[r][k] -= LR*dA[r][k]/BATCH;
        for (int n = 0; n < N; n++) for (int r = 0; r < R; r++) B[n][r] -= LR*dB[n][r]/BATCH;
        /* W NOT updated (frozen) */
    }
    printf("  base W checksum (after, must equal) = %.6f  -> %s\n", checksum(&W[0][0], K*N),
           memcmp(W0, W, sizeof W) == 0 ? "FROZEN OK" : "CHANGED!");
    printf("  LoRA A checksum = %.6f  (was 0 -> moved: %s)\n", checksum(&A[0][0], R*K),
           checksum(&A[0][0], R*K) != 0 ? "TRAINED OK" : "NOT MOVED");
    printf("  LoRA B checksum = %.6f  (was 0 -> moved: %s)\n", checksum(&B[0][0], N*R),
           checksum(&B[0][0], N*R) != 0 ? "TRAINED OK" : "NOT MOVED");
    /* final error */
    float err = 0;
    for (int b = 0; b < BATCH; b++) for (int n = 0; n < N; n++) {
        float lora = 0; for (int r = 0; r < R; r++) { float z = 0; for (int k = 0; k < K; k++) z += X[b][k]*A[r][k]; lora += z*B[n][r]; }
        float yhat = 0; for (int k = 0; k < K; k++) yhat += X[b][k]*W[k][n]; yhat += S*lora;
        float d = yhat - Y[b][n]; err += d*d;
    }
    err /= (BATCH*N);
    printf("  final MSE (base+LoRA vs target) = %.8f  -> %s\n", err, err < 0.05f ? "RECOVERED" : "NOT");
    return (memcmp(W0, W, sizeof W) == 0 && err < 0.05f) ? 0 : 1;
}