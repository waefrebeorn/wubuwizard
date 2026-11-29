/* wubu_cuda_attn_ops.cu -- the elementwise and attention device ops, split out of
 * wubu_cuda_quant.cu.
 *
 * These are the kernels the fused attention half-layer is built from, plus their host
 * wrappers: gelu_mul, rms_norm_row, residual_add, rope, attn_decode, kv_append. They have
 * no state of their own, which is what made them the safe next region - the FFN and the
 * resident tier both carry statics that would have to move with them.
 *
 * Split from wubu_cuda_quant.cu (4326 -> 4011 -> 3632 lines) with the GPU identity gate
 * re-run after each move: same model, same prompt, same 86 tokens, same sha256.
 */
#include "wubu_cuda_shared.h"
#include "wubu_expf.h"   /* one deterministic expf, shared with the CPU attention */
#include "wubu_trig.h"   /* one deterministic sin/cos, likewise */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__global__ void gelu_mul_kernel(const float * __restrict__ g, float * __restrict__ u, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = g[i];
    /* g4_gelu_tanh() in the CPU engine uses the ERF form (llama.cpp LLM_FFN_GELU is
     * ggml_gelu), not the tanh approximation. The device must use the same expression or
     * the two paths differ by ~1e-3 per element and can eventually flip a token. */
    u[i] = u[i] * (0.5f * x * (1.0f + erff(x * 0.7071067811865476f)));
}

/* ---- device building blocks for a device-resident layer --------------------------
 * These mirror g4_rms_norm(), the V normalisation and g4_rope_apply() exactly, so moving
 * a layer onto the device does not silently change any arithmetic. */

/* out[i] = x[i] * inv_rms * w[i]; w may be NULL (Gemma 4 normalises V with no weight). */
__global__ void rms_norm_row_kernel(const float * __restrict__ x, const float * __restrict__ w,
                                    float * __restrict__ out, int n, float eps, int has_w)
{
    __shared__ float red[32];
    const int row = blockIdx.x;
    const float *xr = x + (size_t)row * n;
    float *orow = out + (size_t)row * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int nw = (blockDim.x + 31) / 32;
        for (int i = 0; i < nw; ++i) tot += red[i];
        {
            /* same expression as the CPU: double sqrt + divide, not rsqrtf */
            const double msv = (double)(tot / (float)n + eps);
            red[0] = (float)(1.0 / sqrt(msv));
        }
    }
    __syncthreads();
    const float inv = red[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        orow[i] = has_w ? xr[i] * inv * w[i] : xr[i] * inv;
}

__global__ void residual_add_kernel(float * __restrict__ x, const float * __restrict__ y, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

/* Mirrors g4_rope_apply: same theta_scale, same freqs guard, Q and K loops kept separate. */
__global__ void rope_kernel(float * __restrict__ q, float * __restrict__ k,
                            float pos, int d_head, int q_stride, int k_stride,
                            int n_rot, float theta_scale, const float * __restrict__ freqs,
                            int n_q_heads, int n_k_heads)
{
    const int half = n_rot / 2;
    /* The grid is dim3(1, n_q_heads, n_k_heads), so a Q head must be rotated once, not
     * once per (y,z) block: guard on z == 0. (K takes the symmetric guard on y == 0 below.)
     * Without these two guards the same head is rotated n_k_heads or n_q_heads times, which
     * measures as a max-abs error of ~12 on q while k and v stay exact. */
    if (blockIdx.z != 0) { }
    else for (int h = blockIdx.y; h < n_q_heads; h += gridDim.y) {
        float *qv = q + (size_t)blockIdx.x * q_stride + (size_t)h * d_head;
        for (int j = threadIdx.x; j < half; j += blockDim.x) {
            const float ff = freqs ? freqs[j] : 1.0f;
            if (ff > 1e20f) continue;
            /* same construction as the CPU: repeated multiply and one shared sin/cos */
            float tf = 1.0f;
            for (int kk = 0; kk < j; kk++) tf *= theta_scale;
            const float theta = pos * tf / ff;
            float st, ct;
            wubu_sincosf(theta, &st, &ct);
            const float q0 = qv[j], q1 = qv[j + half];
            qv[j] = q0 * ct - q1 * st;
            qv[j + half] = q0 * st + q1 * ct;
        }
    }
    /* K must be rotated ONCE per head, not once per (q head x k head) block: the grid is
     * dim3(1, n_q_heads, n_k_heads), so without this guard every block with the same z
     * re-rotated the same K head - measured as a 1.4 max-abs error on k. */
    if (!k || blockIdx.y != 0) return;
    for (int h = blockIdx.z; h < n_k_heads; h += gridDim.z) {
        float *kv = k + (size_t)blockIdx.x * k_stride + (size_t)h * d_head;
        for (int j = threadIdx.x; j < half; j += blockDim.x) {
            const float ff = freqs ? freqs[j] : 1.0f;
            if (ff > 1e20f) continue;
            /* same construction as the CPU: repeated multiply and one shared sin/cos */
            float tf = 1.0f;
            for (int kk = 0; kk < j; kk++) tf *= theta_scale;
            const float theta = pos * tf / ff;
            float st, ct;
            wubu_sincosf(theta, &st, &ct);
            const float k0 = kv[j], k1 = kv[j + half];
            kv[j] = k0 * ct - k1 * st;
            kv[j + half] = k0 * st + k1 * ct;
        }
    }
}

/* Decode attention for ONE query position, mirroring g4_sliding_attn_cpu: no kq scale
 * (Gemma 4 sets f_attention_scale = 1.0), softmax over [kv_start, kv_start+kv_len), GQA
 * mapping kv_h = hq / (n_heads / n_kv_heads). One block per head; scores in dynamic
 * shared memory (kv_len floats). */
__global__ void attn_decode_kernel(const float * __restrict__ q,
                                   const float * __restrict__ kc,
                                   const float * __restrict__ vc,
                                   float * __restrict__ out,
                                   int n_heads, int n_kv_heads, int hd,
                                   int kv_start, int kv_len, int kvd)
{
    /* Arithmetic deliberately mirrors g4_dotf and the CPU softmax in the engine, so the
     * attention row is bit-identical rather than merely close. g4_dotf is two 8-lane FMA
     * accumulators combined by add, then add(lo,hi), then two hadd steps; the softmax sum is
     * sequential over cached positions; the value loop is (e * inv) * v accumulated in kp
     * order. Measured with G4_ATTN_ADIFF: before this the row differed by 4.3e-07 relative,
     * which is enough to flip a token once 40 layers of it accumulate. */
    extern __shared__ float sh[];
    const int hq = blockIdx.x;
    const int kv_h = hq / (n_heads / n_kv_heads);
    const float *qvec = q + (size_t)hq * hd;
    const float *K = kc + (size_t)kv_h * hd;
    const float *V = vc + (size_t)kv_h * hd;

    float lmax = -3.4e38f;
    for (int kp = threadIdx.x; kp < kv_len; kp += blockDim.x) {
        const float *kvp = K + (size_t)(kv_start + kp) * kvd;
        float a[16];
        for (int j = 0; j < 16; ++j) a[j] = 0.0f;
        const int full = hd & ~15;
        for (int d = 0; d < full; d += 16) {
            for (int j = 0; j < 16; ++j)
                a[j] = __fmaf_rn(qvec[d + j], kvp[d + j], a[j]);
        }
        float l[8];
        for (int j = 0; j < 8; ++j) l[j] = a[j] + a[j + 8];
        float sc = ((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7]));
        for (int d = full; d < hd; ++d) sc += qvec[d] * kvp[d];
        sh[kp] = sc;
        if (sc > lmax) lmax = sc;
    }
    __shared__ float red[32];
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = lmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -3.4e38f;
        const int nw = (blockDim.x + 31) / 32;
        for (int i = 0; i < nw; ++i) m = fmaxf(m, red[i]);
        red[0] = m;
    }
    __syncthreads();
    const float max_s = red[0];

    for (int kp = threadIdx.x; kp < kv_len; kp += blockDim.x)
        sh[kp] = (float)exp((double)(sh[kp] - max_s));
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;                      /* sequential, like the CPU */
        for (int kp = 0; kp < kv_len; ++kp) s += sh[kp];
        red[0] = 1.0f / (s + 1e-10f);
    }
    __syncthreads();
    const float inv = red[0];

    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int kp = 0; kp < kv_len; ++kp) {
            const float w = __fmul_rn(sh[kp], inv);
            acc = __fmaf_rn(w, V[(size_t)(kv_start + kp) * kvd + d], acc);
        }
        out[(size_t)hq * hd + d] = acc;
    }
}

WUBU_EXPORT int wubu_cuda_attn_dev(const float *d_q, const float *d_kc, const float *d_vc,
                                   float *d_out, int n_heads, int n_kv_heads, int hd,
                                   int kv_start, int kv_len, int kvd)
{
    if (!d_q || !d_kc || !d_vc || !d_out || n_heads <= 0 || hd <= 0 || kv_len <= 0) return -1;
    if ((size_t)kv_len * sizeof(float) > 48 * 1024) return -2;   /* shared-mem ceiling */
    attn_decode_kernel<<<n_heads, 128, (size_t)kv_len * sizeof(float)>>>(
        d_q, d_kc, d_vc, d_out, n_heads, n_kv_heads, hd, kv_start, kv_len, kvd);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

/* Append one token's k/v into the device KV cache (kvd floats each). */
__global__ void kv_append_kernel(float * __restrict__ kc, float * __restrict__ vc,
                                 const float * __restrict__ ksrc, const float * __restrict__ vsrc,
                                 int pos, int kvd)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kvd) return;
    kc[(size_t)pos * kvd + i] = ksrc[i];
    vc[(size_t)pos * kvd + i] = vsrc[i];
}

WUBU_EXPORT int wubu_cuda_kv_append_dev(float *d_kc, float *d_vc, const float *d_ksrc,
                                        const float *d_vsrc, int pos, int kvd)
{
    if (!d_kc || !d_vc || !d_ksrc || !d_vsrc || pos < 0 || kvd <= 0) return -1;
    kv_append_kernel<<<(kvd + 255) / 256, 256>>>(d_kc, d_vc, d_ksrc, d_vsrc, pos, kvd);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

/* Host wrapper for the KV round trip: prime n rows, append one, download, so the
 * prime+append mechanics can be checked independently of the engine. */
WUBU_EXPORT int wubu_cuda_kv_roundtrip_host(const void *h_k, const void *h_v, int n,
                                            const void *h_ka, const void *h_va, int pos,
                                            int kvd, int cap, float *out_k, float *out_v)
{
    void *dk = NULL, *dv = NULL, *dka = NULL, *dva = NULL;
    int rc = -1;
    const size_t rowb = (size_t)kvd * sizeof(float);
    if (n < 0 || pos < 0 || pos >= cap || kvd <= 0) return -1;
    if (cudaMalloc(&dk, rowb * (size_t)cap) != cudaSuccess) goto done;
    if (cudaMalloc(&dv, rowb * (size_t)cap) != cudaSuccess) goto done;
    if (n > 0) {
        if (cudaMalloc(&dka, rowb * (size_t)n) != cudaSuccess) goto done;
        if (cudaMalloc(&dva, rowb * (size_t)n) != cudaSuccess) goto done;
        if (cudaMemcpy(dka, h_k, rowb * (size_t)n, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
        if (cudaMemcpy(dva, h_v, rowb * (size_t)n, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
        if (cudaMemcpy(dk, dka, rowb * (size_t)n, cudaMemcpyDeviceToDevice) != cudaSuccess) goto done;
        if (cudaMemcpy(dv, dva, rowb * (size_t)n, cudaMemcpyDeviceToDevice) != cudaSuccess) goto done;
    }
    {
        void *dkt = NULL, *dvt = NULL;
        if (cudaMalloc(&dkt, rowb) != cudaSuccess) goto done;
        if (cudaMalloc(&dvt, rowb) != cudaSuccess) goto done;
        if (cudaMemcpy(dkt, h_ka, rowb, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
        if (cudaMemcpy(dvt, h_va, rowb, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
        if (wubu_cuda_kv_append_dev((float *)dk, (float *)dv, (const float *)dkt,
                                    (const float *)dvt, pos, kvd) != 0) { cudaFree(dkt); cudaFree(dvt); goto done; }
        cudaFree(dkt); cudaFree(dvt);
    }
    if (cudaMemcpy(out_k, dk, rowb * (size_t)cap, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    if (cudaMemcpy(out_v, dv, rowb * (size_t)cap, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    rc = 0;
done:
    if (dk) cudaFree(dk);
    if (dv) cudaFree(dv);
    if (dka) cudaFree(dka);
    if (dva) cudaFree(dva);
    return rc;
}

/* Host wrappers for the gate. */
WUBU_EXPORT int wubu_cuda_attn_host(const void *h_q, const void *h_kc, const void *h_vc,
                                    float *h_out, int n_heads, int n_kv_heads, int hd,
                                    int kv_start, int kv_len, int kvd, int kcap)
{
    void *dq = NULL, *dkc = NULL, *dvc = NULL, *dout = NULL;
    int rc = -1;
    const size_t qb = (size_t)n_heads * hd * sizeof(float);
    const size_t kvb = (size_t)kcap * kvd * sizeof(float);
    if (cudaMalloc(&dq, qb) != cudaSuccess) goto done;
    if (cudaMalloc(&dkc, kvb) != cudaSuccess) goto done;
    if (cudaMalloc(&dvc, kvb) != cudaSuccess) goto done;
    if (cudaMalloc(&dout, qb) != cudaSuccess) goto done;
    if (cudaMemcpy(dq, h_q, qb, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    if (cudaMemcpy(dkc, h_kc, kvb, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    if (cudaMemcpy(dvc, h_vc, kvb, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    if (wubu_cuda_attn_dev((const float *)dq, (const float *)dkc, (const float *)dvc,
                           (float *)dout, n_heads, n_kv_heads, hd, kv_start, kv_len, kvd) != 0) goto done;
    if (cudaMemcpy(h_out, dout, qb, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    rc = 0;
done:
    if (dq) cudaFree(dq);
    if (dkc) cudaFree(dkc);
    if (dvc) cudaFree(dvc);
    if (dout) cudaFree(dout);
    return rc;
}

WUBU_EXPORT int wubu_cuda_rms_norm_dev(const float *d_x, const float *d_w, float *d_out,
                                       int rows, int n, float eps, int has_w);
WUBU_EXPORT int wubu_cuda_residual_add_dev(float *d_x, const float *d_y, int n);
WUBU_EXPORT int wubu_cuda_rope_dev(float *d_q, float *d_k, float pos, int d_head,
                                   int q_stride, int k_stride, int n_rot, float theta_scale,
                                   const float *d_freqs, int n_q_heads, int n_k_heads);

/* Host wrappers for the gate: these three kernels are compared against the CPU
 * implementations (g4_rms_norm, the V normalisation, g4_rope_apply) element by element. */
WUBU_EXPORT int wubu_cuda_rms_norm_host(const void *h_x, const void *h_w, float *h_out,
                                        int rows, int n, float eps, int has_w)
{
    void *dx = NULL, *dw = NULL, *dout = NULL;
    int rc = -1;
    const size_t nb = (size_t)rows * n * sizeof(float);
    if (cudaMalloc(&dx, nb) != cudaSuccess) goto done;
    if (cudaMalloc(&dout, nb) != cudaSuccess) goto done;
    if (has_w) {
        if (cudaMalloc(&dw, (size_t)n * sizeof(float)) != cudaSuccess) goto done;
        if (cudaMemcpy(dw, h_w, (size_t)n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    }
    if (cudaMemcpy(dx, h_x, nb, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    if (wubu_cuda_rms_norm_dev((const float *)dx, (const float *)dw, (float *)dout,
                               rows, n, eps, has_w) != 0) goto done;
    if (cudaMemcpy(h_out, dout, nb, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    rc = 0;
done:
    if (dx) cudaFree(dx);
    if (dw) cudaFree(dw);
    if (dout) cudaFree(dout);
    return rc;
}

WUBU_EXPORT int wubu_cuda_residual_add_host(const void *h_x, const void *h_y, float *h_out, int n)
{
    void *dx = NULL, *dy = NULL;
    int rc = -1;
    const size_t nb = (size_t)n * sizeof(float);
    if (cudaMalloc(&dx, nb) != cudaSuccess) goto done;
    if (cudaMalloc(&dy, nb) != cudaSuccess) goto done;
    if (cudaMemcpy(dx, h_x, nb, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    if (cudaMemcpy(dy, h_y, nb, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    if (wubu_cuda_residual_add_dev((float *)dx, (const float *)dy, n) != 0) goto done;
    if (cudaMemcpy(h_out, dx, nb, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    rc = 0;
done:
    if (dx) cudaFree(dx);
    if (dy) cudaFree(dy);
    return rc;
}

WUBU_EXPORT int wubu_cuda_rope_host(const void *h_q, const void *h_k, float *h_qo, float *h_ko,
                                    float pos, int d_head, int q_stride, int k_stride,
                                    int n_rot, float theta_scale, const void *h_freqs,
                                    int n_heads, int n_k_heads, int has_freqs)
{
    void *dq = NULL, *dk = NULL, *df = NULL;
    int rc = -1;
    const size_t qb = (size_t)q_stride * sizeof(float);
    const size_t kb = (size_t)k_stride * sizeof(float);
    if (cudaMalloc(&dq, qb) != cudaSuccess) goto done;
    if (h_k && cudaMalloc(&dk, kb) != cudaSuccess) goto done;
    if (cudaMemcpy(dq, h_q, qb, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    if (h_k && cudaMemcpy(dk, h_k, kb, cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    if (has_freqs) {
        if (cudaMalloc(&df, (size_t)(n_rot / 2) * sizeof(float)) != cudaSuccess) goto done;
        if (cudaMemcpy(df, h_freqs, (size_t)(n_rot / 2) * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) goto done;
    }
    if (wubu_cuda_rope_dev((float *)dq, h_k ? (float *)dk : NULL, pos, d_head, q_stride, k_stride,
                           n_rot, theta_scale, (const float *)df, n_heads, n_k_heads) != 0) goto done;
    if (cudaMemcpy(h_qo, dq, qb, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    if (h_k && h_ko && cudaMemcpy(h_ko, dk, kb, cudaMemcpyDeviceToHost) != cudaSuccess) goto done;
    rc = 0;
done:
    if (dq) cudaFree(dq);
    if (dk) cudaFree(dk);
    if (df) cudaFree(df);
    return rc;
}

WUBU_EXPORT int wubu_cuda_rms_norm_dev(const float *d_x, const float *d_w, float *d_out,
                                       int rows, int n, float eps, int has_w)
{
    if (!d_x || !d_out || rows <= 0 || n <= 0) return -1;
    rms_norm_row_kernel<<<rows, 256>>>(d_x, d_w, d_out, n, eps, has_w);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

WUBU_EXPORT int wubu_cuda_residual_add_dev(float *d_x, const float *d_y, int n)
{
    if (!d_x || !d_y || n <= 0) return -1;
    residual_add_kernel<<<(n + 255) / 256, 256>>>(d_x, d_y, n);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

WUBU_EXPORT int wubu_cuda_rope_dev(float *d_q, float *d_k, float pos, int d_head,
                                   int q_stride, int k_stride, int n_rot, float theta_scale,
                                   const float *d_freqs, int n_q_heads, int n_k_heads)
{
    if (!d_q || d_head <= 0 || n_rot <= 0) return -1;
    rope_kernel<<<dim3(1, n_q_heads, n_k_heads > 0 ? n_k_heads : 1), 128>>>(
        d_q, d_k, pos, d_head, q_stride, k_stride, n_rot, theta_scale, d_freqs,
        n_q_heads, n_k_heads);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
