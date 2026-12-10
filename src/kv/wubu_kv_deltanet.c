/* wubu_kv_deltanet.c -- see wubu_kv_deltanet.h. Double accumulation. */
#include "wubu_kv_deltanet.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int args_ok(const float *q, const float *k, const float *v,
                   const float *beta, const float *gate, int T, int dk, int dv,
                   const float *S0, float *out)
{
    return q && k && v && beta && gate && T >= 0 && dk >= 1 && dv >= 1 && out;
}

int wubu_gdn_scan_sequential(const float *q, const float *k, const float *v,
                             const float *beta, const float *gate,
                             int T, int dk, int dv,
                             const float *S0, float *out, float *S_out)
{
    if (!args_ok(q, k, v, beta, gate, T, dk, dv, S0, out)) return -1;
    const int SD = dk * dv;
    double *S = (double *) calloc((size_t) SD, sizeof(double));
    double *what = (double *) malloc(sizeof(double) * (size_t) dv);
    if (!S || !what) { free(S); free(what); return -1; }
    if (S0) for (int i = 0; i < SD; ++i) S[i] = S0[i];
    for (int t = 0; t < T; ++t) {
        const double alpha = exp((double) gate[t]);
        const double b = (double) beta[t];
        const float *kt = k + (size_t) t * dk;
        const float *vt = v + (size_t) t * dv;
        const float *qt = q + (size_t) t * dk;
        for (int i = 0; i < SD; ++i) S[i] *= alpha;                    /* decay */
        for (int j = 0; j < dv; ++j) {                                 /* what = S^T k */
            double s = 0.0;
            for (int i = 0; i < dk; ++i) s += S[(size_t) i * dv + j] * (double) kt[i];
            what[j] = s;
        }
        for (int i = 0; i < dk; ++i) {                                 /* S += k (b(v-what))^T */
            const double kb = (double) kt[i] * b;
            double *row = S + (size_t) i * dv;
            for (int j = 0; j < dv; ++j) row[j] += kb * ((double) vt[j] - what[j]);
        }
        float *ot = out + (size_t) t * dv;                             /* o = S^T q */
        for (int j = 0; j < dv; ++j) {
            double s = 0.0;
            for (int i = 0; i < dk; ++i) s += S[(size_t) i * dv + j] * (double) qt[i];
            ot[j] = (float) s;
        }
    }
    if (S_out) for (int i = 0; i < SD; ++i) S_out[i] = (float) S[i];
    free(S); free(what);
    (void) args_ok;
    return 0;
}

int wubu_gdn_scan_chunkwise(const float *q, const float *k, const float *v,
                            const float *beta, const float *gate,
                            int T, int dk, int dv, int chunk,
                            const float *S0, float *out, float *S_out)
{
    if (!args_ok(q, k, v, beta, gate, T, dk, dv, S0, out) || chunk < 1) return -1;
    const int SD = dk * dv;
    double *S = (double *) malloc(sizeof(double) * (size_t) SD);
    if (!S) return -2;
    if (S0) for (int i = 0; i < SD; ++i) S[i] = S0[i];
    else memset(S, 0, sizeof(double) * (size_t) SD);

    for (int t0 = 0; t0 < T; t0 += chunk) {
        int C = chunk;
        if (t0 + C > T) C = T - t0;
        double *cum = (double *) malloc(sizeof(double) * (size_t) C);
        double *A = (double *) calloc((size_t) C * (size_t) C, sizeof(double));      /* strictly lower */
        double *X = (double *) malloc(sizeof(double) * (size_t) C * (size_t) (dv + dk)); /* [nv | kc] */
        double *intra = (double *) malloc(sizeof(double) * (size_t) C * (size_t) C);
        if (!cum || !A || !X || !intra) { free(S); free(cum); free(A); free(X); free(intra); return -2; }
        double c = 0.0;
        for (int i = 0; i < C; ++i) { c += (double) gate[t0 + i]; cum[i] = c; }
        /* A[i][j] = beta_i <k_i,k_j> exp(cum_i-cum_j), j<i ; intra[i][j] = <q_i,k_j> exp(cum_i-cum_j), j<=i */
        for (int i = 0; i < C; ++i) {
            for (int j = 0; j <= i; ++j) {
                const double pw = exp(cum[i] - cum[j]);
                const float *ki = k + (size_t) (t0 + i) * dk;
                const float *kj = k + (size_t) (t0 + j) * dk;
                const float *qi = q + (size_t) (t0 + i) * dk;
                double kk = 0.0, qk = 0.0;
                for (int d = 0; d < dk; ++d) { kk += (double) ki[d] * kj[d]; qk += (double) qi[d] * kj[d]; }
                intra[(size_t) i * C + j] = qk * pw;
                if (j < i) A[(size_t) i * C + j] = (double) beta[t0 + i] * kk * pw;
            }
        }
        /* RHS: [beta*v | beta*k*exp(cum)] */
        for (int i = 0; i < C; ++i) {
            const float *vi = v + (size_t) (t0 + i) * dv;
            const float *ki = k + (size_t) (t0 + i) * dk;
            const double b = (double) beta[t0 + i];
            double *xr = X + (size_t) i * (dv + dk);
            for (int j = 0; j < dv; ++j) xr[j] = b * (double) vi[j];
            const double ek = exp(cum[i]);
            for (int j = 0; j < dk; ++j) xr[dv + j] = b * (double) ki[j] * ek;
        }
        /* forward substitution: (I + A) X = RHS, A strictly lower */
        for (int i = 0; i < C; ++i) {
            double *xr = X + (size_t) i * (dv + dk);
            for (int j = 0; j < i; ++j) {
                const double a = A[(size_t) i * C + j];
                if (a == 0.0) continue;
                const double *xj = X + (size_t) j * (dv + dk);
                for (int m = 0; m < dv + dk; ++m) xr[m] -= a * xj[m];
            }
        }
        /* per-token: vn = nv - kc S ; out = exp(cum_i) q_i S + intra vn ; carry state */
        double *vn = (double *) malloc(sizeof(double) * (size_t) C * (size_t) dv);
        if (!vn) { free(S); free(cum); free(A); free(X); free(intra); return -2; }
        for (int i = 0; i < C; ++i) {
            const double *kc = X + (size_t) i * (dv + dk) + dv;
            double *vn_i = vn + (size_t) i * dv;
            for (int j = 0; j < dv; ++j) {
                double s = 0.0;
                for (int d = 0; d < dk; ++d) s += kc[d] * S[(size_t) d * dv + j];
                vn_i[j] = X[(size_t) i * (dv + dk) + j] - s;
            }
        }
        for (int i = 0; i < C; ++i) {
            float *ot = out + (size_t) (t0 + i) * dv;
            const float *qi = q + (size_t) (t0 + i) * dk;
            const double eq = exp(cum[i]);
            for (int j = 0; j < dv; ++j) {
                double s = 0.0;
                for (int d = 0; d < dk; ++d) s += eq * (double) qi[d] * S[(size_t) d * dv + j];
                for (int m = 0; m <= i; ++m) s += intra[(size_t) i * C + m] * vn[(size_t) m * dv + j];
                ot[j] = (float) s;
            }
        }
        const double cd = exp(cum[C - 1]);
        for (int i = 0; i < SD; ++i) S[i] *= cd;
        for (int i = 0; i < C; ++i) {
            const double dec = exp(cum[C - 1] - cum[i]);
            const float *ki = k + (size_t) (t0 + i) * dk;
            const double *vn_i = vn + (size_t) i * dv;
            for (int d = 0; d < dk; ++d) {
                const double kd = (double) ki[d] * dec;
                double *row = S + (size_t) d * dv;
                for (int j = 0; j < dv; ++j) row[j] += kd * vn_i[j];
            }
        }
        free(cum); free(A); free(X); free(intra); free(vn);
    }
    if (S_out) for (int i = 0; i < SD; ++i) S_out[i] = (float) S[i];
    free(S);
    return 0;
}
