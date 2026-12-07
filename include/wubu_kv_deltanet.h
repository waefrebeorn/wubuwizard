/* wubu_kv_deltanet.h -- gated DeltaNet scan: sequential reference + chunkwise
 * (WY/TRSM) equivalent (G16 piece 4b host math).
 *
 * Recurrence (decay-then-delta, per token t; S is [dk][dv] row-major):
 *   S     <- alpha_t * S                      alpha_t = exp(g_t)
 *   what  <- S^T k_t                          (prediction from decayed state)
 *   S     <- S + k_t (beta_t (v_t - what))^T  (delta erase/write)
 *   o_t    = S^T q_t
 *
 * The chunkwise form follows the published WY representation: within a
 * chunk, effective values/keys come from one unitriangular solve
 *   (I + A) [nv | kc] = [beta*v | beta*k*exp(cum)],  A[i][j] = beta_i<k_i,k_j>exp(cum_i-cum_j) (j<i)
 * then outputs/state use decayed intra-chunk couplings. It is mathematically
 * identical to the sequential scan (proven by test_kv_deltanet to f32
 * storage precision) and is the form a GPU prefill kernel takes.
 *
 * Engine wiring note (reconciled 2026-12-07 against wubu_ssm.c's live
 * sequential scan, steps 8a-8e): the engine decays first, predicts from the
 * decayed state, and writes h[i][j] += k[j]*delta[i] with h laid out
 * [dv][dk] -- i.e. h = S^T of this module's convention, output h@q (times
 * its 1/sqrt(D) scale, left to the caller here). Snapshot/restore across
 * evidence refresh is then a plain state copy (S0/S_out below) once the
 * engine refresh path exists; test_kv_deltanet gates the transpose mapping.
 */
#ifndef WUBU_KV_DELTANET_H
#define WUBU_KV_DELTANET_H

/* Sequential scan. q,k: [T][dk]; v: [T][dv]; beta,gate: [T] (gate = log-decay).
 * S0: [dk*dv] initial state or NULL for zero. out: [T][dv]; S_out: [dk*dv] or NULL.
 * Returns 0 ok, -1 bad args. */
int wubu_gdn_scan_sequential(const float *q, const float *k, const float *v,
                             const float *beta, const float *gate,
                             int T, int dk, int dv,
                             const float *S0, float *out, float *S_out);

/* Chunkwise WY scan; chunk >= 1 (tail chunk processed at its own length).
 * Identical outputs/state to the sequential scan. Returns 0/-1/-2. */
int wubu_gdn_scan_chunkwise(const float *q, const float *k, const float *v,
                            const float *beta, const float *gate,
                            int T, int dk, int dv, int chunk,
                            const float *S0, float *out, float *S_out);

#endif /* WUBU_KV_DELTANET_H */
