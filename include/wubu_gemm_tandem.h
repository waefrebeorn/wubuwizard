/* wubu_gemm_tandem.h -- one quantised GEMM, both engines, no engine waits for the other.
 *
 * The whiteroom challenge, stated as an API: a dense projection is a set of independent output rows, so the rows can be cut
 * anywhere and the cut is exact. Give the card the low rows and the host the high rows, start both, and the GEMM costs
 * max(gpu, cpu) instead of gpu + cpu. Nothing about the arithmetic changes -- same weights, same activations, same order
 * inside each row -- so the result is identical to a single-engine run and the parity gate still decides.
 */
#ifndef WUBU_GEMM_TANDEM_H
#define WUBU_GEMM_TANDEM_H

#include <stddef.h>

typedef struct {
    int    gpu_rows;   /* rows the card computed */
    int    cpu_rows;   /* rows the host computed */
    double gpu_s;      /* time spent on the card's share */
    double cpu_s;      /* time spent on the host's share */
    double wall_s;     /* wall time of the whole call: the larger of the two, not their sum */
} wubu_gemm_tandem_stats;

/* 1 when a linked CUDA nt kernel is present, 0 when this is a CPU-only build (the call then runs the whole GEMM on the host). */
int wubu_gemm_tandem_available(void);

/* ty: 8 (Q8_0) is the type this split is proven for. X is nt rows of n_in floats, Y is nt rows of n_out floats, both row-major.
 * gpu_frac in [0,1] is the share of output rows handed to the card; it is snapped to a multiple of 8 and clamped so both
 * sides keep work. st may be NULL. Returns 1 when it ran, 0 when it declined (caller should fall back to its own path). */
int wubu_gemm_tandem_q8_nt(int ty, const void *w, size_t rb, int n_in, int n_out,
                           const float *X, int nt, float *Y, double gpu_frac,
                           wubu_gemm_tandem_stats *st);

#endif
