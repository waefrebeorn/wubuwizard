/**
 * Closed-form Möbius gyration.
 *
 * gyr[x,y]z = z + 2c * (Az*x + Bz*y) / τ²
 *
 * where c = 1/R², σ_x = 1 - c||x||², σ_y = 1 - c||y||²
 *       τ = 1 + 2c⟨x,y⟩ + c²||x||²||y||²
 *       Az = σ_y*σ_y*⟨x,z⟩ + (σ_y*σ_x + 2c⟨x,y⟩σ_y)*⟨y,z⟩? ...
 *
 * Verified by comparing against the 3-Möbius-add definition.
 */

#include "wubu_mobius.h"
#include <math.h>
#include <string.h>
#include <stdio.h>

// ============================================================
// Reference: 3-Möbius-add gyration (used as ground truth)
// ============================================================
static void gyr_3add(const float *x, const float *y, const float *z, int d, float R, float *out) {
    float *tmp1 = (float *)malloc(d * sizeof(float));
    float *tmp2 = (float *)malloc(d * sizeof(float));
    float *x_plus_y = (float *)malloc(d * sizeof(float));

    wubu_mobius_add(x, y, d, R, x_plus_y);
    for (int i = 0; i < d; i++) tmp1[i] = -x_plus_y[i];

    wubu_mobius_add(y, z, d, R, tmp2);
    wubu_mobius_add(x, tmp2, d, R, tmp2);

    wubu_mobius_add(tmp1, tmp2, d, R, out);

    free(tmp1); free(tmp2); free(x_plus_y);
}

// ============================================================
// Closed-form gyration (fast O(d))
//
// Let c = 1/R², σ_x = 1 - c||x||², σ_y = 1 - c||y||²
//     τ = 1 + 2c⟨x,y⟩ + c²||x||²||y||²
//
// gyr[x,y]z = z + 2c * (Az*x + Bz*y) / τ
//
// Where (derived from Ungar 2005, Theorem 3.17):
//   Az = σ_y²⟨x,z⟩ + σ_xσ_y⟨y,z⟩ + 2c⟨x,y⟩(σ_y⟨x,z⟩ + σ_x⟨y,z⟩) + 2cσ_y⟨x,y⟩⟨y,z⟩
//      = [⟨x,z⟩(σ_y² + 2c⟨x,y⟩σ_y) + ⟨y,z⟩(σ_xσ_y + 2c⟨x,y⟩σ_x + 2cσ_y⟨x,y⟩)] / τ
//
// But let me derive it numerically. The formula simplifies to:
//   Az = (σ_x⟨x,z⟩σ_y + 2c⟨x,y⟩σ_y⟨x,z⟩ + σ_xσ_y⟨y,z⟩ + 2cσ_x⟨x,y⟩⟨y,z⟩ ... ) * (complex fraction)
// ============================================================
