/* iq2_decode_probe.c -- do the shader's table lookups reproduce the tree's decoder, element by element?
 *
 * The kernel reads a block as: byte l of aux32[0] = grid index; (aux32[1] >> 7l) & 0x7F = sign code; aux32[1] >> 28 =
 * scale. The tree's iq2_xxs_decode_int8 says exactly the same thing, so this probe prints both for one block and the
 * first index where they disagree. If they agree here, any parity failure is in the shader's buffer arithmetic, not in
 * the interpretation of the format.
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>

void iq2_xxs_decode_int8(const uint8_t *block, int8_t *w256, int8_t *isc8, float *dfac);

/* The tables, as the C file holds them (this probe is about indexing, not about the table contents). */
extern const uint64_t *iq2xxs_grid_probe(void);
extern const uint8_t *ksigns_iq2xs_probe(void);

int main(void) {
    uint8_t block[66];
    memset(block, 0, sizeof block);
    uint16_t h = 0x0C00;              /* a small positive f16 */
    memcpy(block, &h, 2);
    for (int j = 0; j < 64; ++j) block[2 + j] = (uint8_t) (j * 37 + 11);

    int8_t w256[256]; int8_t isc8[8]; float dfac = 0.0f;
    iq2_xxs_decode_int8(block, w256, isc8, &dfac);
    const uint64_t *grid = iq2xxs_grid_probe();
    const uint8_t *ks = ksigns_iq2xs_probe();

    int bad = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t *aux8 = block + 2 + 8 * ib;
        uint32_t aux0, aux1;
        memcpy(&aux0, aux8, 4);
        memcpy(&aux1, aux8 + 4, 4);
        for (int l = 0; l < 4; ++l) {
            const uint8_t gi = (uint8_t) ((aux0 >> (8 * l)) & 0xFF);
            const uint8_t sc = (uint8_t) ((aux1 >> (7 * l)) & 0x7F);
            const uint8_t sgn = ks[sc];
            const uint64_t g = grid[gi];
            for (int j = 0; j < 8; ++j) {
                int mine = (int) ((g >> (8 * j)) & 0xFFu);
                if (sgn & (1u << j)) mine = -mine;
                const int idx = ib * 32 + l * 8 + j;
                if (mine != (int) w256[idx]) {
                    if (bad < 8)
                        printf("MISMATCH idx=%d ib=%d l=%d j=%d tree=%d shader=%d (gi=%u sc=%u sgn=%u)\n",
                               idx, ib, l, j, (int) w256[idx], mine, gi, sc, sgn);
                    ++bad;
                }
            }
        }
    }
    printf("int8 weights: %d mismatches of 256; isc8[0..7]=%d %d %d %d %d %d %d %d dfac=%.8f\n",
           bad, isc8[0], isc8[1], isc8[2], isc8[3], isc8[4], isc8[5], isc8[6], isc8[7], (double) dfac);
    return bad ? 1 : 0;
}
