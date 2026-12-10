/* iq2_tables_probe.c -- exposes the tree's IQ2_XXS tables to tools/iq2_decode_probe.c without copying them.
 * The shim INCLUDES the owner, so there is still exactly one copy of the tables in the tree. */
#include "../src/dequant_iq2_xxs.c"
const uint64_t *iq2xxs_grid_probe(void) { return iq2xxs_grid; }
const uint8_t *ksigns_iq2xs_probe(void) { return ksigns_iq2xs; }
