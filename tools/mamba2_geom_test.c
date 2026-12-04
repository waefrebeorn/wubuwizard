/* Contract test for wubu_mamba2_check_geometry and the derived widths. */
#include "wubu_mamba2.h"
#include <stdio.h>

static int fails = 0, total = 0;
static void expect(const char *what, int got, int want)
{
    const int ok = (got == want);
    if (!ok) ++fails;
    ++total;
    printf("%-52s got=%-6d want=%-6d %s\n", what, got, want, ok ? "PASS" : "FAIL");
}

int main(void)
{
    /* Qwen4-35B-A3B, read from its GGUF header */
    const int d_model = 2048, d_inner = 4096, n_head = 16, head_dim = 256;
    const int n_group = 16, d_state = 128, dt_rank = 32, d_conv = 4;

    expect("Qwen4 geometry accepted", wubu_mamba2_check_geometry(d_inner, n_head, head_dim, n_group, d_state, dt_rank, d_conv, d_model), 1);
    expect("Qwen4 conv width (x,B,C)", wubu_mamba2_conv_dim(d_inner, n_group, d_state), 4096 + 2 * 16 * 128);
    expect("Qwen4 d_in_proj", wubu_mamba2_in_proj_dim(d_inner, n_group, d_state, dt_rank), 4096 + 8192 + 32);

    /* perturbations that must be rejected -- each is a shape a plausible-looking config could produce */
    expect("reject d_inner != n_head*head_dim", wubu_mamba2_check_geometry(d_inner + 8, n_head, head_dim, n_group, d_state, dt_rank, d_conv, d_model), 0);
    expect("reject dt_rank = 48 (not a real rank)", wubu_mamba2_check_geometry(d_inner, n_head, head_dim, n_group, d_state, 48, d_conv, d_model), 0);
    expect("reject d_conv = 1", wubu_mamba2_check_geometry(d_inner, n_head, head_dim, n_group, d_state, dt_rank, 1, d_model), 0);
    expect("reject zero d_state", wubu_mamba2_check_geometry(d_inner, n_head, head_dim, n_group, 0, dt_rank, d_conv, d_model), 0);
    expect("reject zero d_model", wubu_mamba2_check_geometry(d_inner, n_head, head_dim, n_group, d_state, dt_rank, d_conv, 0), 0);

    printf("%s (%d/%d checks)\n", fails ? "MAMBA2 GEOM GATE FAILED" : "MAMBA2 GEOM GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
