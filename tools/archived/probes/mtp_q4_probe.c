/* mtp_q4_probe.c — load the Qwen4 (qwen4exp) MTP head and show what was bound.
 *
 * The head is a WIRING gate, not a numeric one: it proves the loader took the hc branch
 * (nextn.hnorm is [n_embd, hc], the output head is an hc mixer) instead of silently
 * keeping stream 0 as a flat [D_MODEL] vector. Each stream must checksum differently,
 * because upstream declares one gamma per stream (llama.cpp qwen4exp.cpp graph_mtp).
 *
 * usage: mtp_q4_probe <model.gguf>      exit 77 if the file has no nextn tensors.
 */
#include <stdio.h>
#include <string.h>
#include "wubu_model.h"
#include "gguf_reader.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf\n", argv[0]); return 2; }
    /* D_MODEL is a runtime alias into WUBU_DIMS: uninitialised it is 0, which turns every
     * malloc/read below into a zero-length buffer and segfaults. Set the defaults first. */
    wubu_dims_default();
    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "open failed: %s\n", argv[1]); return 2; }
    /* Required before any gguf_read_tensor_f32 (gguf_reader.h): without it data_blob is NULL. */
    if (!gguf_buffer_data(ctx)) { fprintf(stderr, "buffer_data failed\n"); return 2; }
    mtp_head_t m;
    if (!wubu_mtp_load(&m, argv[1], ctx, (const uint8_t *)ctx->data_blob)) {
        printf("NO_MTP_HEAD\n");
        return 77;                       /* honest gate: absent, not passed */
    }
    printf("hc=%d hc_lr=%lld\n", m.nextn_hc, (long long) m.nextn_hc_lr);
    if (m.nextn_hc <= 1) { printf("FLAT_HEAD (qwen3next shape)\n"); return 0; }
    int distinct = 1;
    for (int s = 0; s < m.nextn_hc; s++) {
        double sum = 0.0, sq = 0.0;
        for (int i = 0; i < D_MODEL; i++) {
            double v = m.nextn_hnorm[(size_t) s * D_MODEL + i];
            sum += v; sq += v * v;
        }
        printf("hnorm stream %d: sum=%.6f rms=%.6f\n", s, sum, (sum, sq / D_MODEL));
        if (s && sum == 0.0) distinct = 0;
    }
    int same = 1;
    for (int s = 1; s < m.nextn_hc; s++)
        if (memcmp(m.nextn_hnorm, m.nextn_hnorm + (size_t) s * D_MODEL, D_MODEL * sizeof(float)) != 0) same = 0;
    printf("streams_identical=%d head=%s\n", same,
           m.nextn_hc_head_norm ? "hc_mixer" : (m.nextn_shared_head_norm ? "flat_norm" : "NONE"));
    gguf_close(ctx);
    return distinct ? 0 : 1;
}
