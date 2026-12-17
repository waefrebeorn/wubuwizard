/* mk_adapter.c - generate a SYNTHETIC LoRA adapter fixture (test, not a trained model)
 * in the simple text format wubu_lora_consume.c reads: ONE line per tensor,
 * 5 tab-separated fields: layer, name, "rxc", a_csv, b_csv. */
#include <stdio.h>
#include <stdlib.h>
static void emit(FILE *fp, const char *layer, const char *name, int r, int c,
                 float scale, int odd) {
    fprintf(fp, "%s\t%s\t%dx%d\t", layer, name, r, c);
    for (int i = 0; i < r*c; i++) fprintf(fp, "%.6f%s", ((i%odd)-odd/2)*scale, i==r*c-1?"":",");
    fprintf(fp, "\t");
    for (int i = 0; i < c*r; i++) fprintf(fp, "%.6f%s", ((i%(odd+2))-(odd+2)/2)*scale*2, i==c*r-1?"":",");
    fprintf(fp, "\n");
}
int main(int argc, char **argv) {
    const char *out = (argc > 1) ? argv[1] : "/tmp/synth_lora.txt";
    FILE *fp = fopen(out, "w");
    if (!fp) return 1;
    fprintf(fp, "lora v1\n");
    emit(fp, "0", "model.layers.0.self_attn.q_proj.lora_A", 4, 256, 0.01f, 7);
    emit(fp, "0", "model.layers.0.self_attn.q_proj.lora_B", 256, 4, 0.01f, 5);
    emit(fp, "0", "model.layers.0.mlp.down_proj.lora_A", 16, 1024, 0.005f, 11);
    emit(fp, "0", "model.layers.0.mlp.down_proj.lora_B", 1024, 16, 0.02f, 3);
    fclose(fp);
    printf("wrote synthetic adapter: %s (4 tensors)\n", out);
    return 0;
}