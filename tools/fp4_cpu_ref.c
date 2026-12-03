/* The tree's own NVFP4 decoder, called on the real row bytes -- the oracle that decides, so the comparison no longer depends
 * on a reference written inside the GPU probe. dot_row_nvfp4_fast is the shipped AVX2 path (1.74 G weights/s).
 * usage: fp4_cpu_ref <gguf> <offset> <rows> <K> <xq.bin> [nrows]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void dequantize_row_nvfp4(const unsigned char *data, float *output, long n_elems);
void dot_row_nvfp4_fast(const unsigned char *data, const float *x, long n_elems, float *out);

int main(int argc, char **argv)
{
    if (argc < 6) { fprintf(stderr, "usage: %s <gguf> <offset> <rows> <K> <xq.bin> [nrows]\n", argv[0]); return 2; }
    const long long off = atoll(argv[2]);
    const int M = atoi(argv[3]), K = atoi(argv[4]);
    int show = (argc > 6) ? atoi(argv[6]) : 8;
    const size_t rb = (size_t) (K / 64) * 36;

    float *x = malloc((size_t) K * sizeof(float));
    FILE *fx = fopen(argv[5], "rb");
    if (!fx || fread(x, sizeof(float), (size_t) K, fx) != (size_t) K) { fprintf(stderr, "bad xq\n"); return 2; }
    fclose(fx);

    unsigned char *W = malloc(rb * (size_t) M);
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    fseek(f, (long) off, SEEK_SET);
    if (fread(W, 1, rb * (size_t) M, f) != rb * (size_t) M) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);

    FILE *fo = NULL;
    if (show <= 0) { fo = fopen("/tmp/cpu_y.bin", "wb"); show = M; }
    for (int m = 0; m < (show < M ? show : M); ++m) {
        float y = 0;
        dot_row_nvfp4_fast(W + (size_t) m * rb, x, K, &y);
        if (fo) fwrite(&y, sizeof y, 1, fo); else printf("cpu row %d: %.4f\n", m, (double) y);
    }
    if (fo) fclose(fo);
    return 0;
}
