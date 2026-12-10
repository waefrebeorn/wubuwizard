/* vk_iq2_bench.c -- does the IQ2_XXS kernel read 66 bytes per 256 weights and still match double?
 *
 * The experts are 2.06 bits per weight and 1.26 GB of them are read per token, which is 63 ms on the CPU. The only way
 * the card wins there is by reading the packed blocks AS PACKED -- every expansion (f32 4x, int8 3.9x) turns a 5.7 ms
 * read into a 22-98 ms one and hands the win back.
 *
 * So this bench checks exactly two things:
 *   1. PARITY against float64, where the reference is the tree's OWN decoder (iq2_xxs_decode_int8 from
 *      src/dequant_iq2_xxs.c, which factorises a block into int8 weights, a per-32 integer scale and d/8) -- not a
 *      second interpretation of the format.
 *   2. BANDWIDTH at 66 bytes per block against the same card's 218.6 GB/s on Q8_0, to see what the decode costs.
 *
 * Activation is quantised per 32 exactly as the lane does it, so parity is on the same quantised bytes the card sees.
 */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

#define CK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { fprintf(stderr, "vk %s failed (%d) at line %d\n", #x, (int) _r, __LINE__); exit(2); } } while (0)

typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; } gbuf;

float wubu_iq_dot_q6_K_q8K(const void *a, const void *b, int n) {
    (void) a; (void) b; (void) n;
    return 0.0f;   /* never reached: the IQ2 benches do not touch Q6_K */
}

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static uint32_t mem_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    fprintf(stderr, "no memory type\n"); exit(2);
}

static gbuf buf_new(VkPhysicalDevice phys, VkDevice dev, VkDeviceSize bytes, VkBufferUsageFlags usage,
                    VkMemoryPropertyFlags props, int map) {
    gbuf b = { 0 };
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = bytes; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CK(vkCreateBuffer(dev, &bi, NULL, &b.buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = mem_type(phys, mr.memoryTypeBits, props);
    CK(vkAllocateMemory(dev, &ai, NULL, &b.mem));
    CK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    if (map) CK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
    return b;
}

static VkShaderModule load_shader(VkDevice dev, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t) n);
    if (fread(buf, 1, (size_t) n, f) != (size_t) n) { fprintf(stderr, "short read %s\n", path); exit(2); }
    fclose(f);
    VkShaderModuleCreateInfo si = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    si.codeSize = (size_t) n; si.pCode = (const uint32_t *) buf;
    VkShaderModule m; CK(vkCreateShaderModule(dev, &si, NULL, &m));
    free(buf);
    return m;
}

static uint32_t rng_state = 0x2545F491u;
static uint32_t rnd(void) { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
    if (exp == 0) bits = man ? sign | ((uint32_t) (127 - 15 + 1) << 23) | (man << 13) : sign;
    else if (exp == 0x1F) bits = sign | 0x7F800000u | (man << 13);
    else bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

/* the tree's decoder -- one owner, reused */
void iq2_xxs_decode_int8(const uint8_t *block, int8_t *w256, int8_t *isc8, float *dfac);

int main(int argc, char **argv) {
    const int N = (argc > 1) ? atoi(argv[1]) : 2304;
    const int K = (argc > 2) ? atoi(argv[2]) : 2304;
    const int REPS = (argc > 3) ? atoi(argv[3]) : 20;
    const int is_xs   = (argc > 4 && strcmp(argv[4], "xs") == 0);     /* 74 B, 512-entry grid, nibble scales */
    const int is_iq2s = (argc > 4 && strcmp(argv[4], "iq2s") == 0);   /* 82 B, 1024-entry grid, qh high bits */
    const int is_iq1s = (argc > 4 && strcmp(argv[4], "iq1s") == 0);
    /* VK_IQ2_EXPS=n exercises the GROUP entry: one launch for n experts of n_out rows each, rows laid out
     * consecutively, exactly as a layer-visit will present them. */
    const int gexp = getenv("VK_IQ2_EXPS") ? atoi(getenv("VK_IQ2_EXPS")) : 0;   /* 50 B, 2048-entry grid, delta instead of signs */
    const int BLK = is_iq1s ? 50 : (is_iq2s ? 82 : (is_xs ? 74 : 66));
    const size_t PBLK = is_iq1s ? 12u : (is_iq2s ? 20u : 16u);        /* payload words per 256-block */
    const int wdstride = is_xs ? 3 : 1;
    /* unit mode: every block is grid 0 / sign 0 / scale 0 with d = 1, i.e. every weight is exactly 1.0, so the answer
     * must be the sum of the quantised activation. It tests packing and group mapping without depending on any table. */
    const int unit = (argc > 5 && strcmp(argv[5], "unit") == 0);
    double sum_aq = 0.0;
    if (K % 256) { fprintf(stderr, "K must be a multiple of 256 for IQ2_XXS\n"); return 2; }
    const int nblk = K / 256;             /* 256-weight blocks */
    const int n32 = K / 32;               /* 32-weight groups, the activation/scale granularity */
    const size_t wpr = (size_t) nblk * PBLK;   /* payload words per row */

    uint8_t *blk = malloc((size_t) N * nblk * (size_t) BLK);   /* the bytes as they exist in the gguf */
    int32_t *pw  = malloc((size_t) N * wpr * sizeof(int32_t));
    /* XS needs three floats per block (d, scale bytes 0-3, scale bytes 4-7). Allocating one made every write land past
     * the end of the heap block, which is why the same kernel passed at N<=32 and produced unscaled integer sums above
     * it: the corruption hit whatever malloc had put next, including the activation and its scales. */
    float   *wd  = malloc((size_t) N * nblk * (size_t) wdstride * sizeof(float));
    int8_t  *a   = malloc((size_t) K);
    float   *as  = malloc((size_t) n32 * sizeof(float));
    /* The activation buffer is K/4 WORDS -- independent of the weight payload. The first version sized it from wpr
     * (the 64-byte-per-256-block payload, K/16 words) so only the first quarter of the activation was ever uploaded and
     * the kernel read past the end. Parity said rel 1.06 and the decode probe said the tables were perfect: the bug was
     * a buffer size, which is exactly the kind of thing a doubled reference does not catch. */
    const size_t awords = (size_t) K / 4;
    int32_t *pa  = calloc(awords, sizeof(int32_t));
    float   *x   = malloc((size_t) K * sizeof(float));
    float   *y   = malloc((size_t) N * sizeof(float));
    double  *ref = malloc((size_t) N * sizeof(double));
    float   *aq  = malloc((size_t) K * sizeof(float));   /* quantised activation as floats, for the XS double dot */

    /* weights: valid IQ2_XXS blocks -- a positive f16 scale and arbitrary qs bytes (every byte pattern is legal:
     * grid indices are 0..255 and the sign/scale byte only has to stay inside its bit fields) */
    for (size_t i = 0; i < (size_t) N * nblk; ++i) {
        uint8_t *b = blk + i * (size_t) BLK;
        uint16_t h = (uint16_t) (0x0C00u + (rnd() % 0x0800u));   /* small positive f16 */
        memcpy(b, &h, 2);
        if (unit) {
            h = 0x3C00;   /* 1.0 */
            memcpy(b, &h, 2);
            memset(b + 2, 0, (size_t) BLK - 2);
        } else {
            memcpy(b, &h, 2);
            for (int j = 2; j < BLK; ++j) b[j] = (uint8_t) (rnd() & 0xFF);
        }
    }
    for (int i = 0; i < K; ++i) x[i] = (float) ((int) (rnd() % 2000) - 1000) * 1e-3f;

    for (int b = 0; b < n32; ++b) {
        float amax = 1e-9f;
        for (int i = 0; i < 32; ++i) { float v = fabsf(x[b * 32 + i]); if (v > amax) amax = v; }
        float s = amax / 127.0f;
        as[b] = s;
        for (int i = 0; i < 32; ++i) {
            int v = (int) lrintf(x[b * 32 + i] / s);
            if (v > 127) v = 127; if (v < -127) v = -127;
            a[b * 32 + i] = (int8_t) v;
            aq[b * 32 + i] = (float) v * s;
            sum_aq += (double) (float) v * (double) s;
        }
    }
    for (int i = 0; i < K / 4; ++i) {
        const int8_t *s = a + i * 4;
        pa[i] = (int32_t) ((uint32_t) (uint8_t) s[0] | ((uint32_t) (uint8_t) s[1] << 8)
                           | ((uint32_t) (uint8_t) s[2] << 16) | ((uint32_t) (uint8_t) s[3] << 24));
    }

    /* pack: 64 qs bytes -> 16 words, f16 d -> f32 in its own array */
    for (int r = 0; r < N; ++r)
        for (int b = 0; b < nblk; ++b) {
            const uint8_t *src = blk + ((size_t) r * nblk + b) * (size_t) BLK;
            uint16_t h; memcpy(&h, src, 2);
            if (is_iq1s) {
                /* d apart; payload = qs (32 B) + qh (16 B) = 12 words. */
                wd[(size_t) r * nblk + b] = f16_to_f32(h);
                memcpy(pw + (size_t) r * wpr + (size_t) b * PBLK, src + 2, 48);
            } else if (is_iq2s) {
                /* d in its own array; payload = qs (64 B) + qh (8 B) + scales (8 B) = 20 words. */
                wd[(size_t) r * nblk + b] = f16_to_f32(h);
                memcpy(pw + (size_t) r * wpr + (size_t) b * PBLK, src + 2, 80);
            } else if (is_xs) {
                /* XS keeps 8 scale bytes per block beside d: pack them as float bits in slot [1]. */
                wd[((size_t) r * nblk + b) * 3] = f16_to_f32(h);
                for (int half = 0; half < 2; ++half) {          /* scales[8] needs TWO words, not one */
                    uint32_t sc = 0;
                    for (int k = 0; k < 4; ++k) sc |= (uint32_t) src[2 + 64 + half * 4 + k] << (8 * k);
                    float sf; memcpy(&sf, &sc, 4);
                    wd[((size_t) r * nblk + b) * 3 + 1 + half] = sf;
                }
            } else {
                wd[(size_t) r * nblk + b] = f16_to_f32(h);
            }
            if (!is_iq2s && !is_iq1s)   /* 20/12-word formats packed above; this 16-word form would overwrite blocks 1+ */
            for (int w = 0; w < 16; ++w)
                pw[(size_t) r * wpr + (size_t) b * 16 + w] = (int32_t) ((uint32_t) src[2 + w * 4]
                    | ((uint32_t) src[2 + w * 4 + 1] << 8) | ((uint32_t) src[2 + w * 4 + 2] << 16)
                    | ((uint32_t) src[2 + w * 4 + 3] << 24));
        }

    /* float64 reference over the same bytes, decoded by the tree's own function */
    void dequantize_iq2_xs_row(const uint8_t *data, float *output, long long n_elems);
    void dequantize_iq2_s_row(const uint8_t *data, float *output, long long n_elems);
    void dequantize_iq1_s_row(const uint8_t *data, float *output, long long n_elems);
    float *xw = malloc((size_t) K * sizeof(float));
    if (unit) for (int r = 0; r < N; ++r) ref[r] = sum_aq;
    for (int r = 0; r < N && !unit; ++r) {
        double acc = 0.0;
        if (is_iq1s) {
            dequantize_iq1_s_row(blk + (size_t) r * nblk * (size_t) BLK, xw, K);
            for (int i = 0; i < K; ++i) acc += (double) xw[i] * (double) aq[i];
            ref[r] = acc;
            continue;
        }
        if (is_iq2s) {
            dequantize_iq2_s_row(blk + (size_t) r * nblk * (size_t) BLK, xw, K);
            for (int i = 0; i < K; ++i) acc += (double) xw[i] * (double) aq[i];
            ref[r] = acc;
            continue;
        }
        if (is_xs) {
            /* the row dequantiser is the owner: dequantise to f32, then dot in double over the quantised activation */
            dequantize_iq2_xs_row(blk + (size_t) r * nblk * (size_t) BLK, xw, K);
            for (int i = 0; i < K; ++i) acc += (double) xw[i] * (double) aq[i];
            ref[r] = acc;
            continue;
        }
        for (int b = 0; b < nblk; ++b) {
            int8_t w256[256]; int8_t isc8[8]; float dfac = 0.0f;
            iq2_xxs_decode_int8(blk + ((size_t) r * nblk + b) * 66, w256, isc8, &dfac);
            for (int g = 0; g < 8; ++g) {
                long long s = 0;
                /* Block b owns ELEMENTS b*256 .. b*256+255 -- not b*32. The first reference stepped 32 elements per
                 * 256-weight block, so it compared the card against a different row of the activation for 7 of every 8
                 * groups and reported rel 1.4 as if the shader were wrong. */
                for (int j = 0; j < 32; ++j)
                    s += (long long) w256[g * 32 + j] * (long long) a[(size_t) b * 256 + g * 32 + j];
                acc += (double) dfac * (double) isc8[g] * (double) as[b * 8 + g] * (double) s;
            }
        }
        ref[r] = acc;
    }

    if (getenv("VK_IQ2_DUMP")) {                     /* one block + the quantised activation, for offline diffing */
        FILE *f = fopen(getenv("VK_IQ2_DUMP"), "wb");
        if (f) {
            fwrite(blk, 1, (size_t) BLK * (size_t) nblk, f);   /* the whole row: multi-block cases need every block */
            fwrite(a, 1, (size_t) K, f);
            fwrite(pw, 4, wpr, f);                   /* the packed payload, so a host-side packing bug is visible */
            for (int i = 0; i < n32; ++i) fwrite(&as[i], 4, 1, f);
            fclose(f);
        }
    }

    if (!is_iq2s && !is_iq1s && !is_xs)   /* the simulator below decodes IQ2_XXS alone; the other formats have no simulator */
    {
        extern const uint64_t *iq2xxs_grid_probe(void);
        extern const uint8_t *ksigns_iq2xs_probe(void);
        const uint64_t *G = iq2xxs_grid_probe();
        const uint8_t *K2 = ksigns_iq2xs_probe();
        for (int r = 0; r < N; ++r) {
            double sim = 0.0;
            for (int b = 0; b < nblk; ++b) {
                const uint8_t *bs = blk + ((size_t) r * nblk + b) * 66;
                uint16_t h; memcpy(&h, bs, 2);
                const float d = f16_to_f32(h);
                for (int ib = 0; ib < 8; ++ib) {
                    uint32_t aux0, aux1;
                    memcpy(&aux0, bs + 2 + 8 * ib, 4);
                    memcpy(&aux1, bs + 2 + 8 * ib + 4, 4);
                    const float db = d * (0.5f + (float) (aux1 >> 28)) * 0.25f;
                    long long ssum = 0;
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gi = (aux0 >> (8 * l)) & 0xFFu;
                        const uint32_t sc = (aux1 >> (7 * l)) & 0x7Fu;
                        const uint64_t g = G[gi];
                        const uint8_t sg = K2[sc];
                        for (int j = 0; j < 8; ++j) {
                            int wv = (int) ((g >> (8 * j)) & 0xFFu);
                            if ((sg >> j) & 1u) wv = -wv;
                            ssum += (long long) wv * (long long) a[(size_t) b * 256 + ib * 32 + l * 8 + j];
                        }
                    }
                    if (b == 0 && ib == 0) {
                        const uint8_t *bx = blk + (size_t) r * 66;
                        uint32_t a0, a1; memcpy(&a0, bx + 2, 4); memcpy(&a1, bx + 6, 4);
                        printf("C row %d aux0lo=%u aux1lo=%u sc=%u dot=%lld\n", r, a0 & 0xFFu, a1 & 0x7Fu,
                               a1 >> 28, ssum);
                    }
                    sim += (double) db * (double) as[b * 8 + ib] * (double) ssum;
                }
            }
            if (r < 3) printf("ROW %d  ref=%.6f  sim=%.6f  d=%.3e\n", r, ref[r], sim, fabs(sim - ref[r]));
        }
    }

    /* ---- Vulkan ---- */
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "wubu vk iq2 lane"; app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t ndev = 0; CK(vkEnumeratePhysicalDevices(inst, &ndev, NULL));
    VkPhysicalDevice *devs = malloc(ndev * sizeof(*devs));
    CK(vkEnumeratePhysicalDevices(inst, &ndev, devs));
    VkPhysicalDevice phys = VK_NULL_HANDLE; uint32_t qfam = 0; char devname[256] = "";
    for (uint32_t d = 0; d < ndev && !phys; ++d) {
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(devs[d], &pr);
        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nq, NULL);
        VkQueueFamilyProperties *qf = malloc(nq * sizeof(*qf));
        vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nq, qf);
        for (uint32_t i = 0; i < nq; ++i)
            if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                phys = devs[d]; qfam = i; snprintf(devname, sizeof devname, "%s", pr.deviceName); break;
            }
        free(qf);
    }
    if (!phys) { fprintf(stderr, "no discrete compute device\n"); return 2; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev; CK(vkCreateDevice(phys, &dci, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qfam, 0, &q);

    const VkDeviceSize wbytes = (VkDeviceSize) N * wpr * 4, dbytes = (VkDeviceSize) N * nblk * (VkDeviceSize) (wdstride * 4);
    gbuf dW  = buf_new(phys, dev, wbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    gbuf dWd = buf_new(phys, dev, dbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    gbuf sW  = buf_new(phys, dev, wbytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1);
    gbuf sWd = buf_new(phys, dev, dbytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1);
    gbuf dA  = buf_new(phys, dev, (VkDeviceSize) awords * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1);
    gbuf dAs = buf_new(phys, dev, (VkDeviceSize) n32 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1);
    gbuf dY  = buf_new(phys, dev, (VkDeviceSize) N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1);
    memcpy(dA.map, pa, awords * 4);
    memcpy(dAs.map, as, (size_t) n32 * 4);
    memcpy(sW.map, pw, (size_t) wbytes);
    memcpy(sWd.map, wd, (size_t) dbytes);

    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    pci.queueFamilyIndex = qfam; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool; CK(vkCreateCommandPool(dev, &pci, NULL, &pool));
    VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbi.commandPool = pool; cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount = 1;
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cbi, &cb));
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence; CK(vkCreateFence(dev, &fci, NULL, &fence));
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

    CK(vkBeginCommandBuffer(cb, &bi));
    VkBufferCopy c1 = { 0, 0, wbytes }, c2 = { 0, 0, dbytes };
    vkCmdCopyBuffer(cb, sW.buf, dW.buf, 1, &c1);
    vkCmdCopyBuffer(cb, sWd.buf, dWd.buf, 1, &c2);
    CK(vkEndCommandBuffer(cb));
    double t00 = now_s();
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    CK(vkQueueSubmit(q, 1, &si, fence));
    CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    CK(vkResetFences(dev, 1, &fence));
    double upload_s = now_s() - t00;

    gbuf dExpo = {0};
    if (gexp > 0) {
        dExpo = buf_new(phys, dev, (VkDeviceSize) gexp * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1);
        uint32_t *eo = dExpo.map;
        for (int e = 0; e < gexp; ++e) eo[e] = (uint32_t) ((size_t) e * (size_t) (N / gexp));
    }
    const int nbnd = gexp > 0 ? 6 : 5;

    VkDescriptorSetLayoutBinding bnd[6];
    memset(bnd, 0, sizeof bnd);
    for (int i = 0; i < nbnd; ++i) { bnd[i].binding = (uint32_t) i; bnd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bnd[i].descriptorCount = 1; bnd[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dli.bindingCount = nbnd; dli.pBindings = bnd;
    VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dsl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, gexp > 0 ? 12u : 8u };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));
    const char *defspv = gexp > 0
        ? (is_iq1s ? "shaders/iq1s_group.spv" : is_iq2s ? "shaders/iq2s_group.spv" : (is_xs ? "shaders/iq2xs_group.spv" : "shaders/iq2_group.spv"))
        : (is_iq1s ? "shaders/iq1s_gemm.spv" : is_iq2s ? "shaders/iq2s_gemm.spv" : (is_xs ? "shaders/iq2xs_gemm.spv" : "shaders/iq2_gemm.spv"));
    VkShaderModule sh = load_shader(dev, getenv("VK_IQ2_SPV") ? getenv("VK_IQ2_SPV") : defspv);
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = pl;
    VkPipeline pipe; CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &pipe));
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (uint32_t) nbnd };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dp));
    VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsa.descriptorPool = dp; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &dsl;
    VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dsa, &ds));
    VkDescriptorBufferInfo dbi[6] = {
        { dW.buf, 0, VK_WHOLE_SIZE }, { dWd.buf, 0, VK_WHOLE_SIZE }, { dA.buf, 0, VK_WHOLE_SIZE },
        { dAs.buf, 0, VK_WHOLE_SIZE }, { dY.buf, 0, VK_WHOLE_SIZE }, { dExpo.buf, 0, VK_WHOLE_SIZE }
    };
    VkWriteDescriptorSet wr[6];
    memset(wr, 0, sizeof wr);
    for (int i = 0; i < nbnd; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].dstSet = ds; wr[i].dstBinding = (uint32_t) i;
        wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(dev, nbnd, wr, 0, NULL);

    struct { uint32_t n_rows, nblk, n_exps; } pc = { 0, (uint32_t) nblk, 0 };
    const uint32_t rows_per_wg = 8;
    uint32_t groups;
    if (gexp > 0) {
        if (N % gexp) { fprintf(stderr, "VK_IQ2_EXPS=%d does not divide N=%d\n", gexp, N); return 2; }
        const uint32_t n_out = (uint32_t) (N / gexp);
        pc.n_rows = n_out; pc.n_exps = (uint32_t) gexp;
        groups = (uint32_t) (gexp * ((n_out + rows_per_wg - 1) / rows_per_wg));
    } else {
        pc.n_rows = (uint32_t) N;
        groups = (uint32_t) ((N + rows_per_wg - 1) / rows_per_wg);
    }

    for (int rep = -1; rep < REPS; ++rep) {
        CK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, gexp > 0 ? 12u : 8u, &pc);
        vkCmdDispatch(cb, groups, 1, 1);
        CK(vkEndCommandBuffer(cb));
        CK(vkQueueSubmit(q, 1, &si, fence));
        CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        CK(vkResetFences(dev, 1, &fence));
        if (rep == -1) t00 = now_s();
    }
    double total_s = now_s() - t00;
    memcpy(y, dY.map, (size_t) N * sizeof(float));

    for (int r = 0; r < (N < 3 ? N : 3); ++r) printf("Y %d = %.6f  ref %d = %.6f\n", r, (double) y[r], r, ref[r]);
    if (unit) printf("sum_aq = %.6f  (K=%d, n32=%d, nblk=%d)\n", sum_aq, K, n32, nblk);
    double worst = 0.0, peak = 0.0;
    for (int r = 0; r < N; ++r) {
        double d = fabs((double) y[r] - ref[r]);
        if (d > worst) worst = d;
        if (fabs(ref[r]) > peak) peak = fabs(ref[r]);
    }
    const double worst_rel = worst / (peak > 1e-12 ? peak : 1.0);
    const double per = total_s / (double) REPS;
    const double packed_bytes = (double) N * nblk * (double) BLK;   /* what the model actually stores */
    printf("DEVICE %s\n", devname);
    printf("SHAPE  %d x %d  %s blocks %d  reps %d\n", N, K, is_iq1s ? "iq1_s" : is_iq2s ? "iq2_s" : (is_xs ? "iq2_xs" : "iq2_xxs"), nblk, REPS);
    printf("PARITY max|d|=%.3e  worst rel=%.3e  (vs float64, reference = iq2_xxs_decode_int8)\n", worst, worst_rel);
    printf("UPLOAD %.3f ms  %.2f GB/s\n", upload_s * 1e3, (double) (wbytes + dbytes) / upload_s / 1e9);
    printf("DISPATCH %.3f ms  packed-read %.2f GB/s  %.2f GMAC/s\n", per * 1e3, packed_bytes / per / 1e9,
           (double) N * (double) K / per / 1e9);
    printf("RESULT %s\n", worst_rel < 1e-5 ? "PASS" : "FAIL");
    return worst_rel < 1e-5 ? 0 : 1;
}
