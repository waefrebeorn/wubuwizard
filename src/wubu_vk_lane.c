/* wubu_vk_lane.c -- Vulkan compute lane for Q8_0 projections, with VRAM residency. See wubu_vk_lane.h.
 *
 * One owner of the card for this engine. Everything here is measured by tools/vk_q8_bench.c and tools/vk_lane_test.c:
 *   - upload once per tensor through a staging buffer (DMA), then resident in device-local memory keyed by tensor id;
 *   - per call only the activation and the result cross the bus, both in persistently mapped host-visible memory;
 *   - int8 weights packed four per word and never expanded to f32 on the device.
 *
 * The arithmetic is sum_b (dw[b] * da[b] * dot(w_b, a_b)) with f32 accumulation, i.e. the q8_0 x q8_0 shape ggml
 * uses, which is what the engine's shipping CPU lane computes too -- so the two are parity partners.
 */
#include "wubu_vk_lane.h"

#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define VK_LANE_MAX_ROWS  (320 * 1024)   /* the LM head is 201024 rows */
#define VK_LANE_MAX_IN    (16 * 1024)
#define VK_LANE_CACHE     512            /* distinct tensors held resident */
#define VK_LANE_ROWS_WG   8              /* must match ROWS_PER_WG in q8_gemm.comp */

static double vk_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

/* f16 -> f32 without pulling in another module: Q8_0 block scales are the only f16 in this path. */
static float vk_f16(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {                                  /* subnormal f16 -> normal f32 */
            int e = -1;
            do { ++e; man <<= 1; } while ((man & 0x400u) == 0);
            man &= 0x3FFu;
            bits = sign | ((uint32_t) (127 - 15 - e) << 23) | (man << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

/* The tree's IQ4_XS decoder, reused rather than re-derived. Weak so this module still links into harnesses that do not
 * carry gguf_reader.c; a build without it simply declines type 23. */
extern void dequantize_iq4_xs_row(const unsigned char *data, float *output, long long n_elems) __attribute__((weak));

typedef struct {
    int64_t id;
    int n_rows, n_in, nblk, ty;
    VkBuffer w, ws;
    VkDeviceMemory wm, wsm;
    VkDescriptorSet ds;
} entry;

static struct {
    int state;                 /* 0 = untried, 1 = ready, -1 = unavailable */
    VkInstance inst; VkPhysicalDevice phys; VkDevice dev; VkQueue q;
    VkCommandPool pool; VkCommandBuffer cb; VkFence fence;
    VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe;
    VkDescriptorPool dp;
    VkBuffer act, acts, out;
    VkDeviceMemory actm, actsm, outm;
    int32_t *act_map; float *acts_map; float *out_map;
    entry cache[VK_LANE_CACHE];
    int cache_n;
    long dispatches, hits, uploads;
    double upload_s, dispatch_s;
    char devname[256];
} L;

static int vk_fail(const char *what, VkResult r) {
    fprintf(stderr, "wubu_vk_lane: %s failed (%d)\n", what, (int) r);
    return 0;
}

static uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(L.phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    return UINT32_MAX;
}

static int buf_make(VkDeviceSize bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, int map,
                    VkBuffer *buf, VkDeviceMemory *mem, void **mapped) {
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = bytes; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(L.dev, &bi, NULL, buf) != VK_SUCCESS) return vk_fail("vkCreateBuffer", -1);
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(L.dev, *buf, &mr);
    uint32_t mt = mem_type(mr.memoryTypeBits, props);
    if (mt == UINT32_MAX) return vk_fail("memory type", -1);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = mt;
    if (vkAllocateMemory(L.dev, &ai, NULL, mem) != VK_SUCCESS) return vk_fail("vkAllocateMemory", -1);
    if (vkBindBufferMemory(L.dev, *buf, *mem, 0) != VK_SUCCESS) return vk_fail("vkBindBufferMemory", -1);
    if (map && vkMapMemory(L.dev, *mem, 0, VK_WHOLE_SIZE, 0, mapped) != VK_SUCCESS) return vk_fail("vkMapMemory", -1);
    return 1;
}

static VkShaderModule load_spv(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "wubu_vk_lane: cannot open %s\n", path); return VK_NULL_HANDLE; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc((size_t) n);
    if (!code || fread(code, 1, (size_t) n, f) != (size_t) n) { fclose(f); free(code); return VK_NULL_HANDLE; }
    fclose(f);
    VkShaderModuleCreateInfo ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    ci.codeSize = (size_t) n; ci.pCode = code;
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(L.dev, &ci, NULL, &m) != VK_SUCCESS) fprintf(stderr, "wubu_vk_lane: bad SPIR-V %s\n", path);
    free(code);
    return m;
}

static void write_set(VkDescriptorSet ds, VkBuffer w, VkBuffer ws) {
    VkDescriptorBufferInfo dbi[5] = {
        { w, 0, VK_WHOLE_SIZE }, { ws, 0, VK_WHOLE_SIZE },
        { L.act, 0, VK_WHOLE_SIZE }, { L.acts, 0, VK_WHOLE_SIZE }, { L.out, 0, VK_WHOLE_SIZE }
    };
    VkWriteDescriptorSet wr[5];
    memset(wr, 0, sizeof wr);
    for (int i = 0; i < 5; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds; wr[i].dstBinding = (uint32_t) i; wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(L.dev, 5, wr, 0, NULL);
}

int wubu_vk_ready(void) {
    if (L.state) return L.state == 1;
    L.state = -1;

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "wubu vk lane"; app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, NULL, &L.inst) != VK_SUCCESS) { fprintf(stderr, "wubu_vk_lane: no Vulkan instance\n"); return 0; }

    uint32_t ndev = 0;
    if (vkEnumeratePhysicalDevices(L.inst, &ndev, NULL) != VK_SUCCESS || !ndev) return 0;
    VkPhysicalDevice *devs = malloc(ndev * sizeof(*devs));
    vkEnumeratePhysicalDevices(L.inst, &ndev, devs);

    uint32_t qfam = 0;
    int have_idp = 0;
    for (uint32_t d = 0; d < ndev && !L.phys; ++d) {
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(devs[d], &pr);
        if (pr.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) continue;
        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nq, NULL);
        VkQueueFamilyProperties *qf = malloc(nq * sizeof(*qf));
        vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nq, qf);
        for (uint32_t i = 0; i < nq; ++i)
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; L.phys = devs[d]; break; }
        free(qf);
        if (L.phys) {
            snprintf(L.devname, sizeof L.devname, "%s", pr.deviceName);
            VkPhysicalDeviceShaderIntegerDotProductFeatures idp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES };
            VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
            f2.pNext = &idp; vkGetPhysicalDeviceFeatures2(L.phys, &f2);
            have_idp = idp.shaderIntegerDotProduct;
        }
    }
    free(devs);
    if (!L.phys) { fprintf(stderr, "wubu_vk_lane: no discrete compute device\n"); return 0; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(L.phys, &dci, NULL, &L.dev) != VK_SUCCESS) return vk_fail("vkCreateDevice", -1);
    vkGetDeviceQueue(L.dev, qfam, 0, &L.q);

    if (!buf_make((VkDeviceSize) VK_LANE_MAX_IN * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &L.act, &L.actm, (void **) &L.act_map)) return 0;
    if (!buf_make((VkDeviceSize) (VK_LANE_MAX_IN / 32) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &L.acts, &L.actsm, (void **) &L.acts_map)) return 0;
    if (!buf_make((VkDeviceSize) VK_LANE_MAX_ROWS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &L.out, &L.outm, (void **) &L.out_map)) return 0;

    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    pci.queueFamilyIndex = qfam; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(L.dev, &pci, NULL, &L.pool) != VK_SUCCESS) return vk_fail("vkCreateCommandPool", -1);
    VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbi.commandPool = L.pool; cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(L.dev, &cbi, &L.cb) != VK_SUCCESS) return vk_fail("allocate cmd buffer", -1);
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(L.dev, &fci, NULL, &L.fence) != VK_SUCCESS) return vk_fail("vkCreateFence", -1);

    VkDescriptorSetLayoutBinding bnd[5];
    memset(bnd, 0, sizeof bnd);
    for (int i = 0; i < 5; ++i) {
        bnd[i].binding = (uint32_t) i; bnd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bnd[i].descriptorCount = 1; bnd[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dli.bindingCount = 5; dli.pBindings = bnd;
    if (vkCreateDescriptorSetLayout(L.dev, &dli, NULL, &L.dsl) != VK_SUCCESS) return vk_fail("descriptor set layout", -1);

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 8 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &L.dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, &L.pl) != VK_SUCCESS) return vk_fail("pipeline layout", -1);

    const char *spv = getenv("WUBU_VK_SPV");
    VkShaderModule sh = load_spv(spv && spv[0] ? spv : "shaders/q8_gemm.spv");
    if (sh == VK_NULL_HANDLE) return 0;
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = L.pl;
    if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &L.pipe) != VK_SUCCESS) return vk_fail("pipeline", -1);
    vkDestroyShaderModule(L.dev, sh, NULL);

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 * VK_LANE_CACHE };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = VK_LANE_CACHE; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &L.dp) != VK_SUCCESS) return vk_fail("descriptor pool", -1);

    (void) have_idp;
    L.state = 1;
    return 1;
}

static entry *cache_get(int64_t id) {
    for (int i = 0; i < L.cache_n; ++i) if (L.cache[i].id == id) return &L.cache[i];
    return NULL;
}

/* Pack one Q8_0 tensor and hand it to the card once. This is the whole DMA budget for a tensor's lifetime. */
static entry *cache_upload(int64_t id, const void *rows, int ty, int n_rows, int n_in, int nblk) {
    if (L.cache_n >= VK_LANE_CACHE) return NULL;
    const size_t wpr = (size_t) nblk * 8;                 /* words per row */
    const size_t wbytes = (size_t) n_rows * wpr * 4;
    const size_t sbytes = (size_t) n_rows * (size_t) nblk * 4;

    int32_t *pw = malloc(wbytes);
    float *ps = malloc(sbytes);
    VkBuffer sw = VK_NULL_HANDLE, sws = VK_NULL_HANDLE;
    VkDeviceMemory swm = VK_NULL_HANDLE, swsm = VK_NULL_HANDLE;
    void *swm_map = NULL, *swsm_map = NULL;
    entry *e = NULL;
    if (!pw || !ps) goto done;
    if (ty == 23) {
        /* IQ4_XS: 256 weights per 136-byte block. Dequantise once to f32 with the tree's own decoder, then re-quantise
         * to the 32-element int8 blocks this kernel reads. The second quantisation is far finer (8.5 bpw against 4.25),
         * so the error it adds is small next to the IQ4_XS error already in the model -- and it is measured against the
         * engine's own logits gate, not asserted. */
        if (!dequantize_iq4_xs_row) goto done;
        float *tmp = malloc((size_t) n_in * sizeof(float));
        if (!tmp) goto done;
        {
            const unsigned char *base = rows;
            const int rb23 = (n_in / 256) * 136;
            for (int r = 0; r < n_rows; ++r) {
                dequantize_iq4_xs_row(base + (size_t) r * (size_t) rb23, tmp, (long long) n_in);
                int32_t *dstw = pw + (size_t) r * wpr;
                float *dstsc = ps + (size_t) r * (size_t) nblk;
                for (int b = 0; b < nblk; ++b) {
                    const float *t32 = tmp + (size_t) b * 32;
                    float amax = 1e-9f;
                    for (int i = 0; i < 32; ++i) { float v = fabsf(t32[i]); if (v > amax) amax = v; }
                    const float sc = amax / 127.0f;
                    dstsc[b] = sc;
                    const float inv = 127.0f / amax;
                    for (int w = 0; w < 8; ++w) {
                        int32_t word = 0;
                        for (int k = 0; k < 4; ++k) {
                            int v = (int) lrintf(t32[w * 4 + k] * inv);
                            if (v > 127) v = 127;
                            if (v < -127) v = -127;
                            word |= (int32_t) ((uint32_t) (uint8_t) (int8_t) v << (8 * k));
                        }
                        dstw[(size_t) b * 8 + (size_t) w] = word;
                    }
                }
            }
        }
        free(tmp);
    } else {
        const unsigned char *base = rows;
        const int rb = (n_in / 32) * 34;                  /* bytes per row of Q8_0 blocks */
        /* Packing is byte-identical to the engine's block layout but must not cost a byte loop: the first version
         * assembled each 4-byte word from four int8 loads and paid ~1.5 s for the 85 dense tensors (476 MB), which
         * landed inside the kv phase timer on the first token. A Q8_0 block is [f16][32 int8], i.e. exactly eight
         * 32-bit words after the scale, so the payload is eight dword copies and the scale is one f16 widening. */
        for (int r = 0; r < n_rows; ++r) {
            const unsigned char *row = base + (size_t) r * (size_t) rb;
            int32_t *dstw = pw + (size_t) r * wpr;
            float *dstsc = ps + (size_t) r * (size_t) nblk;
            for (int b = 0; b < nblk; ++b) {
                const unsigned char *blk = row + (size_t) b * 34;
                uint16_t h; memcpy(&h, blk, 2);
                dstsc[b] = vk_f16(h);
                memcpy(dstw + (size_t) b * 8, blk + 2, 32);
            }
        }
    }
    if (!buf_make((VkDeviceSize) wbytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1, &sw, &swm, &swm_map)) goto done;
    if (!buf_make((VkDeviceSize) sbytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1, &sws, &swsm, &swsm_map)) goto done;
    memcpy(swm_map, pw, wbytes);
    memcpy(swsm_map, ps, sbytes);

    e = &L.cache[L.cache_n];
    memset(e, 0, sizeof *e);
    e->id = id; e->ty = ty; e->n_rows = n_rows; e->n_in = n_in; e->nblk = nblk;
    if (!buf_make((VkDeviceSize) wbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &e->w, &e->wm, NULL)) { e = NULL; goto done; }
    if (!buf_make((VkDeviceSize) sbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &e->ws, &e->wsm, NULL)) { e = NULL; goto done; }

    VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsa.descriptorPool = L.dp; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &L.dsl;
    if (vkAllocateDescriptorSets(L.dev, &dsa, &e->ds) != VK_SUCCESS) { e = NULL; goto done; }
    write_set(e->ds, e->w, e->ws);

    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(L.cb, &bi);
    VkBufferCopy c1 = { 0, 0, (VkDeviceSize) wbytes };
    vkCmdCopyBuffer(L.cb, sw, e->w, 1, &c1);
    VkBufferCopy c2 = { 0, 0, (VkDeviceSize) sbytes };
    vkCmdCopyBuffer(L.cb, sws, e->ws, 1, &c2);
    vkEndCommandBuffer(L.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &L.cb;
    double t0 = vk_now();
    if (vkQueueSubmit(L.q, 1, &si, L.fence) != VK_SUCCESS) { e = NULL; goto done; }
    vkWaitForFences(L.dev, 1, &L.fence, VK_TRUE, UINT64_MAX);
    vkResetFences(L.dev, 1, &L.fence);
    L.upload_s += vk_now() - t0;
    L.uploads++;
    L.cache_n++;

done:
    if (sw) { vkDestroyBuffer(L.dev, sw, NULL); vkFreeMemory(L.dev, swm, NULL); }
    if (sws) { vkDestroyBuffer(L.dev, sws, NULL); vkFreeMemory(L.dev, swsm, NULL); }
    free(pw); free(ps);
    return e;
}

int wubu_vk_matvec(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in, const float *x, float *y) {
    if (!wubu_vk_ready()) return 0;
    /* Two independent opt-ins, because the two call sites have opposite economics: the head is ONE 201024-row dispatch
     * where the card wins 3.9x, the layer projections are 203 small dispatches where it loses. A single flag forced
     * both, and the loss swamped the win (measured 4.32 tok/s against 8.00). */
    if (!getenv("IN2_VK") && !getenv("IN2_VK_HEAD")) return 0;
    if (n_rows <= 0 || n_rows > VK_LANE_MAX_ROWS || n_in <= 0 || n_in > VK_LANE_MAX_IN || (n_in % 32)) return 0;
    if (ty != 8 && ty != 23) return 0;

    const int nblk = n_in / 32;
    entry *e = cache_get(tensor_id);
    if (!e) {
        e = cache_upload(tensor_id, rows, ty, n_rows, n_in, nblk);
        if (!e) return 0;
    } else {
        L.hits++;
        if (e->n_rows != n_rows || e->n_in != n_in || e->ty != ty) return 0;   /* same id, different shape: refuse */
    }

    /* activation -> q8_0 blocks, in place in the mapped buffer */
    {
        const size_t wpr = (size_t) nblk * 8;
        for (int b = 0; b < nblk; ++b) {
            float amax = 1e-9f;
            for (int i = 0; i < 32; ++i) { float v = fabsf(x[b * 32 + i]); if (v > amax) amax = v; }
            const float s = amax / 127.0f;
            const float inv = 127.0f / amax;      /* one division per block, multiplies inside: 2304 divides a call
                                                   * became 72, which matters because this runs 203 times a token */
            L.acts_map[b] = s;
            for (int w = 0; w < 8; ++w) {
                int32_t word = 0;
                for (int k = 0; k < 4; ++k) {
                    float q = x[b * 32 + w * 4 + k] * inv;
                    int v = (int) lrintf(q);
                    if (v > 127) v = 127;
                    if (v < -127) v = -127;
                    word |= (int32_t) ((uint32_t) (uint8_t) (int8_t) v << (8 * k));
                }
                L.act_map[(size_t) b * 8 + (size_t) w] = word;
            }
        }
        (void) wpr;
    }

    struct { uint32_t n_rows, nblk; } pc = { (uint32_t) n_rows, (uint32_t) nblk };
    const uint32_t groups = (uint32_t) ((n_rows + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG);

    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(L.cb, &bi);
    vkCmdBindPipeline(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pipe);
    vkCmdBindDescriptorSets(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &e->ds, 0, NULL);
    vkCmdPushConstants(L.cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, &pc);
    vkCmdDispatch(L.cb, groups, 1, 1);
    vkEndCommandBuffer(L.cb);

    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &L.cb;
    double t0 = vk_now();
    if (vkQueueSubmit(L.q, 1, &si, L.fence) != VK_SUCCESS) return 0;
    if (vkWaitForFences(L.dev, 1, &L.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    vkResetFences(L.dev, 1, &L.fence);
    L.dispatch_s += vk_now() - t0;
    L.dispatches++;

    memcpy(y, L.out_map, (size_t) n_rows * sizeof(float));
    return 1;
}

int wubu_vk_q8_matvec(int64_t tensor_id, const void *rows, int n_rows, int n_in, const float *x, float *y) {
    return wubu_vk_matvec(tensor_id, rows, 8, n_rows, n_in, x, y);
}

void wubu_vk_stats(long *dispatches, long *resident_hits, long *uploads, double *upload_s, double *dispatch_s) {
    if (dispatches) *dispatches = L.dispatches;
    if (resident_hits) *resident_hits = L.hits;
    if (uploads) *uploads = L.uploads;
    if (upload_s) *upload_s = L.upload_s;
    if (dispatch_s) *dispatch_s = L.dispatch_s;
}

void wubu_vk_shutdown(void) {
    if (L.state != 1) { L.state = 0; return; }
    vkDeviceWaitIdle(L.dev);
    for (int i = 0; i < L.cache_n; ++i) {
        if (L.cache[i].w) { vkDestroyBuffer(L.dev, L.cache[i].w, NULL); vkFreeMemory(L.dev, L.cache[i].wm, NULL); }
        if (L.cache[i].ws) { vkDestroyBuffer(L.dev, L.cache[i].ws, NULL); vkFreeMemory(L.dev, L.cache[i].wsm, NULL); }
    }
    L.cache_n = 0;
    if (L.act) { vkDestroyBuffer(L.dev, L.act, NULL); vkFreeMemory(L.dev, L.actm, NULL); }
    if (L.acts) { vkDestroyBuffer(L.dev, L.acts, NULL); vkFreeMemory(L.dev, L.actsm, NULL); }
    if (L.out) { vkDestroyBuffer(L.dev, L.out, NULL); vkFreeMemory(L.dev, L.outm, NULL); }
    vkDestroyDescriptorPool(L.dev, L.dp, NULL);
    vkDestroyPipeline(L.dev, L.pipe, NULL);
    vkDestroyPipelineLayout(L.dev, L.pl, NULL);
    vkDestroyDescriptorSetLayout(L.dev, L.dsl, NULL);
    vkDestroyFence(L.dev, L.fence, NULL);
    vkDestroyCommandPool(L.dev, L.pool, NULL);
    vkDestroyDevice(L.dev, NULL);
    vkDestroyInstance(L.inst, NULL);
    memset(&L, 0, sizeof L);
}
