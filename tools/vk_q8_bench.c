/* vk_q8_bench.c -- the Vulkan compute lane for Q8_0-shaped weights, measured against double.
 *
 * WHAT THIS IS FOR. The engine's card lane was measured at 2.96 tok/s against the CPU's 7.91, and the cause is not
 * the card: the CUDA path issues one blocking host->device copy per call, a cudaDeviceSynchronize per call, and
 * dequantises every weight to f32 in VRAM (4x the bytes) before each use. A 384 GB/s card fed that way measures
 * 0.5 GB/s. This harness isolates the three fixes the ledger owes:
 *
 *   VRAM RESIDENCY  the weights are uploaded ONCE and stay in device-local memory; every dispatch reads them from
 *                   there. Nothing is re-uploaded per call, so the only per-call traffic is the activation (K floats)
 *                   and the result (N floats).
 *   DMA             the upload path is a host-visible staging buffer + vkCmdCopyBuffer to device-local memory, timed
 *                   on its own, so the transfer rate is a measured number rather than an assumption. The activation
 *                   is written straight into a persistently mapped host-visible buffer -- no copy command, no wait.
 *   REGISTER PACKING + TILING  int8 weights packed 4-per-word and consumed with dp4a (dotPacked4x8EXT), four output
 *                   rows per invocation in registers, one activation word feeding four dp4a ops (see q8_gemm.comp).
 *
 * The parity partner is a double-precision reference computed from the SAME quantised bytes the card consumes, so a
 * mismatch means the plumbing is wrong, not that quantisation moved. Usage: vk_q8_bench [n_rows] [n_in] [reps]
 */
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

#define CK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "VULKAN FAIL %s -> %d at line %d\n", #x, (int) _r, __LINE__); exit(2); } } while (0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

static uint32_t mem_type(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    fprintf(stderr, "no memory type for bits=0x%x want=0x%x\n", bits, (unsigned) want);
    exit(2);
}

typedef struct { VkBuffer buf; VkDeviceMemory mem; void *map; } gbuf;

static gbuf buf_new(VkPhysicalDevice phys, VkDevice dev, VkDeviceSize bytes, VkBufferUsageFlags usage,
                    VkMemoryPropertyFlags props, int map_it) {
    gbuf b = {0};
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = bytes; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    CK(vkCreateBuffer(dev, &bi, NULL, &b.buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = mem_type(phys, mr.memoryTypeBits, props);
    CK(vkAllocateMemory(dev, &ai, NULL, &b.mem));
    CK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    if (map_it) CK(vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
    return b;
}

static VkShaderModule load_shader(VkDevice dev, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s (build it with glslangValidator)\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc((size_t) n);
    if (fread(code, 1, (size_t) n, f) != (size_t) n) { fprintf(stderr, "short read %s\n", path); exit(2); }
    fclose(f);
    VkShaderModuleCreateInfo ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    ci.codeSize = (size_t) n; ci.pCode = code;
    VkShaderModule m; CK(vkCreateShaderModule(dev, &ci, NULL, &m));
    free(code);
    return m;
}

/* --- the data: a Q8_0-shaped matrix and activation, built once so both sides see identical bytes --------------- */
static uint32_t rng_state = 0x12345678u;
static uint32_t rnd(void) { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

int main(int argc, char **argv) {
    const int N = (argc > 1) ? atoi(argv[1]) : 2304;      /* output rows */
    const int K = (argc > 2) ? atoi(argv[2]) : 2304;      /* reduction depth */
    const int REPS = (argc > 3) ? atoi(argv[3]) : 20;
    const int nblk = K / 32;
    const size_t words_per_row = (size_t) nblk * 8;
    if (K % 32) { fprintf(stderr, "K must be a multiple of 32\n"); return 2; }

    int8_t  *w  = malloc((size_t) N * K);
    float   *ws = malloc((size_t) N * nblk * sizeof(float));
    int8_t  *a  = malloc((size_t) K);
    float   *as = malloc((size_t) nblk * sizeof(float));
    float   *x  = malloc((size_t) K * sizeof(float));
    float   *y  = malloc((size_t) N * sizeof(float));
    float   *ref = malloc((size_t) N * sizeof(float));

    /* deterministic weights + per-block scales, in the range Q8_0 actually carries */
    for (size_t i = 0; i < (size_t) N * K; ++i) w[i] = (int8_t) ((int) (rnd() % 255) - 127);
    for (size_t i = 0; i < (size_t) N * nblk; ++i) ws[i] = (float) (rnd() % 1000) * 1e-4f + 1e-4f;
    for (int i = 0; i < K; ++i) x[i] = (float) ((int) (rnd() % 2000) - 1000) * 1e-3f;

    /* activation quantisation: per 32-element block, q8_0 shape (amax/127) */
    for (int b = 0; b < nblk; ++b) {
        float amax = 1e-9f;
        for (int i = 0; i < 32; ++i) { float v = fabsf(x[b * 32 + i]); if (v > amax) amax = v; }
        float s = amax / 127.0f;
        as[b] = s;
        for (int i = 0; i < 32; ++i) {
            float q = x[b * 32 + i] / s;
            int v = (int) lrintf(q);
            if (v > 127) v = 127; if (v < -127) v = -127;
            a[b * 32 + i] = (int8_t) v;
        }
    }

    /* double reference over the exact bytes the card will read */
    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        for (int b = 0; b < nblk; ++b) {
            long long s = 0;
            for (int i = 0; i < 32; ++i) s += (long long) w[(size_t) r * K + b * 32 + i] * (long long) a[b * 32 + i];
            acc += (double) ws[(size_t) r * nblk + b] * (double) as[b] * (double) s;
        }
        ref[r] = (float) acc;
    }

    /* pack int8 -> int32 words, four bytes per word, same order on both sides */
    int32_t *pw = calloc((size_t) N * words_per_row, sizeof(int32_t));
    int32_t *pa = calloc(words_per_row, sizeof(int32_t));
    for (int r = 0; r < N; ++r)
        for (size_t i = 0; i < (size_t) K / 4; ++i) {
            const int8_t *s = w + (size_t) r * K + i * 4;
            pw[(size_t) r * words_per_row + i] = (int32_t) ((uint32_t) (uint8_t) s[0]
                | ((uint32_t) (uint8_t) s[1] << 8) | ((uint32_t) (uint8_t) s[2] << 16) | ((uint32_t) (uint8_t) s[3] << 24));
        }
    for (size_t i = 0; i < (size_t) K / 4; ++i) {
        const int8_t *s = a + i * 4;
        pa[i] = (int32_t) ((uint32_t) (uint8_t) s[0] | ((uint32_t) (uint8_t) s[1] << 8)
            | ((uint32_t) (uint8_t) s[2] << 16) | ((uint32_t) (uint8_t) s[3] << 24));
    }

    /* ---- Vulkan ---- */
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "wubu vk q8 lane"; app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    VkInstance inst; CK(vkCreateInstance(&ici, NULL, &inst));

    uint32_t ndev = 0; CK(vkEnumeratePhysicalDevices(inst, &ndev, NULL));
    if (!ndev) { fprintf(stderr, "no Vulkan device\n"); return 2; }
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

    VkPhysicalDeviceShaderIntegerDotProductFeatures idp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES };
    VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    f2.pNext = &idp;
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    if (!idp.shaderIntegerDotProduct) { fprintf(stderr, "%s has no shaderIntegerDotProduct\n", devname); return 2; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci; dci.pNext = &idp;
    VkDevice dev; CK(vkCreateDevice(phys, &dci, NULL, &dev));
    VkQueue q; vkGetDeviceQueue(dev, qfam, 0, &q);

    /* weights: uploaded once, then resident. scales: resident. activation/results: host-visible, mapped. */
    gbuf dW = buf_new(phys, dev, (VkDeviceSize) N * words_per_row * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    gbuf dWs = buf_new(phys, dev, (VkDeviceSize) N * nblk * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    gbuf sW = buf_new(phys, dev, (VkDeviceSize) N * words_per_row * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1);
    gbuf sWs = buf_new(phys, dev, (VkDeviceSize) N * nblk * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1);
    gbuf dA = buf_new(phys, dev, (VkDeviceSize) words_per_row * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1);
    gbuf dAs = buf_new(phys, dev, (VkDeviceSize) nblk * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1);
    gbuf dY = buf_new(phys, dev, (VkDeviceSize) N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1);

    memcpy(dA.map, pa, (size_t) words_per_row * 4);
    memcpy(dAs.map, as, (size_t) nblk * 4);
    memcpy(sW.map, pw, (size_t) N * words_per_row * 4);   /* row-major: measured faster than a transposed panel */
    memcpy(sWs.map, ws, (size_t) N * nblk * 4);

    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    pci.queueFamilyIndex = qfam; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool pool; CK(vkCreateCommandPool(dev, &pci, NULL, &pool));
    VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbi.commandPool = pool; cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount = 1;
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cbi, &cb));
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VkFence fence; CK(vkCreateFence(dev, &fci, NULL, &fence));

    /* --- DMA: staging -> device-local, timed. This is the only time the weights cross the bus. --- */
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cb, &bi));
    VkBufferCopy c1 = { 0, 0, (VkDeviceSize) N * words_per_row * 4 };
    vkCmdCopyBuffer(cb, sW.buf, dW.buf, 1, &c1);
    VkBufferCopy c2 = { 0, 0, (VkDeviceSize) N * nblk * 4 };
    vkCmdCopyBuffer(cb, sWs.buf, dWs.buf, 1, &c2);
    CK(vkEndCommandBuffer(cb));
    double t0 = now_s();
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    CK(vkQueueSubmit(q, 1, &si, fence));
    CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    CK(vkResetFences(dev, 1, &fence));
    double upload_s = now_s() - t0;
    double upload_bytes = (double) N * words_per_row * 4 + (double) N * nblk * 4;

    /* --- pipeline --- */
    VkDescriptorSetLayoutBinding bnd[5];
    memset(bnd, 0, sizeof bnd);
    for (int i = 0; i < 5; ++i) { bnd[i].binding = (uint32_t) i; bnd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bnd[i].descriptorCount = 1; bnd[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dli.bindingCount = 5; dli.pBindings = bnd;
    VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dsl));

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 8 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));

    VkShaderModule sh = load_shader(dev, getenv("VK_Q8_SPV") ? getenv("VK_Q8_SPV") : "shaders/q8_gemm.spv");
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = pl;
    VkPipeline pipe; CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, &pipe));

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dp));
    VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsa.descriptorPool = dp; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &dsl;
    VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dsa, &ds));

    VkDescriptorBufferInfo dbi[5] = {
        { dW.buf, 0, VK_WHOLE_SIZE }, { dWs.buf, 0, VK_WHOLE_SIZE }, { dA.buf, 0, VK_WHOLE_SIZE },
        { dAs.buf, 0, VK_WHOLE_SIZE }, { dY.buf, 0, VK_WHOLE_SIZE }
    };
    VkWriteDescriptorSet wr[5];
    memset(wr, 0, sizeof wr);
    for (int i = 0; i < 5; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].dstSet = ds; wr[i].dstBinding = (uint32_t) i;
        wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(dev, 5, wr, 0, NULL);

    struct { uint32_t n_rows, nblk; } pc = { (uint32_t) N, (uint32_t) nblk };
    const uint32_t rows_per_wg = (uint32_t) (getenv("VK_Q8_ROWS") ? atoi(getenv("VK_Q8_ROWS")) : 8);
    const uint32_t groups = (uint32_t) ((N + rows_per_wg - 1) / rows_per_wg);

    /* one warm-up dispatch, then the timed loop: nothing is re-uploaded, this is pure device-resident work */
    for (int rep = -1; rep < REPS; ++rep) {
        CK(vkBeginCommandBuffer(cb, &bi));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, &pc);
        vkCmdDispatch(cb, groups, 1, 1);
        CK(vkEndCommandBuffer(cb));
        if (rep == -1) { t0 = now_s(); }
        CK(vkQueueSubmit(q, 1, &si, fence));
        CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
        CK(vkResetFences(dev, 1, &fence));
        if (rep == -1) t0 = now_s();   /* discard the first (cold) dispatch from the average */
    }
    double total_s = now_s() - t0;

    memcpy(y, dY.map, (size_t) N * sizeof(float));

    /* Relative to the peak magnitude of the result vector, not element by element: a GEMV over signed weights
     * cancels, so a near-zero element has an enormous per-element relative error for an error budget that is
     * constant in absolute terms. Peak-relative is the honest number. */
    double worst = 0.0, peak = 0.0;
    for (int r = 0; r < N; ++r) {
        double d = fabs((double) y[r] - (double) ref[r]);
        if (d > worst) worst = d;
        if (fabs((double) ref[r]) > peak) peak = fabs((double) ref[r]);
    }
    double worst_rel = worst / (peak > 1e-12 ? peak : 1.0);

    const double per_dispatch = total_s / (double) REPS;
    const double weight_bytes = (double) N * words_per_row * 4 + (double) N * nblk * 4;
    const double macs = (double) N * (double) K;
    printf("DEVICE %s\n", devname);
    printf("SHAPE  %d x %d  blocks %d  reps %d\n", N, K, nblk, REPS);
    printf("PARITY max|d|=%.3e  worst rel=%.3e  (vs float64 over the same quantised bytes)\n", worst, worst_rel);
    printf("UPLOAD %.3f ms  %.2f GB/s  (%.1f MB once, then resident)\n", upload_s * 1e3, upload_bytes / upload_s / 1e9, upload_bytes / 1e6);
    printf("DISPATCH %.3f ms  weight-read %.2f GB/s  %.2f GMAC/s\n", per_dispatch * 1e3, weight_bytes / per_dispatch / 1e9, macs / per_dispatch / 1e9);
    printf("RESULT %s\n", worst_rel < 1e-5 ? "PASS" : "FAIL");
    return worst_rel < 1e-5 ? 0 : 1;
}
