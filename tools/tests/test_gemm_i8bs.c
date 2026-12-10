/* test_gemm_i8bs.c -- gate mul_mm_i8bs_nv2: block-scaled INT8 coopmat2 GEMM.
 * w int8 + per-(row,blk) scales, x quantized per-(tok,blk) int8 K-major,
 * vs exact double reference of the same dequantized dot. relRMS < 1e-3
 * (int32 partials are exact; only float accumulation rounds). */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <vulkan/vulkan.h>
#include "wubu_vk_nv2_compat.h"

static int is_cm(const char *n) { return strcmp(n, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0; }
static VkDevice dev; static VkPhysicalDevice phys; static uint32_t qfam; static VkQueue queue;

static VkBuffer mkbuf(size_t bytes, void **map_out) {
    VkBuffer b; VkDeviceMemory m;
    VkBufferCreateInfo ci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    ci.size = bytes; ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev, &ci, NULL, &b) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t mt = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((mr.memoryTypeBits >> i & 1u) && (mp.memoryTypes[i].propertyFlags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { mt = i; break; }
    if (mt == UINT32_MAX) return VK_NULL_HANDLE;
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = mt;
    if (vkAllocateMemory(dev, &ai, NULL, &m) != VK_SUCCESS) return VK_NULL_HANDLE;
    vkBindBufferMemory(dev, b, m, 0);
    if (map_out) vkMapMemory(dev, m, 0, bytes, 0, map_out);
    return b;
}

static int run_case(int n_rows, int n_in, int nn) {
    const int nb = n_in / 32;
    srand(777 + n_rows + n_in + nn);
    float *wsc = malloc((size_t)n_rows * nb * 4);
    int8_t *wqs = malloc((size_t)n_rows * n_in);
    float *x = malloc((size_t)nn * n_in * 4);
    int8_t *xt = malloc((size_t)nn * n_in);            /* K-major [k*nn+t] */
    float *sxc = malloc((size_t)nn * nb * 4);
    for (size_t i = 0; i < (size_t)n_rows * nb; ++i) wsc[i] = 0.001f + 0.004f * (rand() / (float)RAND_MAX);
    for (size_t i = 0; i < (size_t)n_rows * n_in; ++i) wqs[i] = (int8_t)(rand() % 255 - 127);
    for (size_t i = 0; i < (size_t)nn * n_in; ++i) x[i] = (rand() / (float)RAND_MAX - 0.5f) * 4.0f;
    for (int t = 0; t < nn; ++t) {
        for (int b = 0; b < nb; ++b) {
            float mx = 0;
            for (int k = 0; k < 32; ++k) { float a = fabsf(x[(size_t)t * n_in + b * 32 + k]); if (a > mx) mx = a; }
            float s = mx / 127.0f; if (s == 0) s = 1.0f;
            sxc[(size_t)t * nb + b] = s;
            for (int k = 0; k < 32; ++k) {
                int v = (int)roundf(x[(size_t)t * n_in + b * 32 + k] / s);
                if (v > 127) v = 127; if (v < -127) v = -127;
                xt[(size_t)(b * 32 + k) * nn + t] = (int8_t)v;
            }
        }
    }
    void *mw, *mx, *my, *msw, *msx;
    VkBuffer bw = mkbuf((size_t)n_rows * n_in, &mw);
    VkBuffer bx = mkbuf((size_t)nn * n_in, &mx);
    VkBuffer by = mkbuf((size_t)nn * n_rows * 4, &my);
    VkBuffer bsw = mkbuf((size_t)n_rows * nb * 4, &msw);
    VkBuffer bsx = mkbuf((size_t)nn * nb * 4, &msx);
    memcpy(mw, wqs, (size_t)n_rows * n_in);
    memcpy(mx, xt, (size_t)nn * n_in);
    memcpy(msw, wsc, (size_t)n_rows * nb * 4);
    memcpy(msx, sxc, (size_t)nn * nb * 4);
    memset(my, 0, (size_t)nn * n_rows * 4);

    FILE *f = fopen("shaders/mul_mm_i8bs_nv2.spv", "rb");
    if (!f) { printf("spv missing\n"); return 1; }
    fseek(f, 0, SEEK_END); long spn = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *spv = malloc(spn); if (fread(spv, 1, spn, f) != (size_t)spn) return 1; fclose(f);
    VkShaderModuleCreateInfo sci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    sci.codeSize = spn; sci.pCode = spv;
    VkShaderModule sm; vkCreateShaderModule(dev, &sci, NULL, &sm);

    VkDescriptorSetLayoutBinding db[5];
    for (int i = 0; i < 5; ++i) { db[i] = (VkDescriptorSetLayoutBinding){ .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT }; }
    VkDescriptorSetLayoutCreateInfo dci2 = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dci2.bindingCount = 5; dci2.pBindings = db;
    VkDescriptorSetLayout dsl; vkCreateDescriptorSetLayout(dev, &dci2, NULL, &dsl);
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plci.setLayoutCount = 1; plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 12 };
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl; vkCreatePipelineLayout(dev, &plci, NULL, &pl);
    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpci.layout = pl;
    cpci.stage = (VkPipelineShaderStageCreateInfo){ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", NULL };
    VkPipeline pipe; VkResult pr = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
    if (pr != VK_SUCCESS) { printf("pipeline failed %d\n", (int)pr); return 1; }

    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpci.maxSets = 1; dpci.poolSizeCount = 1;
    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 };
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dp; vkCreateDescriptorPool(dev, &dpci, NULL, &dp);
    VkDescriptorSet ds; vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dp, 1, &dsl }, &ds);
    VkBuffer bufs[5] = { bw, bx, by, bsw, bsx };
    VkDescriptorBufferInfo dbi[5];
    for (int i = 0; i < 5; ++i) { dbi[i].buffer = bufs[i]; dbi[i].offset = 0; dbi[i].range = VK_WHOLE_SIZE; }
    VkWriteDescriptorSet wds[5];
    for (int i = 0; i < 5; ++i) wds[i] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbi[i], NULL };
    vkUpdateDescriptorSets(dev, 5, wds, 0, NULL);

    VkCommandPoolCreateInfo kpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    kpci.queueFamilyIndex = qfam;
    VkCommandPool kp; vkCreateCommandPool(dev, &kpci, NULL, &kp);
    VkCommandBuffer cb; vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, kp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 }, &cb);
    vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO });
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    uint32_t pcv[3] = { (uint32_t)n_rows, (uint32_t)n_in, (uint32_t)nn };
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pcv);
    vkCmdDispatch(cb, (uint32_t)((n_rows + 127) / 128), (uint32_t)((nn + 255) / 256), 1);
    vkEndCommandBuffer(cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO }; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    float *got = my;

    double se = 0, sr = 0, worst = 0;
    for (int t = 0; t < nn; ++t) {
        for (int r = 0; r < n_rows; ++r) {
            double ref = 0;
            for (int b = 0; b < nb; ++b) {
                double a = 0;
                for (int k = 0; k < 32; ++k)
                    a += (double)wqs[(size_t)r * n_in + b * 32 + k] * (double)xt[(size_t)(b * 32 + k) * nn + t];
                ref += a * (double)wsc[(size_t)r * nb + b] * (double)sxc[(size_t)t * nb + b];
            }
            double g = got[(size_t)t * n_rows + r];
            double d = g - ref; se += d * d; sr += ref * ref;
            double rel = fabs(d) / (fabs(ref) + 1e-6); if (rel > worst) worst = rel;
            if (t == 0 && r == 0) printf("  [0,0] got=%.6f ref=%.6f\n", g, ref);
        }
    }
    double relrms = sqrt(se / (sr > 0 ? sr : 1.0));
    printf("case (%dx%dx%d): relRMS=%.3e worstRel=%.3e %s\n", n_rows, n_in, nn, relrms, worst, relrms < 1e-3 ? "PASS" : "FAIL");
    {   /* throughput: 30 reps of the same dispatch */
        struct { uint32_t a, b, c; } dummy = { 0, 0, 0 }; (void)dummy;
        struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int it = 0; it < 30; ++it) {
            vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
        double flops = 2.0 * (double)n_rows * n_in * nn;
        printf("  bench: %.3f ms/dispatch  %.2f TOPS\n", dt / 30 * 1e3, flops / (dt / 30) * 1e-12);
    }
    int ok = relrms < 1e-3;
    free(wsc); free(wqs); free(x); free(xt); free(sxc); free(spv);
    return ok ? 0 : 1;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO }; ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &ai;
    VkInstance inst; if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { printf("instance failed\n"); return 1; }
    uint32_t npd = 0; vkEnumeratePhysicalDevices(inst, &npd, NULL);
    VkPhysicalDevice *pds = calloc(npd, sizeof(*pds)); vkEnumeratePhysicalDevices(inst, &npd, pds);
    phys = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < npd && !phys; ++i) {
        VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pds[i], &pp);
        if (pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        uint32_t ec = 0; if (vkEnumerateDeviceExtensionProperties(pds[i], NULL, &ec, NULL) != VK_SUCCESS || !ec) continue;
        VkExtensionProperties *ep = calloc(ec, sizeof(*ep)); vkEnumerateDeviceExtensionProperties(pds[i], NULL, &ec, ep);
        for (uint32_t k = 0; k < ec; ++k) if (is_cm(ep[k].extensionName)) phys = pds[i];
        free(ep);
        if (phys) printf("device: %s\n", pp.deviceName);
    }
    if (!phys) { printf("no cooperative-matrix device\n"); return 77; }
    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, NULL);
    VkQueueFamilyProperties *qf = calloc(nqf, sizeof(*qf)); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qf);
    uint32_t qf2 = 0; for (uint32_t i = 0; i < nqf; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf2 = i; break; }
    qfam = qf2;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan12Features v12f = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    v12f.vulkanMemoryModel = VK_TRUE;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    cmf.cooperativeMatrix = VK_TRUE;
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV nv2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV };
    nv2.cooperativeMatrixWorkgroupScope = VK_TRUE;
    nv2.cooperativeMatrixTensorAddressing = VK_TRUE;
    nv2.cooperativeMatrixBlockLoads = VK_TRUE;
    nv2.cooperativeMatrixFlexibleDimensions = VK_TRUE;
    VkPhysicalDevice16BitStorageFeatures fs16 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
    fs16.storageBuffer16BitAccess = VK_TRUE; fs16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceShaderFloat16Int8Features f16i8 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES };
    f16i8.shaderFloat16 = VK_TRUE; f16i8.pNext = &fs16;
    cmf.pNext = &nv2; nv2.pNext = &f16i8; v12f.pNext = &cmf;
    static const char *exts[2] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.pNext = &v12f; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2; dci.ppEnabledExtensionNames = exts;
    if (vkCreateDevice(phys, &dci, NULL, &dev) != VK_SUCCESS) { printf("device failed\n"); return 1; }
    vkGetDeviceQueue(dev, qfam, 0, &queue);
    int fails = 0;
    fails += run_case(3072, 2304, 256);
    fails += run_case(256, 1024, 256);
    fails += run_case(6144, 2304, 300);
    printf("RESULT %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
