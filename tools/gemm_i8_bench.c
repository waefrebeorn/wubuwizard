/* gemm_i8_bench.c -- how long does the int8 tensor-core GEMM actually take, on the shape prefill uses?
 *
 * No CPU comparison in here on purpose. The CPU's competitor is in2_dot_q6k_f32 (a K-quant float dot per output), not an
 * integer loop, and timing it at this size would dominate the run. What this reports is the card's own cost and the
 * bandwidth it implies, measured with the panel staged once -- the per-call upload is skipped after the first call, so the
 * number is the kernel and not a memcpy.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>
#include "wubu_vk_nv2_compat.h"
#include "wubu_vk_gemm_i8.h"

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int is_cm(const char *n) { return strcmp(n, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0; }

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const int n_rows = argc > 1 ? atoi(argv[1]) : 12288;
    const int n_in = argc > 2 ? atoi(argv[2]) : 2048;
    const int nn = argc > 3 ? atoi(argv[3]) : 1650;

    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO }; ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &ai;
    VkInstance inst; vkCreateInstance(&ici, NULL, &inst);
    uint32_t npd = 0; vkEnumeratePhysicalDevices(inst, &npd, NULL);
    VkPhysicalDevice *pds = calloc(npd, sizeof(*pds)); vkEnumeratePhysicalDevices(inst, &npd, pds);
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < npd && !phys; ++i) {
        VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pds[i], &pp);
        if (pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        uint32_t ec = 0; if (vkEnumerateDeviceExtensionProperties(pds[i], NULL, &ec, NULL) != VK_SUCCESS || !ec) continue;
        VkExtensionProperties *ep = calloc(ec, sizeof(*ep)); vkEnumerateDeviceExtensionProperties(pds[i], NULL, &ec, ep);
        for (uint32_t k = 0; k < ec; ++k) if (is_cm(ep[k].extensionName)) phys = pds[i];
        free(ep);
        if (phys) printf("device: %s\n", pp.deviceName);
    }
    if (!phys) { printf("no device\n"); return 77; }
    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, NULL);
    VkQueueFamilyProperties *qf = calloc(nqf, sizeof(*qf)); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qf);
    uint32_t qfam = 0; for (uint32_t i = 0; i < nqf; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan12Features v12f = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES }; v12f.vulkanMemoryModel = VK_TRUE;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    cmf.cooperativeMatrix = VK_TRUE;
    /* NV cooperative matrix 2: workgroup scope, tensor addressing, block loads. All four were reported true by cm_probe on
     * this card; they are requested together because the kernel uses workgroup scope AND tensor layouts. */
    VkPhysicalDeviceCooperativeMatrix2FeaturesNV nv2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV };
    nv2.cooperativeMatrixWorkgroupScope = VK_TRUE;
    nv2.cooperativeMatrixTensorAddressing = VK_TRUE;
    nv2.cooperativeMatrixBlockLoads = VK_TRUE;
    nv2.cooperativeMatrixFlexibleDimensions = VK_TRUE;
    /* fp16 in a storage buffer needs both the 16-bit-storage feature and shaderFloat16; without them the fp16 pipeline
     * silently fails to create and the control experiment looks "unavailable" rather than broken. */
    VkPhysicalDevice16BitStorageFeatures fs16 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
    fs16.storageBuffer16BitAccess = VK_TRUE;
    fs16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceShaderFloat16Int8Features f16i8 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES };
    f16i8.shaderFloat16 = VK_TRUE;
    f16i8.pNext = &fs16;
    cmf.pNext = &nv2; nv2.pNext = &f16i8; v12f.pNext = &cmf;
    static const char *exts[2] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.pNext = &v12f; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2; dci.ppEnabledExtensionNames = exts;
    VkDevice dev; if (vkCreateDevice(phys, &dci, NULL, &dev) != VK_SUCCESS) { printf("device failed\n"); return 1; }
    VkQueue q; vkGetDeviceQueue(dev, qfam, 0, &q);

    if (!wubu_vk_gemm_i8_init(phys, dev, q, qfam, getenv("GEMM_SPV") ? getenv("GEMM_SPV") : "shaders/mul_mm_i8.spv", getenv("GEMM_KMAJOR") ? atoi(getenv("GEMM_KMAJOR")) : 0, getenv("GEMM_TM") ? atoi(getenv("GEMM_TM")) : 16, getenv("GEMM_TN") ? atoi(getenv("GEMM_TN")) : 16)) { printf("init failed\n"); return 1; }
    int8_t *w = malloc((size_t) n_rows * n_in), *x = malloc((size_t) nn * n_in);
    int32_t *o = malloc((size_t) nn * n_rows * 4);
    srand(7);
    for (size_t i = 0; i < (size_t) n_rows * n_in; ++i) w[i] = (int8_t) (rand() % 255 - 127);
    for (size_t i = 0; i < (size_t) nn * n_in; ++i) x[i] = (int8_t) (rand() % 255 - 127);

    if (getenv("GEMM_F16")) {
        /* The control experiment: identical geometry, fp16 A/B, fp32 accumulate. Values are ~1.0 (0x3C00 in fp16) with a
         * random low mantissa so nothing is a constant the compiler could shortcut; only time is being measured here. */
        uint16_t *w16 = malloc((size_t) n_rows * n_in * 2), *x16 = malloc((size_t) nn * n_in * 2);
        float *of = malloc((size_t) nn * n_rows * 4);
        for (size_t i = 0; i < (size_t) n_rows * n_in; ++i) w16[i] = (uint16_t) (0x3C00 | (rand() & 0x3FF));
        for (size_t i = 0; i < (size_t) nn * n_in; ++i) x16[i] = (uint16_t) (0x3C00 | (rand() & 0x3FF));
        if (!wubu_vk_gemm_f16_ready()) { printf("fp16 path unavailable\n"); return 1; }
        if (!wubu_vk_gemm_f16(w16, x16, n_rows, n_in, nn, of)) { printf("fp16 declined\n"); return 1; }
        double b2 = 1e9, s2 = 0; const int R2 = 5;
        for (int r = 0; r < R2; ++r) {
            double t0 = now();
            if (!wubu_vk_gemm_f16(w16, x16, n_rows, n_in, nn, of)) { printf("fp16 declined run %d\n", r); return 1; }
            double dt = now() - t0; s2 += dt; if (dt < b2) b2 = dt;
        }
        const double m2 = (double) n_rows * n_in * nn;
        printf("FP16 %d x %d x %d : med %.2f ms  best %.2f ms  (%.1f G MAC/s)\n", n_rows, n_in, nn, s2 / R2 * 1e3,
               b2 * 1e3, m2 / (s2 / R2) / 1e9);
        printf("per prefill token: %.3f ms  (%.1f us)\n", s2 / R2 * 1e3 / nn, s2 / R2 * 1e6 / nn);
        wubu_vk_gemm_i8_destroy(); vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL);
        return 0;
    }
    if (!wubu_vk_gemm_i8(w, x, n_rows, n_in, nn, o)) { printf("gemm declined\n"); return 1; }   /* stages the panel */
    double best = 1e9, sum = 0; const int R = 5;
    for (int r = 0; r < R; ++r) {
        double t0 = now();
        if (!wubu_vk_gemm_i8(w, x, n_rows, n_in, nn, o)) { printf("declined on run %d\n", r); return 1; }
        double dt = now() - t0;
        sum += dt; if (dt < best) best = dt;
    }
    const double macs = (double) n_rows * n_in * nn;
    printf("%d x %d x %d : med %.2f ms  best %.2f ms  (%.1f G int8 MAC/s, %.1f GB/s of panel)\n",
           n_rows, n_in, nn, sum / R * 1e3, best * 1e3, macs / (sum / R) / 1e9,
           (double) n_rows * n_in / (sum / R) / 1e9);
    printf("per prefill token: %.3f ms of this projection  (%.1f us)\n", sum / R * 1e3 / nn, sum / R * 1e6 / nn);

    /* CORRECTNESS, not just clock. This bench timed the kernel and checked nothing, which is the same shape of gate that let
     * a half-product walk pass 4327 checks in WuBuTiling. The accumulator is int32 and the arithmetic is exact, so a sample of
     * (row, tok) pairs can be recomputed on the CPU and compared bit-for-bit -- no tolerance is legitimate here. */
    int bad = 0, checked = 0;
    const int NV = 256;
    srand(11);
    for (int v = 0; v < NV; ++v) {
        const int r = rand() % n_rows, t = rand() % nn;
        int32_t ref = 0;
        for (int k = 0; k < n_in; ++k) ref += (int32_t) w[(size_t) r * n_in + k] * (int32_t) x[(size_t) t * n_in + k];
        const int32_t got = o[(size_t) t * n_rows + r];
        ++checked;
        if (got != ref) {
            if (bad < 4) printf("  MISMATCH r=%d t=%d got=%d ref=%d\n", r, t, got, ref);
            ++bad;
        }
    }
    printf("verify: %d/%d exact int32 %s\n", checked - bad, checked, bad ? "MISMATCH" : "MATCH");
    wubu_vk_gemm_i8_destroy(); vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL);
    return 0;
}
