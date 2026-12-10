/* test_gemm_prefill.c -- gate the fp16 cooperative-matrix GEMM as a batched-prefill
 * Q8_0 projection: panel = dequantized Q8_0 weights in fp16, activations fp32->fp16
 * K-major, vs exact CPU f32 reference (dequantized dot). Tolerance relRMS < 2e-3
 * (fp16 input rounding only; accumulation is fp32 in the kernel).
 * This is the Strata-style M>=256 weight-pass accumulation path for prefill. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vulkan/vulkan.h>
#include "wubu_vk_nv2_compat.h"
#include "wubu_vk_gemm_i8.h"

static int is_cm(const char *n) { return strcmp(n, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0; }

/* float -> half, round-to-nearest-even (standard bit algorithm) */
static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp >= 16) return (uint16_t)(sign | 0x7C00u);            /* inf/nan-ish clamp */
    if (exp < -24) return (uint16_t) sign;                        /* underflow to zero */
    if (exp < -14) {                                              /* subnormal half */
        mant |= 0x800000u;
        int shift = -14 - exp;
        uint32_t half = mant >> (13 + shift);
        uint32_t rem = mant & ((1u << (13 + shift)) - 1u);
        uint32_t halfway = 1u << (12 + shift);
        if (rem > halfway || (rem == halfway && (half & 1u))) half++;
        return (uint16_t)(sign | half);
    }
    uint32_t half = sign | ((uint32_t)(exp + 15) << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) half++;
    return (uint16_t) half;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO }; ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &ai;
    VkInstance inst; if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { printf("instance failed\n"); return 1; }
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
    if (!phys) { printf("no cooperative-matrix device\n"); return 77; }
    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, NULL);
    VkQueueFamilyProperties *qf = calloc(nqf, sizeof(*qf)); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qf);
    uint32_t qfam = 0; for (uint32_t i = 0; i < nqf; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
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
    if (!wubu_vk_gemm_i8_init(phys, dev, q, qfam, "shaders/mul_mm_i8_nv2.spv", 1, 0, 0)) { printf("init failed\n"); return 1; }
    if (!wubu_vk_gemm_f16_ready()) { printf("fp16 gemm unavailable\n"); return 77; }

    static const int cases[3][3] = { {3072, 2304, 256}, {6144, 2304, 300}, {256, 1024, 256} };
    int fails = 0;
    for (int ci = 0; ci < 3; ++ci) {
        const int n_rows = cases[ci][0], n_in = cases[ci][1], nn = cases[ci][2], nb = n_in / 32;
        /* Q8_0 weight panel: per (row,blk) fp16 scale + int8 qs */
        float *wsc = malloc((size_t) n_rows * nb * 4);
        int8_t *wqs = malloc((size_t) n_rows * n_in);
        float *x = malloc((size_t) nn * n_in * 4);
        srand(4242 + ci);
        for (size_t i = 0; i < (size_t) n_rows * nb; ++i) wsc[i] = 0.001f + 0.004f * (rand() / (float) RAND_MAX);
        for (size_t i = 0; i < (size_t) n_rows * n_in; ++i) wqs[i] = (int8_t) (rand() % 255 - 127);
        for (size_t i = 0; i < (size_t) nn * n_in; ++i) x[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f;
        /* fp16 panels */
        uint16_t *wp = malloc((size_t) n_rows * n_in * 2);
        uint16_t *xt = malloc((size_t) nn * n_in * 2);   /* K-major [k][t] */
        for (int r = 0; r < n_rows; ++r)
            for (int k = 0; k < n_in; ++k)
                wp[(size_t) r * n_in + k] = f32_to_f16(wqs[(size_t) r * n_in + k] * wsc[(size_t) r * nb + k / 32]);
        for (int t = 0; t < nn; ++t)
            for (int k = 0; k < n_in; ++k)
                xt[(size_t) k * nn + t] = f32_to_f16(x[(size_t) t * n_in + k]);
        float *got = malloc((size_t) nn * n_rows * 4);
        memset(got, 0, (size_t) nn * n_rows * 4);
        if (!wubu_vk_gemm_f16(wp, xt, n_rows, n_in, nn, got)) { printf("case %d: gemm_f16 declined\n", ci); fails++; continue; }
        double se = 0, sr = 0; double worst = 0;
        for (int t = 0; t < nn; ++t) {
            for (int r = 0; r < n_rows; ++r) {
                double ref = 0;
                const float *wr = x + (size_t) t * n_in;
                (void) wr;
                for (int b = 0; b < nb; ++b) {
                    double a = 0;
                    for (int k = 0; k < 32; ++k) a += (double) wqs[(size_t) r * n_in + b * 32 + k] * (double) x[(size_t) t * n_in + b * 32 + k];
                    ref += a * (double) wsc[(size_t) r * nb + b];
                }
                double g = got[(size_t) t * n_rows + r];
                double d = g - ref; se += d * d; sr += ref * ref;
                double rel = fabs(d) / (fabs(ref) + 1e-6); if (rel > worst) worst = rel;
            }
            if (ci == 0 && t >= 8) break;   /* full ref for case 0 sampled: rows x first 9 tokens each? keep full for all below */
        }
        double relrms = sqrt(se / (sr > 0 ? sr : 1.0));
        printf("case %d (%dx%dx%d): relRMS=%.3e worstRel=%.3e %s\n", ci, n_rows, n_in, nn, relrms, worst,
               relrms < 2e-3 ? "PASS" : "FAIL");
        if (relrms >= 2e-3) fails++;
        free(wsc); free(wqs); free(x); free(wp); free(xt); free(got);
    }
    printf("RESULT %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
