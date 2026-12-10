/* bench_gemm_nv2.c -- TOPS comparison: plain i8 nv2 vs fp16 nv2 coopmat2 GEMM (lane helpers). */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <vulkan/vulkan.h>
#include "wubu_vk_nv2_compat.h"
#include "wubu_vk_gemm_i8.h"

static int is_cm(const char *n) { return strcmp(n, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0; }
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO }; ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &ai;
    VkInstance inst; if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) return 1;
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
    if (!phys) { printf("no coopmat device\n"); return 77; }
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
    nv2.cooperativeMatrixWorkgroupScope = VK_TRUE; nv2.cooperativeMatrixTensorAddressing = VK_TRUE;
    nv2.cooperativeMatrixBlockLoads = VK_TRUE; nv2.cooperativeMatrixFlexibleDimensions = VK_TRUE;
    VkPhysicalDevice16BitStorageFeatures fs16 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES };
    fs16.storageBuffer16BitAccess = VK_TRUE; fs16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceShaderFloat16Int8Features f16i8 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES };
    f16i8.shaderFloat16 = VK_TRUE; f16i8.pNext = &fs16;
    cmf.pNext = &nv2; nv2.pNext = &f16i8; v12f.pNext = &cmf;
    static const char *exts[2] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.pNext = &v12f; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2; dci.ppEnabledExtensionNames = exts;
    VkDevice dev; if (vkCreateDevice(phys, &dci, NULL, &dev) != VK_SUCCESS) { printf("device failed\n"); return 1; }
    VkQueue q; vkGetDeviceQueue(dev, qfam, 0, &q);
    if (!wubu_vk_gemm_i8_init(phys, dev, q, qfam, "shaders/mul_mm_i8_nv2.spv", 1, 0, 0)) { printf("init failed\n"); return 1; }

    const int R = 3072, K = 2304, N = 256;
    double flops = 2.0 * R * K * N;
    int8_t *wq = malloc((size_t)R * K), *xq = malloc((size_t)K * N);
    int32_t *yo = malloc((size_t)N * R * 4);
    uint16_t *wf = malloc((size_t)R * K * 2), *xf = malloc((size_t)K * N * 2);
    float *yf = malloc((size_t)N * R * 4);
    memset(wq, 3, (size_t)R * K); memset(xq, 2, (size_t)K * N);
    for (size_t i = 0; i < (size_t)R * K; ++i) wf[i] = 0x3c00;
    for (size_t i = 0; i < (size_t)K * N; ++i) xf[i] = 0x3c00;
    if (wubu_vk_gemm_i8_ready()) {
        wubu_vk_gemm_i8(wq, xq, R, K, N, yo);
        double t0 = now_s();
        for (int it = 0; it < 30; ++it) wubu_vk_gemm_i8(wq, xq, R, K, N, yo);
        double dt = now_s() - t0;
        printf("plain i8 nv2: %.3f ms/call  %.2f TOPS\n", dt / 30 * 1e3, flops / (dt / 30) * 1e-12);
    } else printf("plain i8 nv2: not ready\n");
    if (wubu_vk_gemm_f16_ready()) {
        wubu_vk_gemm_f16(wf, xf, R, K, N, yf);
        double t0 = now_s();
        for (int it = 0; it < 30; ++it) wubu_vk_gemm_f16(wf, xf, R, K, N, yf);
        double dt = now_s() - t0;
        printf("fp16 nv2:     %.3f ms/call  %.2f TFLOPS\n", dt / 30 * 1e3, flops / (dt / 30) * 1e-12);
    } else printf("fp16 nv2: not ready\n");
    return 0;
}
