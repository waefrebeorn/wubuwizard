/* gemm_i8_test.c -- gate the int8 cooperative-matrix GEMM against an exact CPU int32 reference.
 *
 * The kernel claims acc[t][r] = sum_k q_w[r][k]*q_x[t][k] EXACTLY. That is a strong claim and it is testable without any
 * tolerance at all: int8 products summed in int32 cannot round, so the reference is a plain integer loop and the gate is
 * equality, not a relative error. If this passes, the only accuracy question left in the affine path is the activation
 * quantisation itself, which is a separate, priced decision.
 *
 * The harness creates its OWN device with VK_KHR_cooperative_matrix enabled and the Vulkan memory model, because the
 * module cannot enable a feature on a device that was created without it.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "wubu_vk_nv2_compat.h"
#include "wubu_vk_gemm_i8.h"

static int is_cm(const char *n) { return strcmp(n, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0; }

int main(int argc, char **argv) {
    const char *spv = argc > 1 ? argv[1] : "shaders/mul_mm_i8.spv";
    const int MIN = argc > 2 ? atoi(argv[2]) : 16;   /* tile floor: KHR 16, NV2-int8 256 tokens, NV2-fp16 256 */
    setvbuf(stdout, NULL, _IONBF, 0);
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &ai;
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { printf("instance failed\n"); return 1; }

    uint32_t npd = 0;
    vkEnumeratePhysicalDevices(inst, &npd, NULL);
    VkPhysicalDevice *pds = calloc(npd, sizeof(*pds));
    vkEnumeratePhysicalDevices(inst, &npd, pds);

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < npd && !phys; ++i) {
        VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pds[i], &pp);
        if (pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        uint32_t ec = 0;
        if (vkEnumerateDeviceExtensionProperties(pds[i], NULL, &ec, NULL) != VK_SUCCESS || !ec) continue;
        VkExtensionProperties *ep = calloc(ec, sizeof(*ep));
        vkEnumerateDeviceExtensionProperties(pds[i], NULL, &ec, ep);
        int have = 0;
        for (uint32_t k = 0; k < ec; ++k) if (is_cm(ep[k].extensionName)) have = 1;
        free(ep);
        if (!have) continue;
        VkPhysicalDeviceVulkan12Features v12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
        VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        v12.pNext = &cm; f2.pNext = &v12;
        vkGetPhysicalDeviceFeatures2(pds[i], &f2);
        if (cm.cooperativeMatrix && v12.vulkanMemoryModel) { phys = pds[i]; printf("device: %s\n", pp.deviceName); }
    }
    if (!phys) { printf("no cooperative-matrix device\n"); return 77; }

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, NULL);
    VkQueueFamilyProperties *qf = calloc(nqf, sizeof(*qf));
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qf);
    uint32_t qfam = 0;
    for (uint32_t i = 0; i < nqf; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceVulkan12Features v12f = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    v12f.vulkanMemoryModel = VK_TRUE;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    cmf.cooperativeMatrix = VK_TRUE;
    v12f.pNext = &cmf;
    static const char *exts[2] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.pNext = &v12f;
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2; dci.ppEnabledExtensionNames = exts;
    VkDevice dev;
    if (vkCreateDevice(phys, &dci, NULL, &dev) != VK_SUCCESS) { printf("device failed\n"); return 1; }
    VkQueue q; vkGetDeviceQueue(dev, qfam, 0, &q);

    if (!wubu_vk_gemm_i8_init(phys, dev, q, qfam, spv, MIN >= 64, MIN >= 256 ? 128 : (MIN >= 64 ? 64 : 16), MIN)) { printf("init failed\n"); return 1; }

    int fails = 0, total = 0;
    /* ragged rows and ragged tokens, at or above the kernel's tile floor */
    static const int c_khr[3][3] = { {512, 2048, 16}, {40, 2048, 16}, {512, 2048, 37} };
    static const int c_nv2[3][3] = { {512, 2048, 256}, {256, 2048, 256}, {512, 2048, 511} };
    const int (*cases)[3] = MIN >= 64 ? c_nv2 : c_khr;
    for (int ci = 0; ci < 3; ++ci) {
        const int n_rows = cases[ci][0], n_in = cases[ci][1], nn = cases[ci][2];
        int8_t *w = malloc((size_t) n_rows * n_in);
        int8_t *x = malloc((size_t) nn * n_in);
        int32_t *got = malloc((size_t) nn * n_rows * 4);
        int32_t *ref = malloc((size_t) nn * n_rows * 4);
        srand(1234 + ci);
        for (size_t i = 0; i < (size_t) n_rows * n_in; ++i) w[i] = (int8_t) (rand() % 255 - 127);
        for (size_t i = 0; i < (size_t) nn * n_in; ++i) x[i] = (int8_t) (rand() % 255 - 127);

        for (int t = 0; t < nn; ++t)
            for (int r = 0; r < n_rows; ++r) {
                int32_t a = 0;
                for (int k = 0; k < n_in; ++k) a += (int32_t) w[(size_t) r * n_in + k] * (int32_t) x[(size_t) t * n_in + k];
                ref[(size_t) t * n_rows + r] = a;
            }

        memset(got, 0xA5, (size_t) nn * n_rows * 4);
        if (!wubu_vk_gemm_i8(w, x, n_rows, n_in, nn, got)) { printf("gemm declined (%d x %d x %d)\n", n_rows, n_in, nn); fails++; total++; }
        else {
            long bad = 0; int32_t worst = 0;
            for (size_t i = 0; i < (size_t) nn * n_rows; ++i) {
                const int32_t d = got[i] - ref[i];
                if (d) { bad++; if (abs(d) > abs(worst)) worst = d; }
            }
            total++;
            if (bad) { fails++; printf("  MISMATCH %d x %d x %d : %ld/%d differ, worst %d\n", n_rows, n_in, nn, bad, nn * n_rows, worst); }
            else printf("  exact   %d x %d x %d : %d values bit-identical\n", n_rows, n_in, nn, nn * n_rows);
        }
        free(w); free(x); free(got); free(ref);
    }
    printf(fails ? "GEMM I8 GATE FAILED (%d/%d)\n" : "GEMM I8 GATE PASSED (%d/%d exact)\n", fails, total);
    wubu_vk_gemm_i8_destroy();
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return fails ? 1 : 0;
}
