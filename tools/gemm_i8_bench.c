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
    cmf.pNext = &nv2; v12f.pNext = &cmf;
    static const char *exts[2] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.pNext = &v12f; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2; dci.ppEnabledExtensionNames = exts;
    VkDevice dev; if (vkCreateDevice(phys, &dci, NULL, &dev) != VK_SUCCESS) { printf("device failed\n"); return 1; }
    VkQueue q; vkGetDeviceQueue(dev, qfam, 0, &q);

    if (!wubu_vk_gemm_i8_init(phys, dev, q, qfam, getenv("GEMM_SPV") ? getenv("GEMM_SPV") : "shaders/mul_mm_i8.spv", getenv("GEMM_KMAJOR") ? atoi(getenv("GEMM_KMAJOR")) : 0)) { printf("init failed\n"); return 1; }
    int8_t *w = malloc((size_t) n_rows * n_in), *x = malloc((size_t) nn * n_in);
    int32_t *o = malloc((size_t) nn * n_rows * 4);
    srand(7);
    for (size_t i = 0; i < (size_t) n_rows * n_in; ++i) w[i] = (int8_t) (rand() % 255 - 127);
    for (size_t i = 0; i < (size_t) nn * n_in; ++i) x[i] = (int8_t) (rand() % 255 - 127);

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
    wubu_vk_gemm_i8_destroy(); vkDestroyDevice(dev, NULL); vkDestroyInstance(inst, NULL);
    return 0;
}
