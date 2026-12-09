/* bench_sdot.c -- packed int8 dot (OpSDot) vs float FMA dot throughput.
 * Usage: bench_sdot <spv> <label> <rows> <K> <iters> */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

static VkDevice dev; static VkPhysicalDevice phys; static uint32_t qfam; static VkQueue queue;
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static VkBuffer mkbuf(size_t bytes, void **map_out) {
    VkBuffer b; VkDeviceMemory m;
    VkBufferCreateInfo ci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    ci.size = bytes; ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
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

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    if (argc < 6) { printf("usage: %s spv label rows K iters\n", argv[0]); return 1; }
    const char *spvpath = argv[1], *label = argv[2];
    const int R = atoi(argv[3]), K = atoi(argv[4]), ITERS = atoi(argv[5]);
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO }; ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &ai;
    VkInstance inst; if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) return 1;
    uint32_t npd = 0; vkEnumeratePhysicalDevices(inst, &npd, NULL);
    VkPhysicalDevice *pds = calloc(npd, sizeof(*pds)); vkEnumeratePhysicalDevices(inst, &npd, pds);
    phys = pds[0];
    for (uint32_t i = 0; i < npd; ++i) { VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pds[i], &pp); if (pp.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) { phys = pds[i]; break; } }
    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, NULL);
    VkQueueFamilyProperties *qf = calloc(nqf, sizeof(*qf)); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qf);
    qfam = 0; for (uint32_t i = 0; i < nqf; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR idf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR };
    idf.shaderIntegerDotProduct = VK_TRUE;
    static const char *exts[1] = { VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.pNext = &idf; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1; dci.ppEnabledExtensionNames = exts;
    if (vkCreateDevice(phys, &dci, NULL, &dev) != VK_SUCCESS) { printf("device failed (no intdot ext?)\n"); return 77; }
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    void *mw, *mx, *my;
    VkBuffer bw = mkbuf((size_t)R * K, &mw);
    VkBuffer bx = mkbuf((size_t)K, &mx);
    VkBuffer by = mkbuf((size_t)R * 4, &my);
    uint8_t *wp = mw, *xp = mx;
    srand(99);
    for (size_t i = 0; i < (size_t)R * K; ++i) wp[i] = (uint8_t)(rand() % 255 - 127);
    for (int i = 0; i < K; ++i) xp[i] = (uint8_t)(rand() % 255 - 127);
    memset(my, 0, (size_t)R * 4);

    FILE *f = fopen(spvpath, "rb");
    if (!f) { printf("spv missing\n"); return 1; }
    fseek(f, 0, SEEK_END); long spn = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *spv = malloc(spn); if (fread(spv, 1, spn, f) != (size_t)spn) return 1; fclose(f);
    VkShaderModule sm; vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, spn, spv }, NULL, &sm);

    VkDescriptorSetLayoutBinding db[3];
    for (int i = 0; i < 3; ++i) db[i] = (VkDescriptorSetLayoutBinding){ .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayout dsl; vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 3, db }, NULL, &dsl);
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 12 };
    VkPipelineLayout pl; vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl, 1, &pcr }, NULL, &pl);
    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpci.layout = pl;
    cpci.stage = (VkPipelineShaderStageCreateInfo){ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", NULL };
    VkPipeline pipe; VkResult pr = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
    if (pr != VK_SUCCESS) { printf("pipeline failed %d\n", (int)pr); return 1; }
    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 1, &dps };
    VkDescriptorPool dp; vkCreateDescriptorPool(dev, &dpci, NULL, &dp);
    VkDescriptorSet ds; vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dp, 1, &dsl }, &ds);
    VkBuffer bufs[3] = { bw, bx, by };
    VkDescriptorBufferInfo dbi[3]; VkWriteDescriptorSet wds[3];
    for (int i = 0; i < 3; ++i) { dbi[i] = (VkDescriptorBufferInfo){ bufs[i], 0, VK_WHOLE_SIZE }; wds[i] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbi[i], NULL }; }
    vkUpdateDescriptorSets(dev, 3, wds, 0, NULL);
    VkCommandPool kp; vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, qfam }, NULL, &kp);
    VkCommandBuffer cb; vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, kp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 }, &cb);
    vkBeginCommandBuffer(cb, &(VkCommandBufferBeginInfo){ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO });
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    uint32_t pcv[3] = { (uint32_t)R, (uint32_t)K, (uint32_t)ITERS };
    vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pcv);
    vkCmdDispatch(cb, (uint32_t)((R + 255) / 256), 1, 1);
    vkEndCommandBuffer(cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO }; si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE); vkQueueWaitIdle(queue); /* warm */
    double t0 = now_s();
    for (int it = 0; it < 10; ++it) { vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE); vkQueueWaitIdle(queue); }
    double dt = (now_s() - t0) / 10.0;
    double ops = 2.0 * R * K * ITERS;
    printf("%s: R=%d K=%d iters=%d  %.3f ms  %.2f TOPS  (sample y[0]=%d)\n", label, R, K, ITERS, dt * 1e3, ops / dt * 1e-12, ((int32_t *)my)[0]);
    return 0;
}
