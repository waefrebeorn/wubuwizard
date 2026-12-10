/* probe_q2b.c -- overlap re-probe: ALU-only compute vs copies (H2D, D2D, D2H),
 * concurrent on 2 queues vs sequential. Decides if transfer/compute overlap
 * exists on this driver (first probe used a memory-bound kernel: contended). */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static VkDevice dev; static VkPhysicalDevice phys; static VkPhysicalDeviceMemoryProperties mp;

static VkBuffer mkbuf(size_t bytes, int dlp, VkDeviceMemory *mem_out, void **map_out) {
    VkBuffer b; VkDeviceMemory m;
    VkBufferCreateInfo ci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    ci.size = bytes; ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (vkCreateBuffer(dev, &ci, NULL, &b) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr);
    uint32_t mt = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if (!(mr.memoryTypeBits >> i & 1u)) continue;
        uint32_t f = mp.memoryTypes[i].propertyFlags;
        int ok = dlp ? (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                     : ((f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) == (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
        if (ok) { mt = i; break; }
    }
    if (mt == UINT32_MAX) return VK_NULL_HANDLE;
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = mt;
    if (vkAllocateMemory(dev, &ai, NULL, &m) != VK_SUCCESS) return VK_NULL_HANDLE;
    vkBindBufferMemory(dev, b, m, 0);
    *mem_out = m;
    if (map_out) { *map_out = NULL; vkMapMemory(dev, m, 0, bytes, 0, map_out); }
    return b;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO }; ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &ai;
    VkInstance inst; if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) return 1;
    uint32_t npd = 0; vkEnumeratePhysicalDevices(inst, &npd, NULL);
    VkPhysicalDevice *pds = calloc(npd, sizeof(*pds)); vkEnumeratePhysicalDevices(inst, &npd, pds);
    phys = pds[0];
    for (uint32_t i = 0; i < npd; ++i) { VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pds[i], &pp); if (strstr(pp.deviceName, "NVIDIA")) { phys = pds[i]; printf("device: %s\n", pp.deviceName); break; } }
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, NULL);
    VkQueueFamilyProperties *qf = calloc(nqf, sizeof(*qf)); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qf);
    uint32_t qfam = 0; for (uint32_t i = 0; i < nqf; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    float prio[2] = { 1.0f, 1.0f };
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 2; qci.pQueuePriorities = prio;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(phys, &dci, NULL, &dev) != VK_SUCCESS) { printf("device failed\n"); return 1; }
    VkQueue q1, q2; vkGetDeviceQueue(dev, qfam, 0, &q1); vkGetDeviceQueue(dev, qfam, 1, &q2);

    const size_t CBYTES = 256u * 1024 * 1024;
    VkDeviceMemory m1, m2, m3; void *map1 = NULL, *map3 = NULL;
    VkBuffer bh = mkbuf(CBYTES, 0, &m1, &map1);   /* host */
    VkBuffer bd1 = mkbuf(CBYTES, 1, &m2, NULL);   /* device */
    VkBuffer bd2 = mkbuf(CBYTES, 1, &m3, &map3);  /* device (dummy map attempts host-vis; may be NULL) */
    VkDeviceMemory ym; void *ymap = NULL;
    VkBuffer by = mkbuf(65536 * 4, 0, &ym, &ymap);
    memset(map1, 1, CBYTES);

    FILE *f = fopen("/tmp/alu.spv", "rb");
    if (!f) { printf("alu spv missing\n"); return 1; }
    fseek(f, 0, SEEK_END); long spn = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *spv = malloc(spn); if (fread(spv, 1, spn, f) != (size_t)spn) return 1; fclose(f);
    VkShaderModule sm; vkCreateShaderModule(dev, &(VkShaderModuleCreateInfo){ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, spn, spv }, NULL, &sm);
    VkDescriptorSetLayoutBinding db1 = { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayout dsl; vkCreateDescriptorSetLayout(dev, &(VkDescriptorSetLayoutCreateInfo){ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 1, &db1 }, NULL, &dsl);
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 };
    VkPipelineLayout pl; vkCreatePipelineLayout(dev, &(VkPipelineLayoutCreateInfo){ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &dsl, 1, &pcr }, NULL, &pl);
    VkComputePipelineCreateInfo cpci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpci.layout = pl;
    cpci.stage = (VkPipelineShaderStageCreateInfo){ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm, "main", NULL };
    VkPipeline pipe; vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
    VkDescriptorPool dp; vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 1, &dps }, NULL, &dp);
    VkDescriptorSet ds; vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dp, 1, &dsl }, &ds);
    VkDescriptorBufferInfo dbi = { by, 0, VK_WHOLE_SIZE };
    vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbi, NULL }, 0, NULL);

    VkCommandPool kp; vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, qfam }, NULL, &kp);
    VkCommandBuffer cbc, cbx[3];
    for (int i = 0; i < 4; ++i) {
        VkCommandBuffer cb; vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, kp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 }, &cb);
        if (i == 0) cbc = cb; else cbx[i - 1] = cb;
    }
    vkBeginCommandBuffer(cbc, &(VkCommandBufferBeginInfo){ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO });
    vkCmdBindPipeline(cbc, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cbc, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    uint32_t iters = 60000;
    vkCmdPushConstants(cbc, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &iters);
    vkCmdDispatch(cbc, 256, 1, 1);
    vkEndCommandBuffer(cbc);
    VkBuffer pairs[3][2] = { { bh, bd1 }, { bd1, bd2 }, { bd2, bh } }; /* H2D, D2D, D2H */
    const char *names[3] = { "H2D", "D2D", "D2H" };
    for (int i = 0; i < 3; ++i) {
        vkBeginCommandBuffer(cbx[i], &(VkCommandBufferBeginInfo){ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO });
        vkCmdCopyBuffer(cbx[i], pairs[i][0], pairs[i][1], 1, &(VkBufferCopy){ 0, 0, CBYTES });
        vkEndCommandBuffer(cbx[i]);
    }
    VkFence fen; vkCreateFence(dev, &(VkFenceCreateInfo){ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }, NULL, &fen);
    VkSubmitInfo si_c = { VK_STRUCTURE_TYPE_SUBMIT_INFO }; si_c.commandBufferCount = 1; si_c.pCommandBuffers = &cbc;
    double t0;
    t0 = now_s(); vkQueueSubmit(q1, 1, &si_c, fen); vkQueueWaitIdle(q1); vkResetFences(dev, 1, &fen);
    double dt_c = now_s() - t0;
    printf("ALU compute alone: %.2f ms\n", dt_c * 1e3);
    for (int i = 0; i < 3; ++i) {
        VkSubmitInfo si_x = { VK_STRUCTURE_TYPE_SUBMIT_INFO }; si_x.commandBufferCount = 1; si_x.pCommandBuffers = &cbx[i];
        t0 = now_s(); vkQueueSubmit(q2, 1, &si_x, fen); vkQueueWaitIdle(q2); vkResetFences(dev, 1, &fen);
        double dt_x = now_s() - t0;
        t0 = now_s(); vkQueueSubmit(q1, 1, &si_c, VK_NULL_HANDLE); vkQueueSubmit(q1, 1, &si_x, fen); vkQueueWaitIdle(q1); vkResetFences(dev, 1, &fen);
        double dt_seq = now_s() - t0;
        t0 = now_s(); vkQueueSubmit(q1, 1, &si_c, VK_NULL_HANDLE); vkQueueSubmit(q2, 1, &si_x, fen); vkQueueWaitIdle(q1); vkQueueWaitIdle(q2); vkResetFences(dev, 1, &fen);
        double dt_par = now_s() - t0;
        t0 = now_s(); vkQueueSubmit(q2, 1, &si_x, VK_NULL_HANDLE); vkQueueSubmit(q1, 1, &si_c, fen); vkQueueWaitIdle(q1); vkQueueWaitIdle(q2); vkResetFences(dev, 1, &fen);
        double dt_rev = now_s() - t0;
        printf("%s alone %.2f ms (%.1f GB/s) | seq %.2f | par-q2 %.2f | par-rev %.2f | overlap %.0f%%\n",
               names[i], dt_x * 1e3, CBYTES / dt_x * 1e-9, dt_seq * 1e3, dt_par * 1e3, dt_rev * 1e3,
               100.0 * (dt_seq - dt_par) / dt_seq);
    }
    return 0;
}
