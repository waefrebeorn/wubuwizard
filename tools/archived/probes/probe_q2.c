/* probe_q2.c -- does a second queue (same family) overlap DMA copy with compute
 * on this driver? Times: compute alone, copy alone, both concurrent. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO }; ai.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO }; ici.pApplicationInfo = &ai;
    VkInstance inst; if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) return 1;
    uint32_t npd = 0; vkEnumeratePhysicalDevices(inst, &npd, NULL);
    VkPhysicalDevice *pds = calloc(npd, sizeof(*pds)); vkEnumeratePhysicalDevices(inst, &npd, pds);
    VkPhysicalDevice phys = pds[0];
    for (uint32_t i = 0; i < npd; ++i) { VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pds[i], &pp); if (strstr(pp.deviceName, "NVIDIA")) { phys = pds[i]; printf("device: %s\n", pp.deviceName); break; } }
    uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, NULL);
    VkQueueFamilyProperties *qf = calloc(nqf, sizeof(*qf)); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qf);
    uint32_t qfam = 0; for (uint32_t i = 0; i < nqf; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; break; }
    printf("family %u flags=0x%x count=%u\n", qfam, qf[qfam].queueFlags, qf[qfam].queueCount);
    float prio[2] = { 1.0f, 1.0f };
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = 2; qci.pQueuePriorities = prio;
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev; if (vkCreateDevice(phys, &dci, NULL, &dev) != VK_SUCCESS) { printf("device failed\n"); return 1; }
    VkQueue q1, q2; vkGetDeviceQueue(dev, qfam, 0, &q1); vkGetDeviceQueue(dev, qfam, 1, &q2);

    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    /* buffers */
    const size_t CBYTES = 256u * 1024 * 1024;
    VkBuffer srcb, dstb; VkDeviceMemory srcm, dstm; void *srcmap = NULL;
    {
        VkBufferCreateInfo ci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        ci.size = CBYTES; ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        vkCreateBuffer(dev, &ci, NULL, &srcb); vkCreateBuffer(dev, &ci, NULL, &dstb);
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, srcb, &mr);
        for (int which = 0; which < 2; ++which) {
            uint32_t mt = UINT32_MAX;
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
                int ok = (mr.memoryTypeBits >> i & 1u) != 0;
                uint32_t want = which == 0 ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                if (ok && (mp.memoryTypes[i].propertyFlags & want)) { mt = i; break; }
            }
            VkMemoryAllocateInfo ai2 = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
            ai2.allocationSize = mr.size; ai2.memoryTypeIndex = mt;
            if (which == 0) { vkAllocateMemory(dev, &ai2, NULL, &srcm); vkBindBufferMemory(dev, srcb, srcm, 0); vkMapMemory(dev, srcm, 0, CBYTES, 0, &srcmap); }
            else { vkAllocateMemory(dev, &ai2, NULL, &dstm); vkBindBufferMemory(dev, dstb, dstm, 0); }
        }
    }
    memset(srcmap, 1, CBYTES);

    /* compute shader: /tmp/sdot_b.spv (packed dot, iters loop) */
    FILE *f = fopen("/tmp/sdot_b.spv", "rb");
    if (!f) { printf("sdot spv missing\n"); return 1; }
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
    VkPipeline pipe; vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe);
    VkBuffer wb, xb, yb; VkDeviceMemory wm, xm, ym; void *wmap, *xmap;
    {
        VkBufferCreateInfo ci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
        ci.size = 1024 * 2304; ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        vkCreateBuffer(dev, &ci, NULL, &wb);
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, wb, &mr);
        uint32_t mt = 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) if ((mr.memoryTypeBits >> i & 1u) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) { mt = i; break; }
        VkMemoryAllocateInfo ai2 = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
        ai2.allocationSize = mr.size; ai2.memoryTypeIndex = mt;
        vkAllocateMemory(dev, &ai2, NULL, &wm); vkBindBufferMemory(dev, wb, wm, 0); vkMapMemory(dev, wm, 0, 1024 * 2304, 0, &wmap);
        ci.size = 2304; vkCreateBuffer(dev, &ci, NULL, &xb);
        vkGetBufferMemoryRequirements(dev, xb, &mr); ai2.allocationSize = mr.size;
        vkAllocateMemory(dev, &ai2, NULL, &xm); vkBindBufferMemory(dev, xb, xm, 0); vkMapMemory(dev, xm, 0, 2304, 0, &xmap);
        ci.size = 4096; vkCreateBuffer(dev, &ci, NULL, &yb);
        vkGetBufferMemoryRequirements(dev, yb, &mr); ai2.allocationSize = mr.size;
        vkAllocateMemory(dev, &ai2, NULL, &ym); vkBindBufferMemory(dev, yb, ym, 0);
    }
    memset(wmap, 2, 1024 * 2304); memset(xmap, 3, 2304);
    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPool dp; vkCreateDescriptorPool(dev, &(VkDescriptorPoolCreateInfo){ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 1, &dps }, NULL, &dp);
    VkDescriptorSet ds; vkAllocateDescriptorSets(dev, &(VkDescriptorSetAllocateInfo){ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, dp, 1, &dsl }, &ds);
    VkBuffer bufs[3] = { wb, xb, yb };
    VkDescriptorBufferInfo dbi[3]; VkWriteDescriptorSet wds[3];
    for (int i = 0; i < 3; ++i) { dbi[i] = (VkDescriptorBufferInfo){ bufs[i], 0, VK_WHOLE_SIZE }; wds[i] = (VkWriteDescriptorSet){ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ds, i, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &dbi[i], NULL }; }
    vkUpdateDescriptorSets(dev, 3, wds, 0, NULL);
    VkCommandPool kp; vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, 0, qfam }, NULL, &kp);
    VkCommandBuffer cbc, cbx1, cbx2;
    vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, kp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 }, &cbc);
    vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, kp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 }, &cbx1);
    vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, kp, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 }, &cbx2);
    vkBeginCommandBuffer(cbc, &(VkCommandBufferBeginInfo){ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO });
    vkCmdBindPipeline(cbc, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cbc, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    uint32_t pcv[3] = { 1024, 2304, 200 };
    vkCmdPushConstants(cbc, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, pcv);
    vkCmdDispatch(cbc, 4, 1, 1);
    vkEndCommandBuffer(cbc);
    for (int i = 0; i < 2; ++i) {
        VkCommandBuffer cbx = i ? cbx2 : cbx1;
        vkBeginCommandBuffer(cbx, &(VkCommandBufferBeginInfo){ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO });
        vkCmdCopyBuffer(cbx, srcb, dstb, 1, &(VkBufferCopy){ 0, 0, CBYTES });
        vkEndCommandBuffer(cbx);
    }
    VkFence fen; vkCreateFence(dev, &(VkFenceCreateInfo){ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }, NULL, &fen);
    VkSubmitInfo si_c = { VK_STRUCTURE_TYPE_SUBMIT_INFO }; si_c.commandBufferCount = 1; si_c.pCommandBuffers = &cbc;
    VkSubmitInfo si_x = { VK_STRUCTURE_TYPE_SUBMIT_INFO }; si_x.commandBufferCount = 1;
    double t0, dt_c, dt_x, dt_seq, dt_par;
    t0 = now_s(); vkQueueSubmit(q1, 1, &si_c, fen); vkQueueWaitIdle(q1); dt_c = now_s() - t0;
    vkResetFences(dev, 1, &fen);
    si_x.pCommandBuffers = &cbx1;
    t0 = now_s(); vkQueueSubmit(q2, 1, &si_x, fen); vkQueueWaitIdle(q2); dt_x = now_s() - t0;
    vkResetFences(dev, 1, &fen);
    t0 = now_s(); vkQueueSubmit(q1, 1, &si_c, VK_NULL_HANDLE); si_x.pCommandBuffers = &cbx1; vkQueueSubmit(q1, 1, &si_x, fen); vkQueueWaitIdle(q1); dt_seq = now_s() - t0;
    vkResetFences(dev, 1, &fen);
    t0 = now_s(); vkQueueSubmit(q1, 1, &si_c, VK_NULL_HANDLE); si_x.pCommandBuffers = &cbx2; vkQueueSubmit(q2, 1, &si_x, fen); vkQueueWaitIdle(q1); vkQueueWaitIdle(q2); dt_par = now_s() - t0;
    printf("compute alone: %.2f ms\ncopy alone:    %.2f ms (%.1f GB/s)\nsequential:    %.2f ms\nparallel q2:   %.2f ms  (overlap saved %.2f ms = %.0f%%)\n",
           dt_c * 1e3, dt_x * 1e3, CBYTES / dt_x * 1e-9, dt_seq * 1e3, dt_par * 1e3, (dt_seq - dt_par) * 1e3, 100.0 * (dt_seq - dt_par) / dt_seq);
    return 0;
}
