/* cm_probe.c -- what cooperative-matrix shapes and types does THIS card actually expose?
 *
 * Research says the common NVIDIA set is 16x16x16 f16->f32 (via VK_NV_cooperative_matrix) and that int8->int32 exists on
 * some vendors (RDNA3, Intel Arc). A table on the web is not this device, and the whole design of the prefill GEMM depends
 * on the answer:
 *
 *   - if only f16 A/B with f32 accumulate is available, the INT8 weights widen to f16 EXACTLY (int8 range is +-127,
 *     f16 carries 11 mantissa bits, so every int8 value is representable), but the f32 ACTIVATIONS do not -- f16 rounds
 *     them. That is a real accuracy cost, and the fix is the classic hi/lo split: x = hi + lo with both f16, two GEMMs,
 *     summed in f32, which recovers roughly f32 precision at twice the tensor-core work.
 *   - if int8 x int8 -> int32 is available, the weights are already int8 but the activations would have to be quantised,
 *     which is a larger change and a larger accuracy cost.
 *
 * Prints every supported combination, then states which of those two worlds we are in.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "wubu_vk_nv2_compat.h"

static const char *tname(VkComponentTypeKHR t) {
    switch (t) {
    case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
    case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
    case VK_COMPONENT_TYPE_FLOAT64_KHR: return "f64";
    case VK_COMPONENT_TYPE_SINT8_KHR:   return "i8";
    case VK_COMPONENT_TYPE_SINT16_KHR:  return "i16";
    case VK_COMPONENT_TYPE_SINT32_KHR:  return "i32";
    case VK_COMPONENT_TYPE_UINT8_KHR:   return "u8";
    case VK_COMPONENT_TYPE_UINT32_KHR:  return "u32";
    default: return "?";
    }
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &ai;
    VkInstance inst;
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) { printf("instance failed\n"); return 1; }

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, NULL);
    VkPhysicalDevice *pd = calloc(n, sizeof(*pd));
    vkEnumeratePhysicalDevices(inst, &n, pd);

    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR getKHR =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
        vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");

    for (uint32_t i = 0; i < n; ++i) {
        VkPhysicalDeviceProperties pp;
        vkGetPhysicalDeviceProperties(pd[i], &pp);
        if (pp.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) continue;
        printf("== %s ==\n", pp.deviceName);
        if (!getKHR) { printf("   vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR: not available\n"); continue; }

        uint32_t cnt = 0;
        if (getKHR(pd[i], &cnt, NULL) != VK_SUCCESS || cnt == 0) { printf("   no properties\n"); continue; }
        VkCooperativeMatrixPropertiesKHR *props = calloc(cnt, sizeof(*props));
        for (uint32_t k = 0; k < cnt; ++k) props[k].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        if (getKHR(pd[i], &cnt, props) != VK_SUCCESS) { printf("   query failed\n"); free(props); continue; }

        int have_i8 = 0, have_f16 = 0, have_f32ab = 0;
        for (uint32_t k = 0; k < cnt; ++k) {
            printf("   %ux%ux%u  A=%-3s B=%-3s C=%-3s R=%-3s scope=%s\n",
                   props[k].MSize, props[k].NSize, props[k].KSize,
                   tname(props[k].AType), tname(props[k].BType), tname(props[k].CType), tname(props[k].ResultType),
                   props[k].scope == VK_SCOPE_SUBGROUP_KHR ? "subgroup" : "workgroup");
            if (props[k].AType == VK_COMPONENT_TYPE_SINT8_KHR && props[k].BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                props[k].ResultType == VK_COMPONENT_TYPE_SINT32_KHR) have_i8 = 1;
            if (props[k].AType == VK_COMPONENT_TYPE_FLOAT16_KHR && props[k].BType == VK_COMPONENT_TYPE_FLOAT16_KHR)
                have_f16 = 1;
            if (props[k].AType == VK_COMPONENT_TYPE_FLOAT32_KHR && props[k].BType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                have_f32ab = 1;
        }
        {
            uint32_t ec2 = 0; int have_nv2 = 0;
            if (vkEnumerateDeviceExtensionProperties(pd[i], NULL, &ec2, NULL) == VK_SUCCESS && ec2) {
                VkExtensionProperties *ep2 = calloc(ec2, sizeof(*ep2));
                vkEnumerateDeviceExtensionProperties(pd[i], NULL, &ec2, ep2);
                for (uint32_t k = 0; k < ec2; ++k) if (!strcmp(ep2[k].extensionName, "VK_NV_cooperative_matrix2")) have_nv2 = 1;
                free(ep2);
            }
            printf("   VK_NV_cooperative_matrix2 advertised: %s\n", have_nv2 ? "YES" : "no");
            if (have_nv2) {
                VkPhysicalDeviceCooperativeMatrix2FeaturesNV f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV };
                VkPhysicalDeviceVulkan12Features v12q2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
                VkPhysicalDeviceFeatures2 ff = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
                v12q2.pNext = &f2; ff.pNext = &v12q2;
                vkGetPhysicalDeviceFeatures2(pd[i], &ff);
                printf("      workgroupScope=%d flexibleDims=%d tensorAddr=%d blockLoads=%d reductions=%d conversions=%d perElem=%d\n",
                       (int) f2.cooperativeMatrixWorkgroupScope, (int) f2.cooperativeMatrixFlexibleDimensions,
                       (int) f2.cooperativeMatrixTensorAddressing, (int) f2.cooperativeMatrixBlockLoads,
                       (int) f2.cooperativeMatrixReductions, (int) f2.cooperativeMatrixConversions,
                       (int) f2.cooperativeMatrixPerElementOperations);
            }
        }
        printf("   -> verdict: int8xint8->int32 %s   f16->f32 %s   f32xf32 %s\n",
               have_i8 ? "YES" : "no", have_f16 ? "YES" : "no", have_f32ab ? "YES" : "no");
        if (!have_i8 && have_f16)
            printf("   -> weights widen to f16 EXACTLY (int8 fits in 11 mantissa bits); activations need a hi/lo f16 split "
                   "to stay near f32, i.e. TWO GEMMs summed in f32.\n");
        free(props);
    }
    vkDestroyInstance(inst, NULL);
    return 0;
}
