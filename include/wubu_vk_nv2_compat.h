/* wubu_vk_nv2_compat.h -- name the NV cooperative-matrix-2 feature struct on a Vulkan header that predates it.
 *
 * The installed headers here are VK_HEADER_VERSION 275; VK_NV_cooperative_matrix2 landed later. Rather than vendor a whole
 * multi-megabyte vulkan_core.h, this declares exactly one structure whose layout and sType come from the current Khronos
 * header (VK_HEADER_VERSION 370):
 *
 *   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV = 1000593000
 *
 * and whose member ORDER is the specification's, because pNext chaining depends on the layout matching the driver's:
 *   cooperativeMatrixWorkgroupScope, cooperativeMatrixFlexibleDimensions, cooperativeMatrixReductions,
 *   cooperativeMatrixConversions, cooperativeMatrixPerElementOperations, cooperativeMatrixTensorAddressing,
 *   cooperativeMatrixBlockLoads
 *
 * Guarded on VK_HEADER_VERSION so a machine with current headers uses the real declaration instead.
 */
#ifndef WUBU_VK_NV2_COMPAT_H
#define WUBU_VK_NV2_COMPAT_H
#include <vulkan/vulkan.h>

#ifndef VK_NV_cooperative_matrix2
#if VK_HEADER_VERSION < 370
#define VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME "VK_NV_cooperative_matrix2"
typedef struct VkPhysicalDeviceCooperativeMatrix2FeaturesNV {
    VkStructureType sType;
    void *pNext;
    VkBool32 cooperativeMatrixWorkgroupScope;
    VkBool32 cooperativeMatrixFlexibleDimensions;
    VkBool32 cooperativeMatrixReductions;
    VkBool32 cooperativeMatrixConversions;
    VkBool32 cooperativeMatrixPerElementOperations;
    VkBool32 cooperativeMatrixTensorAddressing;
    VkBool32 cooperativeMatrixBlockLoads;
} VkPhysicalDeviceCooperativeMatrix2FeaturesNV;
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV ((VkStructureType) 1000593000)
#endif
#endif
#endif
