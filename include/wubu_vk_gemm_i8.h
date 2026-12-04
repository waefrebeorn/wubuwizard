/* wubu_vk_gemm_i8.h -- int8 cooperative-matrix prefill GEMM. */
#ifndef WUBU_VK_GEMM_I8_H
#define WUBU_VK_GEMM_I8_H
#include <stdint.h>
#include <vulkan/vulkan.h>
int wubu_vk_gemm_i8_init(VkPhysicalDevice phys, VkDevice dev, VkQueue q, uint32_t qfam, const char *spv_path);
int wubu_vk_gemm_i8_ready(void);
/* acc[t][r] = sum_k wq[r][k]*xq[t][k], exact in int32. Requires n_rows>=16, nn>=16, n_in multiple of 32. */
int wubu_vk_gemm_i8(const int8_t *wq, const int8_t *xq, int n_rows, int n_in, int nn, int32_t *out);
void wubu_vk_gemm_i8_destroy(void);
#endif
