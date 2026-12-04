/* wubu_vk_gemm_i8.h -- int8 cooperative-matrix prefill GEMM. */
#ifndef WUBU_VK_GEMM_I8_H
#define WUBU_VK_GEMM_I8_H
#include <stdint.h>
#include <vulkan/vulkan.h>
/* activation_k_major: 1 when the shader reads xt[k][t] (mul_mm_i8_nv2), 0 for the natural x[t][k] (mul_mm_i8). */
int wubu_vk_gemm_i8_init(VkPhysicalDevice phys, VkDevice dev, VkQueue q, uint32_t qfam, const char *spv_path,
                         int activation_k_major, int tile_m, int tile_n);
int wubu_vk_gemm_i8_ready(void);
/* acc[t][r] = sum_k wq[r][k]*xq[t][k], exact in int32. Requires n_rows>=16, nn>=16, n_in multiple of 32. */
int wubu_vk_gemm_i8(const int8_t *wq, const int8_t *xq, int n_rows, int n_in, int nn, int32_t *out);
/* fp16 control experiment: same geometry, fp16 A/B, fp32 accumulate. n_rows and nn must be >= 64. */
int wubu_vk_gemm_f16_ready(void);
int wubu_vk_gemm_f16(const uint16_t *w, const uint16_t *xt, int n_rows, int n_in, int nn, float *out);
void wubu_vk_gemm_i8_destroy(void);
#endif
