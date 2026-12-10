#ifndef WUBU_VK_LANE_WAIT_H
#define WUBU_VK_LANE_WAIT_H
/* Internal to the wubu_vk_lane split (leaf 1: fence waits + watchdog +
 * census). Not public API: public surface stays wubu_vk_lane.h. */
#include <stdint.h>
#include <vulkan/vulkan.h>

enum { T_OTHER=0, T_IQ, T_MV, T_NORM, T_ROUTER, T_ATTN, T_CONV, T_ACTQ, T_CLIP, T_MSG, T_ACT, T_SMP };
extern __thread int g_vk_tag;          /* census tag, set at arena entry (leaf def) */
extern long g_vk_tagc[12];             /* per-tag submit census (leaf def) */
extern long g_vk_subs, g_vk_waits;     /* submit/wait counters (leaf def) */
extern double g_vk_wait_us;            /* fence-blocked wall time accumulator (leaf def) */
extern long g_iq_slot[];               /* per-slot dispatch census (main-file def) */

double vk_now(void);
void vk_wait_name(const char *n);
void vk_watchdog_maybe_start(void);
VkResult vk_counted_wait(VkDevice d, uint32_t n, const VkFence *f, VkBool32 all, uint64_t to);
double in2_vk_wait_us(void);
long in2_vk_tagc(int i);
void vk_stinky_die(const char *site);   /* CPU-fallback decline = crash unless IN2_ALLOW_STINKY_CPU=1 */

#endif
