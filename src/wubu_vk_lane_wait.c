#define _GNU_SOURCE 1
/* wubu_vk_lane_wait.c -- fence-wait registry + watchdog + submit census.
 * Leaf 1 of the wubu_vk_lane.c split (2026-12-10, GAP plan). Owns: vk_now,
 * vk_counted_wait (spin-then-block fence wait with TSC budget), the named-
 * wait watchdog (IN2_WATCHDOG_MS: loud abort instead of eternal hang), and
 * the submit/wait/tag census counters. Internal header: wubu_vk_lane_wait.h. */
#include "wubu_vk_lane_wait.h"
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

/* GPU-or-die (WaefreBeorn order 2026-12-10): a vk_lane decline that would send
 * work to the CPU fossil crashes instead. IN2_ALLOW_STINKY_CPU=1 is the one
 * explicit oracle escape (same semantics as legacy in2_stinky_die). */
void vk_stinky_die(const char *site) {
    if (getenv("IN2_ALLOW_STINKY_CPU")) return;
    fprintf(stderr, "CRASH(cpu-stinky): %s -- GPU or die (set IN2_ALLOW_STINKY_CPU=1 to re-admit the fossil)\n", site);
    fflush(stderr);
    abort();
}

double vk_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}
long g_vk_subs, g_vk_waits;
/* Submit census by arena (IN2_VK_COUNT): g_vk_tag is set at each arena's entry (lane mutex
 * serializes, so the tag is exact); both vkQueueSubmit sites count it. Names index-aligned. */
/* tag enum T_* lives in wubu_vk_lane_wait.h (single owner) */
__thread int g_vk_tag = T_OTHER;   /* thread-local: OMP workers run ctx submits concurrently with lane-mutex arenas */
long g_vk_tagc[12];
static const char *const g_vk_tagn[12] = { "other","iq","matvec","norm","router","attn","conv","actq","clip","msg","act","sampler" };
/* Wall time genuinely blocked on a fence, accumulated at every wait site. The point is the split the phase tree cannot
 * give: of an 81 ms token, how much is spent waiting for the GPU versus doing anything else. */
double g_vk_wait_us;
/* Exposed so a report that actually runs can print it: the only place that read this accumulator was an exit path
 * that never executes in this program. */
double in2_vk_wait_us(void) { return g_vk_wait_us; }
long in2_vk_tagc(int i) { return (i >= 0 && i < 12) ? g_vk_tagc[i] : 0; }
/* Named-wait watchdog (Strata StreamWatch + watchdog_limits pattern, 2026-12-09):
 * vk_counted_wait registers (name, fence, start); a thread reports any wait older than
 * IN2_WATCHDOG_MS (strtol-clamped; 0/unset = off) with a non-blocking vkGetFenceStatus
 * classification -- SIGNALED = host asleep (wake bug), not-signaled = GPU running/wedged --
 * then abort()s loud instead of hanging forever. Names via vk_wait_name() (TLS). */
static __thread const char *g_wait_name_tls = "wait";
void vk_wait_name(const char *n) { g_wait_name_tls = n ? n : "wait"; }
static long vk_env_ms_clamped(const char *name, long def, long mx)
{
    const char *e = getenv(name);
    if (!e || !*e) return def;
    char *end = NULL; errno = 0;
    const long v = strtol(e, &end, 10);
    if (errno || end == e || *end || v < 0 || v > mx) { fprintf(stderr, "[WATCHDOG] %s=%s invalid, using %ld\n", name, e, def); return def; }
    return v;
}
#define VK_WAIT_SLOTS 32
static struct { const char *name; VkFence fence; VkDevice dev; double t0; int active; } g_wait_slots[VK_WAIT_SLOTS];
static pthread_mutex_t g_wait_mtx = PTHREAD_MUTEX_INITIALIZER;
static long g_watchdog_ms;
static int vk_wait_register(VkDevice d, VkFence f)
{
    pthread_mutex_lock(&g_wait_mtx);
    for (int i = 0; i < VK_WAIT_SLOTS; ++i) if (!g_wait_slots[i].active) {
        g_wait_slots[i].name = g_wait_name_tls; g_wait_slots[i].fence = f; g_wait_slots[i].dev = d;
        g_wait_slots[i].t0 = vk_now(); g_wait_slots[i].active = 1;
        pthread_mutex_unlock(&g_wait_mtx); return i;
    }
    pthread_mutex_unlock(&g_wait_mtx);
    return -1;
}
static void vk_wait_unregister(int i)
{
    if (i < 0) return;
    pthread_mutex_lock(&g_wait_mtx); g_wait_slots[i].active = 0; pthread_mutex_unlock(&g_wait_mtx);
}
static void *vk_watchdog_main(void *arg)
{
    (void) arg;
    for (;;) {
        long poll_ms = g_watchdog_ms / 10; if (poll_ms < 10) poll_ms = 10; if (poll_ms > 1000) poll_ms = 1000;
        struct timespec ts = { poll_ms / 1000, (poll_ms % 1000) * 1000000L }; nanosleep(&ts, NULL);
        const double now = vk_now();
        int fire = 0;
        pthread_mutex_lock(&g_wait_mtx);
        for (int i = 0; i < VK_WAIT_SLOTS; ++i)
            if (g_wait_slots[i].active && (now - g_wait_slots[i].t0) * 1e3 > (double) g_watchdog_ms) ++fire;
        if (fire) {
            fprintf(stderr, "\n[WATCHDOG] %d wait(s) older than %ld ms -- stall report:\n", fire, g_watchdog_ms);
            for (int i = 0; i < VK_WAIT_SLOTS; ++i) if (g_wait_slots[i].active) {
                const VkResult st = vkGetFenceStatus(g_wait_slots[i].dev, g_wait_slots[i].fence);
                fprintf(stderr, "  %-14s waited %.1f s  fence=%s\n", g_wait_slots[i].name ? g_wait_slots[i].name : "?",
                        now - g_wait_slots[i].t0,
                        st == VK_SUCCESS ? "SIGNALED (host asleep -- wake bug)" : (st == VK_NOT_READY ? "not signaled (GPU still running or wedged)" : "query failed"));
            }
            fflush(stderr);
            pthread_mutex_unlock(&g_wait_mtx);
            abort();
        }
        pthread_mutex_unlock(&g_wait_mtx);
    }
    return NULL;
}
void vk_watchdog_maybe_start(void)
{
    static int started;
    if (started) return;
    started = 1;
    g_watchdog_ms = vk_env_ms_clamped("IN2_WATCHDOG_MS", 0, 3600L * 1000 * 7);
    if (g_watchdog_ms > 0) {
        pthread_t th;
        if (pthread_create(&th, NULL, vk_watchdog_main, NULL) == 0) pthread_detach(th);
        fprintf(stderr, "[WATCHDOG] on, limit %ld ms\n", g_watchdog_ms);
    }
}

VkResult vk_counted_wait(VkDevice d, uint32_t n, const VkFence *f, VkBool32 all, uint64_t to) {
    struct timespec t0, t1;
    /* ABLATION, timing only: not waiting is numerically invalid (the caller reads the buffer while the GPU may still be
     * writing it). It exists to price the round-trip stall, i.e. the ceiling for batching submissions. */
    if (getenv("IN2_VK_NOWAIT")) return VK_SUCCESS;
    const int _wslot = g_watchdog_ms > 0 ? vk_wait_register(d, n ? f[0] : VK_NULL_HANDLE) : -1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    /* Poll before blocking. A blocking vkWaitForFences goes through the driver's wait queue, so the thread is put to
     * sleep and woken when the fence signals -- that wakeup costs scheduler latency, which is where the ~208 us per
     * round trip in the ledger comes from. The fence here is signalling within a couple of hundred microseconds, so
     * polling it is cheaper than sleeping. Fall back to the blocking call if it has not signalled in time. */
    VkResult r = VK_NOT_READY;
    if (n == 1) {
        for (unsigned spin = 0; spin < 100000u; ++spin) {
            r = vkGetFenceStatus(d, f[0]);
            if (r != VK_NOT_READY) break;
            if ((spin & 63u) == 63u) {
                /* TSC budget check (rdtsc ~20 cycles vs clock_gettime vdso ~70ns+): the spin loop polls
                 * vkGetFenceStatus thousands of times per token; wall-clock reads inside it showed up in
                 * profiles under the fence waits. TSC rate calibrated once against CLOCK_MONOTONIC. */
                static double spin_us = -1.0, tsc_per_us = 0.0;
                static unsigned long long tsc0 = 0;
                if (spin_us < 0) {
                    const char *e = getenv("IN2_VK_SPIN_US"); spin_us = e ? atof(e) : 2000.0;   /* A/B: 2000us 13.41s vs 250us 14.91s @128tok decode, token-identical */
#if defined(__x86_64__)
                    struct timespec a0, a1;
                    clock_gettime(CLOCK_MONOTONIC, &a0);
                    unsigned long long c0 = __builtin_ia32_rdtsc();
                    struct timespec req = {0, 10*1000*1000};
                    nanosleep(&req, 0);
                    unsigned long long c1 = __builtin_ia32_rdtsc();
                    clock_gettime(CLOCK_MONOTONIC, &a1);
                    double us = (double)(a1.tv_sec-a0.tv_sec)*1e6 + (double)(a1.tv_nsec-a0.tv_nsec)/1e3;
                    if (us > 100.0) tsc_per_us = (double)(c1-c0)/us;
#endif
                    (void)tsc0;
                }
                if (spin_us > 0) {
#if defined(__x86_64__)
                    if (tsc_per_us > 0) {
                        static __thread unsigned long long spin_t0 = 0;
                        if (spin == 63u) spin_t0 = __builtin_ia32_rdtsc();   /* first budget check anchors, approx: waits are short */
                        if (spin > 63u && (double)(__builtin_ia32_rdtsc() - spin_t0) / tsc_per_us > spin_us) break;
                    } else
#endif
                    {
                        struct timespec a;
                        clock_gettime(CLOCK_MONOTONIC, &a);
                        const double us = (double) (a.tv_sec - t0.tv_sec) * 1e6 + (double) (a.tv_nsec - t0.tv_nsec) / 1e3;
                        if (us > spin_us) break;
                    }
                }
            }
        }
    }
    if (r == VK_NOT_READY) r = vkWaitForFences(d, n, f, all, to);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    g_vk_wait_us += (double) (t1.tv_sec - t0.tv_sec) * 1e6 + (double) (t1.tv_nsec - t0.tv_nsec) / 1e3;
    ++g_vk_waits;
    vk_wait_unregister(_wslot);
    return r;
}

/* Submissions and fence waits, counted at every site in this file. The microsecond timers above reported 6.4 ms per iq
 * call, which x56 calls/token exceeds the whole token: too unreliable to plan from. These two integers are not. */
__attribute__((destructor)) static void vk_count_report(void) {
    if (getenv("IN2_VK_COUNT")) { for (int i = 1; i < 12; ++i) if (g_vk_tagc[i]) fprintf(stderr, "VKSUB %-8s %ld\n", g_vk_tagn[i], g_vk_tagc[i]); }
    if (getenv("IN2_VK_COUNT")) fprintf(stderr, "VKCOUNT iq16=%ld iq17=%ld iq22=%ld iq19=%ld iq42=%ld subs=%ld waits=%ld\n", g_iq_slot[0],g_iq_slot[1],g_iq_slot[2],g_iq_slot[3],g_iq_slot[4], g_vk_subs, g_vk_waits), fprintf(stderr, "VKDONE subs=%ld waits=%ld blocked=%.1f ms\n", g_vk_subs, g_vk_waits, g_vk_wait_us/1000.0), fprintf(stderr, "VKX subs=%ld waits=%ld blocked=%.1f ms (%.0f%% of the run)\n", g_vk_subs, g_vk_waits, g_vk_wait_us/1000.0, 100.0*g_vk_wait_us/1e6/ (getenv("IN2_VK_TOKS") ? atof(getenv("IN2_VK_TOKS"))*0.081 : 1.0));
}
