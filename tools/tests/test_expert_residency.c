/* test_expert_residency.c -- CPU gate for the expert residency policy:
 * hit/miss/pending transitions, eviction outside the routed set,
 * frequency-ordered prefetch candidates, stats accounting. */
#include "wubu_expert_residency.h"

#include <stdio.h>
#include <string.h>

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; printf("  ok: %s\n", msg); } \
    else { g_fail++; printf("  FAIL: %s\n", msg); } \
} while (0)

int main(void) {
    wubu_expert_residency_t r;
    int slots[8], miss[8];
    unsigned long long hits = 0, misses = 0, evict = 0, pref = 0;

    printf("=== expert residency policy ===\n");
    CHECK(wubu_expert_residency_init(NULL, 4, 2, 8) == -1, "init rejects NULL");
    CHECK(wubu_expert_residency_init(&r, 0, 2, 8) == -1, "init rejects 0 slots");
    CHECK(wubu_expert_residency_init(&r, 4, 2, 8) == 0, "init ok");

    /* First route: all miss, slots reserved pending. */
    int ids1[2] = {1, 2};
    CHECK(wubu_expert_residency_route(&r, 0, ids1, 2, slots, miss, NULL, 0, NULL) == 0,
          "route L0 {1,2}");
    CHECK(miss[0] == 1 && miss[1] == 1, "first route all miss");
    CHECK(wubu_expert_residency_slot_state(&r, slots[0]) == WUBU_RESIDENCY_PENDING,
          "missed slot pending");
    wubu_expert_residency_slot_ready(&r, slots[0]);
    wubu_expert_residency_slot_ready(&r, slots[1]);
    CHECK(wubu_expert_residency_slot_state(&r, slots[0]) == WUBU_RESIDENCY_RESIDENT,
          "ready marks resident");

    /* Second route: {1,3} -> hit + miss. */
    int ids2[2] = {1, 3};
    CHECK(wubu_expert_residency_route(&r, 0, ids2, 2, slots, miss, NULL, 0, NULL) == 0,
          "route L0 {1,3}");
    CHECK(miss[0] == 0 && miss[1] == 1, "resident hit, new expert miss");
    wubu_expert_residency_slot_ready(&r, slots[1]);
    wubu_expert_residency_stats(&r, &hits, &misses, &evict, &pref);
    CHECK(hits == 1 && misses == 3, "stats hits=1 misses=3");

    /* Pending hit: route {4} (miss), route again before ready -> 2. */
    int id4[1] = {4};
    CHECK(wubu_expert_residency_route(&r, 0, id4, 1, slots, miss, NULL, 0, NULL) == 0 &&
          miss[0] == 1, "route {4} miss");
    CHECK(wubu_expert_residency_route(&r, 0, id4, 1, slots, miss, NULL, 0, NULL) == 0 &&
          miss[0] == 2, "pending hit reports miss=2");
    wubu_expert_residency_slot_ready(&r, slots[0]);

    /* Prefetch reserve + pending routing. */
    int ps = wubu_expert_residency_prefetch_reserve(&r, 1, 6);
    CHECK(ps >= 0, "prefetch reserve ok");
    CHECK(wubu_expert_residency_slot_state(&r, ps) == WUBU_RESIDENCY_PENDING,
          "prefetch slot pending");
    int id6[1] = {6};
    CHECK(wubu_expert_residency_route(&r, 1, id6, 1, slots, miss, NULL, 0, NULL) == 0 &&
          slots[0] == ps && miss[0] == 2, "route uses prefetched slot (pending)");
    wubu_expert_residency_slot_ready(&r, ps);

    /* Prefetch candidates: build frequency on layer 1 in a fresh,
     * roomy residency; resident experts are excluded. */
    {
        wubu_expert_residency_t r2;
        int s2[1], m2[1], cand[8], ncand = -1;
        CHECK(wubu_expert_residency_init(&r2, 64, 2, 16) == 0, "init r2");
        int e7[1] = {7}, e3[1] = {3}, e0[1] = {0};
        for (int i = 0; i < 5; i++) {
            wubu_expert_residency_route(&r2, 1, e7, 1, s2, m2, NULL, 0, NULL);
            wubu_expert_residency_slot_ready(&r2, s2[0]);
        }
        for (int i = 0; i < 2; i++) {
            wubu_expert_residency_route(&r2, 1, e3, 1, s2, m2, NULL, 0, NULL);
            wubu_expert_residency_slot_ready(&r2, s2[0]);
        }
        /* 7 and 3 resident; candidate list for next layer must skip
         * both, order by remaining frequency (all zero beyond). */
        CHECK(wubu_expert_residency_route(&r2, 0, e0, 1, s2, m2, cand, 8, &ncand) == 0,
              "route to get candidates");
        CHECK(ncand == 0, "resident experts excluded from candidates");
        wubu_expert_residency_free(&r2);
    }

    /* Eviction never takes a slot routed in the current call:
     * slots=4 fully resident, route 4 new experts at once. */
    {
        wubu_expert_residency_t r3;
        int s3[8], m3[8];
        CHECK(wubu_expert_residency_init(&r3, 4, 1, 16) == 0, "init r3");
        int a[4] = {0, 1, 2, 3};
        wubu_expert_residency_route(&r3, 0, a, 4, s3, m3, NULL, 0, NULL);
        for (int i = 0; i < 4; i++) wubu_expert_residency_slot_ready(&r3, s3[i]);
        int b[4] = {4, 5, 6, 7};
        CHECK(wubu_expert_residency_route(&r3, 0, b, 4, s3, m3, NULL, 0, NULL) == 0,
              "route 4 new into full cache");
        int all_found = 1;
        for (int i = 0; i < 4; i++)
            if (wubu_expert_residency_find(&r3, 0, b[i]) < 0) all_found = 0;
        CHECK(all_found, "just-routed experts all resident-tracked");
        unsigned long long h3, m3s, e3, p3;
        wubu_expert_residency_stats(&r3, &h3, &m3s, &e3, &p3);
        CHECK(e3 == 4, "exactly 4 evictions");
        wubu_expert_residency_free(&r3);
    }

    /* Bad arguments. */
    CHECK(wubu_expert_residency_route(&r, 9, ids1, 2, slots, miss, NULL, 0, NULL) == -1,
          "bad layer rejected");
    int badid[1] = {99};
    CHECK(wubu_expert_residency_route(&r, 0, badid, 1, slots, miss, NULL, 0, NULL) == -1,
          "bad expert rejected");

    wubu_expert_residency_free(&r);
    printf("\n=== Results: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail > 0 ? 1 : 0;
}
