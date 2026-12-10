/* test_kv_table.c -- gates for the KV block table (wubu_kv_table.c):
 * tier solving passthrough, parent/promote state machine, find, growth. */
#include "wubu_kv_table.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int g_pass, g_fail;
#define CHECK(cond, ...) do { \
    if (cond) { ++g_pass; } else { ++g_fail; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } \
} while (0)

static const double C4[4] = { 1.0, 0.25, 1.0 / 16.0, 1.0 / 64.0 };
static const double U4[4] = { 1.0, 0.85, 0.50, 0.20 };

int main(void)
{
    wubu_kv_table_t t;
    CHECK(wubu_kv_table_init(&t, 32) == 0, "init");
    CHECK(wubu_kv_table_init(NULL, 32) == -1, "init NULL declines");
    CHECK(wubu_kv_table_init(&t, 0) == -1, "init cb=0 declines");

    /* two entries, hand case from test_kv_tiers: budget 1.0 -> tiers {1,1} */
    const int a = wubu_kv_table_add(&t, 3, 0, 1.0);
    const int b = wubu_kv_table_add(&t, 3, 1, 0.1);
    CHECK(a == 0 && b == 1, "add indices (%d,%d)", a, b);
    CHECK(wubu_kv_table_solve(&t, 1.0, C4, U4) == 0, "solve");
    CHECK(t.e[a].tier == 1 && t.e[b].tier == 1, "tiers (%d,%d) want (1,1)", t.e[a].tier, t.e[b].tier);
    CHECK(wubu_kv_table_find(&t, 3, 1) == b, "find (3,1)");
    CHECK(wubu_kv_table_find(&t, 3, 9) == -1, "find missing");
    CHECK(wubu_kv_table_find(&t, 4, 0) == -1, "find wrong layer");

    /* parent + promote state machine */
    const int parent = wubu_kv_table_add(&t, 3, -1, 0.0);
    CHECK(parent == 2, "parent index %d", parent);
    const int kids[2] = { a, b };
    CHECK(wubu_kv_table_parent(&t, parent, kids, 2) == 0, "parent()");
    CHECK(t.e[a].state == WUBU_KV_PARENTED && t.e[a].parent == parent, "a parented");
    CHECK(t.e[b].state == WUBU_KV_PARENTED && t.e[b].parent == parent, "b parented");
    CHECK(t.e[parent].child_start == 0, "parent child_start=%d", t.e[parent].child_start);
    CHECK(wubu_kv_table_promote(&t, a) == 0, "promote a");
    CHECK(t.e[a].state == WUBU_KV_RAW && t.e[a].tier == 0 && t.e[a].parent == -1, "a now RAW tier0 unlinked");
    CHECK(t.e[parent].state == WUBU_KV_MASKED, "parent masked");
    CHECK(t.e[b].state == WUBU_KV_LEAF && t.e[b].parent == -1, "sibling b back to LEAF (%d)", t.e[b].state);
    CHECK(wubu_kv_table_promote(&t, a) == -2, "re-promote RAW declines -2");
    CHECK(wubu_kv_table_promote(&t, 999) == -1, "promote OOB declines -1");
    CHECK(wubu_kv_table_parent(&t, parent, kids, 2) == 0, "re-parent after promotion ok");
    CHECK(t.e[b].state == WUBU_KV_PARENTED, "b re-parented");

    /* growth past initial capacity */
    wubu_kv_table_t g;
    CHECK(wubu_kv_table_init(&g, 16) == 0, "growth init");
    int ok = 1;
    for (int i = 0; i < 5000; ++i)
        if (wubu_kv_table_add(&g, i % 7, i, (double) (i % 13) / 13.0) != i) ok = 0;
    CHECK(ok && g.n == 5000, "growth to 5000 (n=%d cap=%d)", g.n, g.cap);
    CHECK(wubu_kv_table_find(&g, 3, 4999) == 4999 || wubu_kv_table_find(&g, 4999 % 7, 4999) == 4999, "find after growth");
    CHECK(wubu_kv_table_solve(&g, 500.0, C4, U4) == 0, "growth solve");
    wubu_kv_table_free(&g);

    wubu_kv_table_free(&t);
    printf("test_kv_table: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail != 0;
}
