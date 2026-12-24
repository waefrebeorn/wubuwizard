/* Local reconstruction of the missing wubuwizard header.
 * The repo includes this file but does not ship it.
 * Field names and types are inferred from the registry table initializers
 * and from tools/model_arch_probe.c.
 */
#ifndef WUBU_MODEL_ARCH_REGISTRY_H
#define WUBU_MODEL_ARCH_REGISTRY_H

#include <stdbool.h>
#include "wubu_model_arch.h"

typedef struct {
    const char *gguf_arch;
    wubu_arch_id_t id;
    wubu_family_t family;
    wubu_tensor_layout_t layout;
    bool supported;
    bool flag_b;
    bool flag_c;
} wubu_arch_entry_t;

const wubu_arch_entry_t *wubu_arch_registry(void);
int wubu_arch_registry_count(void);
const wubu_arch_entry_t *wubu_arch_lookup(const char *name);

#endif
