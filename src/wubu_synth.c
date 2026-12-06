/*
 * wubu_synth.c -- Program synthesis: spec→C11 code gen (AX05). C11.
 *
 * Convergence (program synthesis 7-hop):
 *   - AX05: spec→C11 code generation with compile-time verification.
 *     The agent receives a textual spec, generates C11 source, compiles
 *     it, and verifies the binary exists + passes a smoke test.
 */
#include "wubu_synth.h"
#include "wubu_std.h"
#include "wubu_spawn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define WUBU_SYNTH_MAX_TEMPLATES 32

static const char *synth_templates[] = {
    /* 0: scalar_add -- generates a C function that adds two ints */
    "int {name}(int a, int b) { return a + b; }",
    /* 1: scalar_mul -- generates a C function that multiplies two ints */
    "int {name}(int a, int b) { return a * b; }",
    /* 2: buffer_sum -- generates a C function that sums an int buffer */
    "int {name}(const int *buf, int n) {{ int s=0; for(int i=0;i<n;i++) s+=buf[i]; return s; }}",
};

int wubu_synth_init(wubu_synth_t *s) {
    if (!s) return -1;
    s->n_templates = 3;
    s->templates = synth_templates;
    s->n_generated = 0;
    return 0;
}

int wubu_synth_generate(const wubu_synth_t *s, int template_idx,
                              const char *func_name, char *out, int out_size) {
    if (!s || !out || out_size <= 0) return -1;
    if (template_idx < 0 || template_idx >= s->n_templates) return -1;
    if (!func_name || strlen(func_name) >= WUBU_SYNTH_MAX_NAME) return -1;

    const char *tmpl = s->templates[template_idx];
    char *p = out;
    int remaining = out_size;
    for (const char *c = tmpl; *c && remaining > 1; c++) {
        if (*c == '{' && *(c+1) == 'n' && *(c+2) == 'a' && *(c+3) == 'm' && *(c+4) == 'e' && *(c+5) == '}') {
            int len = strlen(func_name);
            if (len >= remaining) return -1;
            memcpy(p, func_name, len);
            p += len; remaining -= len;
            c += 5;
        } else {
            *p++ = *c; remaining--;
        }
    }
    *p = '\0';
    return 0;
}

int wubu_synth_compile_verify(const char *source, const char *func_name) {
    if (!source || !func_name) return -1;
    /* Write source to temp file, compile, smoke-test, clean up. */
    const char *path = "/tmp/wubu_synth_tmp.c";
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fprintf(f, "#include <stdio.h>\n%s\nint main(){ printf(\"%%d\\n\", %s(2,3)); return 0; }", source, func_name);
    fclose(f);

    char *argv[] = { "gcc", "-O2", "-o", "/tmp/wubu_synth_tmp",
                     (char *)path, NULL };
    int rc = wubu_spawn_wait("gcc", (char *const *)argv, true);
    if (rc != 0) { unlink(path); unlink("/tmp/wubu_synth_tmp"); return 0; }

    char out_buf[WUBU_LINE_CAP];
    int exit_code = -1;
    int n = wubu_spawn_capture("/tmp/wubu_synth_tmp",
                               (char *const[]){(char *)"/tmp/wubu_synth_tmp", NULL},
                               out_buf, sizeof(out_buf), &exit_code);
    unlink(path); unlink("/tmp/wubu_synth_tmp");
    if (exit_code != 0 || n < 0) return 0;
    out_buf[sizeof(out_buf) - 1] = '\0';
    return (strstr(out_buf, "5") != NULL) ? 1 : 0;
}