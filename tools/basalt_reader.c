/* basalt_reader.c - BASALTMF v2 reader (one concern: parse + map + verify). */
#include "basalt_reader.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <openssl/evp.h>

#define K_HEADER_BYTES 65536u
#define K_SECTION_ALIGN 2048ull * 1024ull
#define K_TENSOR_ALIGN 4096ull
#define K_MAX_SECTIONS ((K_HEADER_BYTES - 64) / 128)

struct section_entry {
    char name[64];
    uint64_t offset;
    uint64_t bytes;
    uint8_t sha256[32];
    uint8_t reserved[16];
};

struct basalt_file {
    uint8_t *map;          /* whole-file mapping */
    size_t map_len;
    uint64_t file_bytes;
    uint32_t n_sections;
    struct section_entry *sections; /* heap copy of the table (n_sections entries) */
};

static uint64_t rd_u64le(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
static uint32_t rd_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

basalt_file *basalt_open(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); return NULL; }
    size_t map_len = (size_t)st.st_size;
    uint8_t *map = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return NULL;

    if (memcmp(map, "BASALTMF", 8) != 0) { munmap(map, map_len); return NULL; }
    uint32_t version = rd_u32le(map + 8);
    if (version != 2) { munmap(map, map_len); return NULL; }
    uint32_t n = rd_u32le(map + 12);
    uint64_t fbytes = rd_u64le(map + 16);
    if (fbytes != map_len || n == 0 || n > K_MAX_SECTIONS) { munmap(map, map_len); return NULL; }

    basalt_file *f = calloc(1, sizeof(*f));
    if (!f) { munmap(map, map_len); return NULL; }
    f->map = map; f->map_len = map_len; f->file_bytes = fbytes; f->n_sections = n;
    f->sections = calloc(n, sizeof(struct section_entry));
    if (!f->sections) { free(f); munmap(map, map_len); return NULL; }
    memcpy(f->sections, map + 64, (size_t)n * sizeof(struct section_entry));
    return f;
}

void basalt_close(basalt_file *f) {
    if (!f) return;
    if (f->map) munmap(f->map, f->map_len);
    free(f->sections);
    free(f);
}

int basalt_section_count(const basalt_file *f) { return f ? (int)f->n_sections : 0; }
uint64_t basalt_file_bytes(const basalt_file *f) { return f ? f->file_bytes : 0; }
const char *basalt_section_name(const basalt_file *f, int i) {
    return (f && i >= 0 && i < (int)f->n_sections) ? f->sections[i].name : NULL;
}
uint64_t basalt_section_offset(const basalt_file *f, int i) {
    return (f && i >= 0 && i < (int)f->n_sections) ? f->sections[i].offset : 0;
}
uint64_t basalt_section_bytes(const basalt_file *f, int i) {
    return (f && i >= 0 && i < (int)f->n_sections) ? f->sections[i].bytes : 0;
}
const uint8_t *basalt_section_data(const basalt_file *f, int i) {
    if (!f || i < 0 || i >= (int)f->n_sections) return NULL;
    uint64_t off = f->sections[i].offset, len = f->sections[i].bytes;
    if (off + len > f->map_len) return NULL;
    return f->map + off;
}

int basalt_section_verify_sha(const basalt_file *f, int i) {
    if (!f || i < 0 || i >= (int)f->n_sections) return -1;
    const uint8_t *data = basalt_section_data(f, i);
    if (!data) return -1;
    uint8_t digest[32];
    unsigned int dlen = 0;
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) return -1;
    int ok = EVP_DigestInit_ex(ctx, EVP_sha256(), NULL) == 1
          && EVP_DigestUpdate(ctx, data, f->sections[i].bytes) == 1
          && EVP_DigestFinal_ex(ctx, digest, &dlen) == 1;
    EVP_MD_CTX_free(ctx);
    if (!ok || dlen != 32) return -1;
    return memcmp(digest, f->sections[i].sha256, 32) == 0 ? 0 : -1;
}

int basalt_verify_all(const basalt_file *f) {
    if (!f) return -1;
    int ok = 0;
    for (uint32_t i = 0; i < f->n_sections; i++)
        if (basalt_section_verify_sha(f, (int)i) == 0) ok++;
    return (ok == (int)f->n_sections) ? (int)ok : -1;
}

char *basalt_meta_json(const basalt_file *f) {
    if (!f) return NULL;
    int i = basalt_find_section(f, "meta");
    if (i < 0) return NULL;
    uint64_t len = basalt_section_bytes(f, i);
    const uint8_t *data = basalt_section_data(f, i);
    if (!data) return NULL;
    char *s = malloc(len + 1);
    if (!s) return NULL;
    memcpy(s, data, len);
    s[len] = 0;
    return s;
}

int basalt_find_section(const basalt_file *f, const char *prefix) {
    if (!f || !prefix) return -1;
    for (uint32_t i = 0; i < f->n_sections; i++)
        if (strncmp(f->sections[i].name, prefix, strlen(prefix)) == 0) return (int)i;
    return -1;
}