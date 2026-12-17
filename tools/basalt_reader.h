/* basalt_reader.h - read a BASALTMF v2 .basalt model file (one load, shared).
 *
 * Layout (little-endian), from basalt/core/model_format.hpp (authoritative):
 *   [0,64KiB) FileHeader(64) + n_sections SectionEntry(128) each
 *   every section starts at a multiple of 2MiB; bytes between sections are zero
 * Sections: meta (JSON), tokenizer/<file>, dense, dense.index, experts,
 * experts.layout, gguf (non-expert tensors), engram, mtp/*, hc8, dspark/gguf,
 * vision/*.  Section bytes are opaque; access them by name.
 *
 * The file is memory-mapped read-only; sections are views into it.  SHA-256
 * per section is verified on demand (OpenSSL EVP).  One file == one load. */
#ifndef WUBU_BASALT_READER_H
#define WUBU_BASALT_READER_H

#include <stdint.h>
#include <stddef.h>

typedef struct basalt_file basalt_file;

/* Open and parse the header/section table. Returns NULL on error (bad magic,
 * version != 2, truncated table, file_bytes mismatch). */
basalt_file *basalt_open(const char *path);
void basalt_close(basalt_file *f);

int basalt_section_count(const basalt_file *f);
uint64_t basalt_file_bytes(const basalt_file *f);
const char *basalt_section_name(const basalt_file *f, int i);
uint64_t basalt_section_offset(const basalt_file *f, int i);
uint64_t basalt_section_bytes(const basalt_file *f, int i);
/* Mapped section bytes (NULL if out of range). The mapping lives as long as f. */
const uint8_t *basalt_section_data(const basalt_file *f, int i);
/* Verify this section's SHA-256 against the table. 0 ok, -1 mismatch/error. */
int basalt_section_verify_sha(const basalt_file *f, int i);
/* Verify every section (reads the whole file). Returns #verified, -1 on error. */
int basalt_verify_all(const basalt_file *f);
/* The `meta` section as NUL-terminated JSON (malloc'd; caller frees), or NULL. */
char *basalt_meta_json(const basalt_file *f);
/* Find a section by name prefix (e.g. "tokenizer/"). -1 if absent. */
int basalt_find_section(const basalt_file *f, const char *name_prefix);

#endif