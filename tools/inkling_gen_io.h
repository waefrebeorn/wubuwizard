/* inkling_gen_io.h -- decls for inkling_gen_io.c (see split note there). */
#ifndef INKLING_GEN_IO_H
#define INKLING_GEN_IO_H
typedef struct { unsigned long long rd_ops, wr_ops, oth_ops, rd_bytes, wr_bytes, oth_bytes; } in2_io_t;
void emit_piece(const char *s);
int in2_io(in2_io_t *o);
unsigned long in2_faults(void);
void fault_now(unsigned long long *flt, unsigned long long *rd_bytes, unsigned long long *rd_ops);
double wall_now(void);
int pick_cmp_desc(const void *a, const void *b);
int pick_token(const float *logits, int V);
void in2_keep_workers_spinning(char **argv);
extern unsigned long long g_ws;
extern double g_t0;   /* IN2_SECONDS budget start */
extern int wubu_cuda_iq2_warm(void) __attribute__((weak));
#endif
