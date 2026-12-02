/* IEEE-754 half conversion for the f16 KV tier - see src/wubu_inkling2_kv_half.c */
#ifndef WUBU_INKLING2_KV_HALF_H
#define WUBU_INKLING2_KV_HALF_H

/* Widen n halves into dst (exact for every f16 value, subnormals included). */
void in2_kv_half_dec(float *dst, const unsigned short *src, int n);

/* Narrow n floats into dst with round-to-nearest-even, the IEEE default and what F16C stores. */
void in2_kv_half_enc(unsigned short *dst, const float *src, int n);

/* 1 when the host has F16C, chosen once. Exposed so a bench can label which form it measured. */
int  in2_kv_half_have_f16c(void);

#endif
