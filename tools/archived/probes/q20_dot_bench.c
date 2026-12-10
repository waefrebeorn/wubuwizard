#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
extern void dot_row_q2_0(const unsigned char *data, const float *x, long n_elems, float *out);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
int main(int argc,char**argv){
  long n = argc>1?atol(argv[1]):2304, rows = argc>2?atol(argv[2]):1152, rep = argc>3?atoi(argv[3]):20;
  size_t rb = (size_t)((n+63)/64)*18;
  unsigned char *w = malloc(rb*rows); float *x = malloc(sizeof(float)*n); float o;
  srand(7); for(size_t i=0;i<rb*rows;++i) w[i]=rand();
  for(long i=0;i<n;++i) x[i]=(float)((rand()/(double)RAND_MAX)-0.5);
  dot_row_q2_0(w,x,n,&o);
  double t0=now(); for(int r=0;r<rep;++r) for(long i=0;i<rows;++i) dot_row_q2_0(w+i*rb,x,n,&o);
  double dt=now()-t0, mac=(double)rep*rows*n;
  printf("n=%ld rows=%ld rep=%d  %.3fs  %.1f G MAC/s  (1 thr)\n", n, rows, rep, dt, mac/dt/1e9);
  return 0;
}