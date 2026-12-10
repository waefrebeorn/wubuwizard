
/* cpu_timeline.c -- when during a run are the other cores idle? Polls the child's own CPU accounting
 * (/proc/<pid>/stat utime+stime, which the kernel sums over all threads) every 20 ms and prints a
 * bar map, so a 70%-serial phase is visible in time instead of inferred from an average.
 * Build: cc -O2 -std=c11 -o cpu_timeline cpu_timeline.c
 * Use:   cpu_timeline <wall-seconds-or-0> <cmd> [args...]
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <time.h>
#include <sys/wait.h>

static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }

static double cpu_of(pid_t p){
    char path[64], buf[4096];
    snprintf(path,sizeof path,"/proc/%d/stat",(int)p);
    int fd=open(path,O_RDONLY); if(fd<0) return -1;
    ssize_t n=read(fd,buf,sizeof buf-1); close(fd); if(n<=0) return -1;
    buf[n]=0;
    char *rp=strrchr(buf,')'); if(!rp) return -1;
    /* fields after comm: state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime stime */
    long ut=0,st=0; int f=3; char *s=rp+2;
    for(int i=3;i<=14 && *s;i++){
        while(*s==' ') ++s;
        if(i==14) ut=atol(s); else if(i==15) st=atol(s);
        while(*s && *s!=' ') ++s;
        ++f;
    }
    (void)f;
    return (double)(ut+st)/100.0;   /* USER_HZ = 100 */
}

int main(int argc,char **argv){
    if(argc<2){ fprintf(stderr,"usage: %s <cmd> [args...]\n",argv[0]); return 2; }
    pid_t pid=fork();
    if(pid==0){ execvp(argv[1],argv+1); _exit(127); }
    const double t0=now(); double prev_cpu=-1, prev_t=t0;
    printf("  time   cores  bar\n");
    for(;;){
        struct timespec ts={0,20000000}; nanosleep(&ts,NULL);
        double t=now()-t0, c=cpu_of(pid);
        int st; pid_t w=waitpid(pid,&st,WNOHANG);
        if(prev_cpu>=0 && c>=0 && t>prev_t){
            double cores=(c-prev_cpu)/(t-prev_t);
            int bars=(int)(cores*8.0+0.5); if(bars>96) bars=96;
            printf("%6.2fs %5.2f  ", t, cores);
            for(int i=0;i<bars;i++) putchar('#');
            putchar('\n'); fflush(stdout);
        }
        prev_cpu=c; prev_t=t;
        if(w==pid){ printf("done at %.2fs\n",t); return 0; }
        if(t>3000) { kill(pid,9); return 1; }
    }
}
