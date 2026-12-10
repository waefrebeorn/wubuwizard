/* vmpeak.c - run a command and report its address-space peak, because that is what the OOM killer sees.
 *
 * The engine died on a 3840-token prefill at total-vm 824 GB with only 2.6 GB of anonymous RSS, so the figure that
 * matters is VmPeak, not RSS: RSS says the process was small, the cgroup charged it for a reservation it never touched.
 * /usr/bin/time reports maximum RSS and cannot answer this. VmPeak is a kernel-maintained high-water mark, so sampling
 * it slowly is exact -- no instrumentation in the target, no LD_PRELOAD, no fork storm that steals the target's CPU.
 *
 *   tools/vmpeak ./gen_fast 1 371 151451 149879
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <sys/resource.h>

static long read_kb(int pid, const char *key)
{
    char path[64], buf[8192];
    snprintf(path, sizeof path, "/proc/%d/status", pid);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    ssize_t n = read(fd, buf, sizeof buf - 1);
    close(fd);
    if (n <= 0) return -1;
    buf[n] = 0;
    char *p = strstr(buf, key);
    if (!p) return -1;
    return strtol(p + strlen(key), NULL, 10);
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: vmpeak CMD [ARGS...]\n"); return 2; }
    pid_t pid = fork();
    if (pid == 0) { execvp(argv[1], argv + 1); _exit(127); }
    if (pid < 0) { perror("fork"); return 2; }

    long vmpeak = 0, rsspeak = 0;
    int status = 0;
    for (;;) {
        int w = waitpid(pid, &status, WNOHANG);
        if (w == pid) break;
        if (w < 0) break;
        long v = read_kb(pid, "VmPeak:");
        long r = read_kb(pid, "VmRSS:");
        if (v > vmpeak) vmpeak = v;
        if (r > rsspeak) rsspeak = r;
        usleep(200000);   /* VmPeak is monotonic; 5 Hz is plenty and costs no CPU worth measuring */
    }
    fprintf(stderr, "VMPEAK vmpeak=%.1f MB rsspeak=%.1f MB exit=%d\n",
            vmpeak / 1024.0, rsspeak / 1024.0,
            WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return 0;
}
