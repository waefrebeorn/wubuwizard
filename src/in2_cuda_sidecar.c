/* in2_cuda_sidecar.c -- the CUDA module handle and the f16 sidecar lane.
 *
 * Split out of wubu_inkling2_fwd.c, which had grown to 9,444 lines and owned this as one of nine concerns. Two things
 * live here because they are one thing: the module handle (opened once, and the reason every dlsym must name the SAME
 * module -- GetModuleHandleA used to return dlopen(NULL), the main executable, so every dispatch pointer came back NULL
 * while the library itself was fine), and the f16 sidecar lane that exists only to feed that module whole resident f16
 * tensors from a directory of *.f16 files.
 *
 * The forward keeps `LoadLibraryA` / `GetProcAddress` / `GetModuleHandleA` as one-line static inline wrappers, so the
 * ~40 call sites in the forward did not move; the state, which is what actually has to have one owner, did.
 */
#define _GNU_SOURCE 1
#include "in2_fwd_internal.h"
typedef void *HMODULE;   /* the moved lane names this type; the dlopen shim is what fills it */

#if !defined(_WIN32)
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/mman.h>
#include <sys/stat.h>

/* One handle for the whole process. Two ways of opening it produced two different objects holding the same code, and a
 * pointer obtained from one was not valid in the other. */
static void *g_cuda_mod;

void *wubu_cuda_mod(const char *p)
{
    if (g_cuda_mod) return g_cuda_mod;
    g_cuda_mod = dlopen((p && p[0]) ? p : "libwubu_cuda.so", RTLD_NOW);
    return g_cuda_mod;
}

void *wubu_cuda_proc(void *h, const char *n) { return h ? dlsym(h, n) : NULL; }

void *wubu_cuda_mod_handle(const char *n)
{
    if (g_cuda_mod) return g_cuda_mod;
    const char *e = getenv("IN2_CUDA_DLL");
    (void) n;
    return wubu_cuda_mod(e && e[0] ? e : "libwubu_cuda.so");
}

#if defined(_WIN32)
#  define IN2_PATH_SEP "\\"
#else
#  define IN2_PATH_SEP "/"
#endif

/* ---- f16 dense lane: host loader + DLL dispatch (IN2_GPU_F16). Loads each tensor's materialized f16 file
 * (dir from IN2_F16_DIR, names like idxNNNN_<tensor>.f16) once and calls wubu_cuda_resident_f16_matvec, which
 * keeps the weights resident on the card. Only whole dense tensors (elem_off==0, no "exps") take this path. */
#define IN2_F16_MAX 2048
#define IN2_F16_NLEN 96
static char  g_f16_name[IN2_F16_MAX][IN2_F16_NLEN];
static char  g_f16_path[IN2_F16_MAX][260];
static void *g_f16_buf[IN2_F16_MAX];
static long long g_f16_len[IN2_F16_MAX];
static int   g_f16_cnt = -1;      /* -1 = not scanned */
static void *g_f16_fn  = NULL;    /* wubu_cuda_resident_f16_matvec */
static void *g_f16_m_fn = NULL;   /* wubu_cuda_resident_f16_gemm (batched, M tokens) */
static int   g_f16_fn_tried = 0;

void in2_f16_scan(void)
{
    if (g_f16_cnt >= 0) return;
    g_f16_cnt = 0;
    const char *dir = getenv("IN2_F16_DIR");
    if (!dir || !dir[0]) return;
    char pat[600]; snprintf(pat, sizeof pat, "%s\\*.f16", dir);
#ifdef _WIN32
    WIN32_FIND_DATAA fd; HANDLE hd = FindFirstFileA(pat, &fd);
    if (hd == INVALID_HANDLE_VALUE) return;
    do {
        const char *cf = fd.cFileName;
#else
    (void) pat;
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de2;
    while ((de2 = readdir(dp))) {
        const char *cf = de2->d_name;
#endif
        if (cf[0] == '.' || strstr(cf, "_ref.f32")) continue;
        /* idxNNNN_<name>.f16 -> <name> */
        const char *us = strchr(cf, '_'); if (!us) continue;
        const char *nm0 = us + 1; size_t nl = strlen(nm0);
        if (nl <= 4 || strcmp(nm0 + nl - 4, ".f16") != 0) continue;
        nl -= 4;
        if (nl >= IN2_F16_NLEN || g_f16_cnt >= IN2_F16_MAX) continue;
        memcpy(g_f16_name[g_f16_cnt], nm0, nl); g_f16_name[g_f16_cnt][nl] = 0;
        snprintf(g_f16_path[g_f16_cnt], sizeof g_f16_path[0], "%s" IN2_PATH_SEP "%s", dir, cf);
        g_f16_buf[g_f16_cnt] = NULL; g_f16_len[g_f16_cnt] = 0;
        g_f16_cnt++;
#ifdef _WIN32
    } while (FindNextFileA(hd, &fd));
    FindClose(hd);
#else
    }
    closedir(dp);
#endif
    fprintf(stderr, "F16: scanned %d tensors from %s\n", g_f16_cnt, dir);
}

/* returns 0 and fills *buf/*len (cached host f16 bytes, header skipped) for a tensor name */
int in2_f16_lookup(const char *name, void **buf, long long *len)
{
    in2_f16_scan();
    for (int i = 0; i < g_f16_cnt; ++i) {
        if (strcmp(g_f16_name[i], name) != 0) continue;
        if (!g_f16_buf[i]) {
            /* mmap, not malloc+fread. Copying every sidecar into anonymous memory duplicated the whole model in
             * RAM (3 GB) and paid a full file read on first touch of each tensor; mapping lets the page cache
             * hold one copy, faults in only what is used, and lets the kernel evict under pressure. */
            int fd = open(g_f16_path[i], O_RDONLY);
            if (fd < 0) return -1;
            long long d0 = 0, d1 = 0;
            if (pread(fd, &d0, 8, 0) != 8 || pread(fd, &d1, 8, 8) != 8) { close(fd); return -1; }
            long long nb = d0 * d1 * 2;
            /* mmap offsets must be page-aligned, so map from 0 and skip the 16-byte dim header by hand. Passing 16
             * returned EINVAL for EVERY tensor, which made the lane dead while the counters still read plausibly --
             * the run then measured pure baseline and looked like "break-even". */
            void *m = mmap(NULL, (size_t) nb + 16, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (m == MAP_FAILED) return -1;
            void *b = (char *) m + 16;
            g_f16_buf[i] = b; g_f16_len[i] = nb;
        }
        *buf = g_f16_buf[i]; *len = g_f16_len[i];
        return 0;
    }
    return -1;
}

int in2_f16_dispatch(long long ident, const void *w, long long wbytes,
                            const float *x, int K, float *y, int n_out)
{
    if (!g_f16_fn_tried) {
        g_f16_fn_tried = 1;
        const char *nm = getenv("IN2_CUDA_DLL");
        HMODULE h = wubu_cuda_mod(nm && nm[0] ? nm : "wubu_cuda.dll");
        /* IN2_GPU_F16X selects the float-activation GEMV (half weights, float activations, float accumulation),
         * which measured 6.840e-07 against the double reference where the cuBLAS lane measured 1.171e-03 -- the
         * difference is the f16 rounding of the ACTIVATION, not of the weights. */
        const char *xsym = getenv("IN2_GPU_F16X") ? "wubu_cuda_resident_f16_matvec_x"
                                                 : "wubu_cuda_resident_f16_matvec";
        if (h) g_f16_fn = (void *) (size_t) wubu_cuda_proc(h, xsym);
        if (!g_f16_fn) fprintf(stderr, "F16: DLL export wubu_cuda_resident_f16_matvec not found\n");
    }
    if (!g_f16_fn) return -1;
    typedef int (*sig_t)(long long, const void *, unsigned long long, const float *, int, float *, int);
    return ((sig_t) g_f16_fn)(ident, w, (unsigned long long) wbytes, x, K, y, n_out);
}

/* Try the whole-tensor f16 GPU matvec. Returns 1 if it computed y (caller returns OK), else 0. Dense tensors
 * only (elem_off==0, no "exps"). Skips inside an OpenMP region: the DLL's shared activation scratch is not
 * thread-safe, so only the single-threaded entry may call it. */
/* BIG-CALL TRACE. The head (n_out = vocab = 201024) is ~25% of decode and never appears in the f16 trace, but the
 * existing HIT print is once-only, so silence proved nothing either way. Every gate below now reports WHY a large
 * call was declined. If NO "HEADTRY" line appears at all, the head never reaches this function and the divergence is
 * upstream in in2_matvec_quant or its caller - which is a definitive answer, not an inference. */
/* Batched sibling of in2_f16_dispatch: one cuBLAS GEMM at M tokens instead of M serial GEMVs. */
int in2_f16_dispatch_m(long long ident, const void *w, long long wbytes,
                              const float *x, int M, int K, float *y, int n_out)
{
    if (!g_f16_m_fn) {
        const char *nm = getenv("IN2_CUDA_DLL");
        HMODULE h = wubu_cuda_mod(nm && nm[0] ? nm : "wubu_cuda.dll");
        if (h) g_f16_m_fn = (void *) (size_t) wubu_cuda_proc(h, "wubu_cuda_resident_f16_gemm");
        if (!g_f16_m_fn) return -1;
    }
    typedef int (*sig_t)(long long, const void *, unsigned long long, const float *, int, int, float *, int);
    return ((sig_t) g_f16_m_fn)(ident, w, (unsigned long long) wbytes, x, M, K, y, n_out);
}

#else  /* _WIN32: no shim is built here; callers get NULL and decline. */
void *wubu_cuda_mod(const char *p) { (void) p; return NULL; }
void *wubu_cuda_proc(void *h, const char *n) { (void) h; (void) n; return NULL; }
void *wubu_cuda_mod_handle(const char *n) { (void) n; return NULL; }
#endif
