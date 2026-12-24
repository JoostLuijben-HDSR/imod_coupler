/* libMetaSWAP.so: has the same functions as MetaSWAP.dll and passes every call on to
   the original MetaSWAP.dll, which runs in Wine (msw_host.exe). No MetaSWAP code here. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <libgen.h>
#include <pthread.h>
#include <pty.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "msw_shared.h"
#define EXPORT __attribute__((visibility("default")))
EXPORT int BMI_LENVARTYPE = 1000, BMI_LENVERSION = 256; /* as in MetaSWAP.dll */
#define SIZE ((int64_t)4 << 30) /* sparse, only the part that is used takes memory */
static Shared *s;
static pid_t child;
static int terminal;
static pthread_t reader;
static char file[4096];

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

/* MetaSWAP writes to the console, keep that in a file in the working directory */
static void *read_terminal(void *path) {
    char buffer[4096];
    ssize_t n;
    FILE *f = fopen((char *)path, "wb");
    while ((n = read(terminal, buffer, sizeof buffer)) > 0) if (f) { fwrite(buffer, 1, n, f); fflush(f); }
    if (f) fclose(f);
    return NULL;
}

static int start(void) {
    Dl_info info;
    static char lib[4096], here[4096], dll[4200], host[4200], log[4200];
    dladdr((void *)start, &info);
    if (!realpath(info.dli_fname, lib)) return 1;
    snprintf(here, sizeof here, "%s", dirname(lib));
    snprintf(host, sizeof host, "%s/msw_host.exe", here);
    snprintf(dll, sizeof dll, "Z:%s/MetaSWAP.dll", here);
    for (char *c = dll; *c; c++) if (*c == '/') *c = '\\';
    const char *dir = getenv("METASWAP_SHM_DIR");
    snprintf(file, sizeof file, "%s/metaswap_XXXXXX", dir ? dir : "/dev/shm");
    int fd = mkstemp(file);
    if (fd < 0 || ftruncate(fd, SIZE)) { perror("libMetaSWAP: shared memory"); return 1; }
    s = mmap(NULL, SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (s == MAP_FAILED) { perror("libMetaSWAP: shared memory"); s = NULL; unlink(file); return 1; }
    s->size = SIZE;
    s->parent = getpid();
    char cwd[4000];
    snprintf(log, sizeof log, "%s/metaswap_console.log", getcwd(cwd, sizeof cwd) ? cwd : ".");
    char wine_file[4200];
    snprintf(wine_file, sizeof wine_file, "Z:%s", file);
    const char *wine = getenv("METASWAP_WINE");
    if (!wine) wine = "wine";
    /* a pseudo terminal, without a console MetaSWAP stops */
    child = forkpty(&terminal, NULL, NULL, NULL);
    if (child == 0) { execlp(wine, wine, host, dll, wine_file, (char *)NULL); perror("wine"); _exit(127); }
    if (child < 0) return 1;
    pthread_create(&reader, NULL, read_terminal, log);
    return 0;
}

static int call(int op) {
    if (!s) return 1;
    s->op = op;
    s->result = 1;
    __sync_synchronize();
    s->request++;
    double t0 = now(), checked = t0;
    while (s->answer != s->request) {
        double t = now();
        if (t - checked > 0.05) { /* did MetaSWAP stop? */
            checked = t;
            if (child <= 0 || waitpid(child, NULL, WNOHANG) == child) {
                child = 0;
                fprintf(stderr, "libMetaSWAP: MetaSWAP stopped, see metaswap_console.log\n");
                return 1;
            }
        }
        if (t - t0 > 0.002) usleep(50); else sched_yield();
    }
    __sync_synchronize();
    return s->result;
}
static int call_name(int op, const char *name) { if (!s) return 1; snprintf(s->name, sizeof s->name, "%s", name); return call(op); }
static int call_int(int op, const int *i) { if (!s) return 1; s->i1 = *i; return call(op); }
static int call_double(int op, const double *d) { if (!s) return 1; s->d1 = *d; return call(op); }

EXPORT int initialize(const char *config) {
    int r = start() || call_name(OP_INITIALIZE, config);
    unlink(file); /* both sides have it open now, Linux removes it when they stop */
    return r;
}
EXPORT int finalize(void) {
    int r = call(OP_FINALIZE);
    if (child > 0) { waitpid(child, NULL, 0); child = 0; }
    if (terminal) { pthread_join(reader, NULL); close(terminal); terminal = 0; }
    return r;
}
EXPORT int update(void) { return call(OP_UPDATE); }
EXPORT int prepare_time_step(double *dt) { return call_double(OP_PREPARE_TIME_STEP, dt); }
EXPORT int prepare_time_step_noSW(double *dt) { return call_double(OP_PREPARE_TIME_STEP_NOSW, dt); }
EXPORT int finalize_time_step(void) { return call(OP_FINALIZE_TIME_STEP); }
EXPORT int prepare_solve(int *id) { return call_int(OP_PREPARE_SOLVE, id); }
EXPORT int solve(int *id, int *converged) { int r = call_int(OP_SOLVE, id); if (s) *converged = s->i2; return r; }
EXPORT int finalize_solve(int *id) { return call_int(OP_FINALIZE_SOLVE, id); }
EXPORT int init_sw_component(void) { return call(OP_INIT_SW); }
EXPORT int perform_sw_time_step(int *i) { return call_int(OP_PERFORM_SW, i); }
EXPORT int finish_sw_time_step(int *i) { return call_int(OP_FINISH_SW, i); }
EXPORT int get_version(char *v) { int r = call(OP_GET_VERSION); if (!r) snprintf(v, BMI_LENVERSION, "%s", s->text); return r; }
EXPORT int get_var_type(const char *name, char *v) { int r = call_name(OP_VAR_TYPE, name); if (!r) snprintf(v, BMI_LENVARTYPE, "%s", s->text); return r; }
EXPORT int get_var_rank(const char *name, int *rank) { int r = call_name(OP_VAR_RANK, name); if (!r) *rank = s->i1; return r; }
EXPORT int get_var_shape(const char *name, int *shape) {
    int rank = 0, r = get_var_rank(name, &rank) || call_name(OP_VAR_SHAPE, name);
    if (!r) memcpy(shape, s->shape, rank * sizeof(int));
    return r;
}
EXPORT int get_value_ptr(const char *name, void **p) { int r = call_name(OP_VALUE_PTR, name); if (!r) *p = (char *)s + s->offset; return r; }

/* remove the shared memory when the coupler stops */
__attribute__((destructor)) static void clean(void) { if (s) munmap(s, SIZE); }
