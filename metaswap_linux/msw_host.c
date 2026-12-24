/* Runs in Wine: loads the original MetaSWAP.dll and executes the calls that
   libMetaSWAP.so puts in the shared memory.
   usage: msw_host.exe <MetaSWAP.dll> <shared memory file> */
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include "msw_shared.h"
typedef int (*F0)(void);
typedef int (*F1)(void *);
typedef int (*F2)(void *, void *);
static HMODULE dll;
static Shared *s;
static struct { char *address; int64_t offset, bytes; } var[MAXVAR];
static int nvar;
static int64_t used = DATA_START;

static FARPROC function(const char *name) {
    FARPROC f = GetProcAddress(dll, name);
    if (!f) { fprintf(stderr, "msw_host: %s not found\n", name); s->result = 1; s->answer = s->request; ExitProcess(1); }
    return f;
}
static int call0(const char *f) { return ((F0)function(f))(); }
static int call1(const char *f, void *a) { return ((F1)function(f))(a); }
static int call2(const char *f, void *a, void *b) { return ((F2)function(f))(a, b); }

static void copy(int to_dll) {
    for (int i = 0; i < nvar; i++) {
        char *shared = (char *)s + var[i].offset;
        if (to_dll) memcpy(var[i].address, shared, var[i].bytes);
        else memcpy(shared, var[i].address, var[i].bytes);
    }
}

/* give a MetaSWAP array a place in the shared memory */
static int value_ptr(void) {
    char type[2048] = "";
    int32_t rank = 0, shape[8] = {0};
    char *address = NULL;
    if (call2("get_var_type", s->name, type) || call2("get_var_rank", s->name, &rank)) return 1;
    if (rank < 0 || rank > 8) return 1;
    if (rank > 0 && call2("get_var_shape", s->name, shape)) return 1;
    if (call2("get_value_ptr", s->name, &address) || !address) return 1;
    int64_t bytes = (type[0] == 'd' || type[0] == 'D') ? 8 : 4;
    for (int i = 0; i < rank; i++) if (shape[i] > 0) bytes *= shape[i];
    for (int i = 0; i < nvar; i++) {
        if (var[i].address == address && var[i].bytes == bytes) { s->offset = var[i].offset; return 0; }
        if (address < var[i].address + var[i].bytes && var[i].address < address + bytes) {
            fprintf(stderr, "msw_host: %s overlaps another array\n", s->name);
            return 1;
        }
    }
    if (nvar == MAXVAR || used + bytes > s->size) { fprintf(stderr, "msw_host: shared memory is full\n"); return 1; }
    var[nvar].address = address; var[nvar].offset = used; var[nvar].bytes = bytes;
    memcpy((char *)s + used, address, bytes);
    s->offset = used;
    used += (bytes + 4095) / 4096 * 4096;
    nvar++;
    return 0;
}

static int run(void) {
    int r;
    switch (s->op) {
    case OP_GET_VERSION: return call1("get_version", s->text);
    case OP_VAR_TYPE: return call2("get_var_type", s->name, s->text);
    case OP_VAR_RANK: return call2("get_var_rank", s->name, &s->i1);
    case OP_VAR_SHAPE: return call2("get_var_shape", s->name, s->shape);
    case OP_VALUE_PTR: return value_ptr();
    }
    copy(1);
    switch (s->op) {
    case OP_INITIALIZE: r = call1("initialize", s->name); break;
    case OP_UPDATE: r = call0("update"); break;
    case OP_PREPARE_TIME_STEP: r = call1("prepare_time_step", &s->d1); break;
    case OP_PREPARE_TIME_STEP_NOSW: r = call1("prepare_time_step_noSW", &s->d1); break;
    case OP_FINALIZE_TIME_STEP: r = call0("finalize_time_step"); break;
    case OP_PREPARE_SOLVE: r = call1("prepare_solve", &s->i1); break;
    case OP_SOLVE: r = call2("solve", &s->i1, &s->i2); break;
    case OP_FINALIZE_SOLVE: r = call1("finalize_solve", &s->i1); break;
    case OP_INIT_SW: r = call0("init_sw_component"); break;
    case OP_PERFORM_SW: r = call1("perform_sw_time_step", &s->i1); break;
    case OP_FINISH_SW: r = call1("finish_sw_time_step", &s->i1); break;
    case OP_FINALIZE: return call0("finalize"); /* the arrays may be gone afterwards */
    default: return 1;
    }
    copy(0);
    return r;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    HANDLE file = CreateFileA(argv[2], GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL);
    HANDLE map = CreateFileMappingA(file, NULL, PAGE_READWRITE, 0, 0, NULL);
    s = (Shared *)MapViewOfFile(map, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    if (!s) { fprintf(stderr, "msw_host: cannot open %s\n", argv[2]); return 2; }
    dll = LoadLibraryExA(argv[1], NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!dll) { fprintf(stderr, "msw_host: cannot load %s, error %lu\n", argv[1], GetLastError()); return 2; }
    char parent[64];
    sprintf(parent, "Z:\\proc\\%d", s->parent);
    DWORD last = GetTickCount(), checked = last;
    for (;;) {
        if (s->request == s->answer) {
            DWORD now = GetTickCount();
            if (now - checked > 2000) { /* stop when the coupler is gone */
                checked = now;
                if (GetFileAttributesA(parent) == INVALID_FILE_ATTRIBUTES) return 3;
            }
            Sleep(now - last > 5 ? 1 : 0);
            continue;
        }
        MemoryBarrier();
        int op = s->op;
        s->result = run();
        MemoryBarrier();
        s->answer = s->request;
        last = GetTickCount();
        if (op == OP_FINALIZE) return 0;
    }
}
