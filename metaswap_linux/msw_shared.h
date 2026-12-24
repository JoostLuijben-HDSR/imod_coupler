/* Memory shared by libMetaSWAP.so (Linux) and msw_host.exe (Wine). */
#include <stdint.h>
#define MAXVAR 64
#define DATA_START 65536
enum { OP_NONE, OP_INITIALIZE, OP_FINALIZE, OP_UPDATE, OP_PREPARE_TIME_STEP,
       OP_PREPARE_TIME_STEP_NOSW, OP_FINALIZE_TIME_STEP, OP_PREPARE_SOLVE, OP_SOLVE,
       OP_FINALIZE_SOLVE, OP_INIT_SW, OP_PERFORM_SW, OP_FINISH_SW, OP_GET_VERSION,
       OP_VAR_TYPE, OP_VAR_RANK, OP_VAR_SHAPE, OP_VALUE_PTR };
typedef struct {
    volatile int32_t request, answer; /* counters: request > answer means work to do */
    int32_t op, result, i1, i2, parent, pad;
    double d1;
    int64_t offset, size;
    int32_t shape[8];
    char name[1024], text[2048];
} Shared;
