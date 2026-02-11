/* Author1: Mahmoud Khairy, abdallm@purdue.com - 2019 */
/* Author2: Jason Shen, shen203@purdue.edu - 2019 */
/* NVBit 1.7 port with predicate register tracking */

#include <stdint.h>

/* information collected in the instrumentation function and passed
 * on the channel from the GPU to the CPU */
#define MAX_SRC 5

typedef struct {
  int cta_id_x;
  int cta_id_y;
  int cta_id_z;
  int warpid_tb;
  int warpid_sm;
  int sm_id;
  int opcode_id;
  uint64_t addrs[32];
  uint32_t vpc;
  bool is_mem;
  int32_t GPRDst;
  int32_t GPRSrcs[MAX_SRC];
  int32_t numSrcs;
  int32_t width;
  uint32_t active_mask;
  uint32_t predicate_mask;
  int32_t PredDst;
  int32_t PredSrcs[MAX_SRC];
  int32_t numPredSrcs;
} inst_trace_t;

/* Device-accessible tool state — allocated via cudaMallocManaged.
 * A pointer to this struct is passed to the inject function to avoid
 * multiple uint64_t pointer arguments (saves registers). */
typedef struct {
  uint64_t total_dynamic_instr_counter;
  uint64_t reported_dynamic_instr_counter;
  bool stop_report;
} dev_tool_state_t;
