/* Author1: Mahmoud Khairy, abdallm@purdue.com - 2019 */
/* Author2: Jason Shen, shen203@purdue.edu - 2019 */
/* NVBit 1.7 port with predicate register tracking */

#include <cstdarg>
#include <stdint.h>
#include <stdio.h>

#include "utils/utils.h"

/* for channel */
#include "utils/channel.hpp"

/* contains definition of the inst_trace_t structure */
#include "common.h"

/* Instrumentation function injected before each instruction.
 *
 * NVBit 1.7 constraints:
 *   - Max 24 registers (-maxrregcount=24)
 *   - No printf() or assert() allowed
 *   - Max 15 parameters when using mref_addr64 (NVBit 1.7.5 limitation on
 *     sm_86). Parameter `is_mem` was merged into `width` to fit this limit:
 *     width > 0 ↔ memory instruction.
 *
 * Predicate register info is packed into a single int32_t:
 *   bits [3:0]   = predDstReg (0-7, or 0xF for -1/none)
 *   bits [7:4]   = predSrcNum (0-5)
 *   bits [11:8]  = predSrc1 (0-7, or 0xF for -1)
 *   bits [15:12] = predSrc2
 *   bits [19:16] = predSrc3
 *   bits [23:20] = predSrc4
 *   bits [27:24] = predSrc5
 */
extern "C" __device__ __noinline__ void instrument_inst(
    int32_t pred, int32_t opcode_id, int32_t vpc,
    uint64_t addr, int32_t width,
    int32_t desReg,
    int32_t srcReg1, int32_t srcReg2, int32_t srcReg3,
    int32_t srcReg4, int32_t srcReg5,
    int32_t srcNum, int32_t pred_info_packed,
    uint64_t pchannel_dev, uint64_t ptool_state) {

  const unsigned active_mask = __activemask();
  const unsigned predicate_mask = __ballot_sync(active_mask, pred);
  const int laneid = get_laneid();
  const int first_laneid = __ffs(active_mask) - 1;

  dev_tool_state_t *ts = (dev_tool_state_t *)ptool_state;

  if (ts->stop_report) {
    if (first_laneid == laneid) {
      atomicAdd((unsigned long long *)&ts->total_dynamic_instr_counter, 1);
    }
    return;
  }

  inst_trace_t ma;

  /* width > 0 means memory instruction (is_mem merged into width) */
  if (width > 0) {
    for (int i = 0; i < 32; i++) {
      ma.addrs[i] = __shfl_sync(active_mask, addr, i);
    }
    ma.width = width;
    ma.is_mem = true;
  } else {
    ma.is_mem = false;
  }

  int4 cta = get_ctaid();
  int unique_threadId = threadIdx.z * blockDim.y * blockDim.x +
                        threadIdx.y * blockDim.x + threadIdx.x;
  ma.warpid_tb = unique_threadId / 32;

  ma.cta_id_x = cta.x;
  ma.cta_id_y = cta.y;
  ma.cta_id_z = cta.z;
  ma.warpid_sm = get_warpid();
  ma.opcode_id = opcode_id;
  ma.vpc = vpc;
  ma.GPRDst = desReg;
  ma.GPRSrcs[0] = srcReg1;
  ma.GPRSrcs[1] = srcReg2;
  ma.GPRSrcs[2] = srcReg3;
  ma.GPRSrcs[3] = srcReg4;
  ma.GPRSrcs[4] = srcReg5;
  ma.numSrcs = srcNum;
  ma.active_mask = active_mask;
  ma.predicate_mask = predicate_mask;

  /* unpack predicate info from packed int32_t */
  {
    int32_t raw = pred_info_packed;
    int32_t d = raw & 0xF; raw >>= 4;
    ma.PredDst = (d == 0xF) ? -1 : d;
    int32_t n = raw & 0xF; raw >>= 4;
    ma.numPredSrcs = n;
    for (int i = 0; i < MAX_SRC; i++) {
      int32_t s = raw & 0xF; raw >>= 4;
      ma.PredSrcs[i] = (s == 0xF) ? -1 : s;
    }
  }
  ma.sm_id = get_smid();

  /* first active lane pushes information on the channel */
  if (first_laneid == laneid) {
    ChannelDev *channel_dev = (ChannelDev *)pchannel_dev;
    channel_dev->push(&ma, sizeof(inst_trace_t));
    atomicAdd((unsigned long long *)&ts->total_dynamic_instr_counter, 1);
    atomicAdd((unsigned long long *)&ts->reported_dynamic_instr_counter, 1);
  }
}
