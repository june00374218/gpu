/* Author1: Mahmoud Khairy, abdallm@purdue.com - 2019 */
/* Author2: Jason Shen, shen203@purdue.edu - 2019 */
/* NVBit 1.7 port with predicate register tracking */

#include <algorithm>
#include <bitset>
#include <inttypes.h>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <stdint.h>
#include <stdio.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

/* every tool needs to include this once */
#include "nvbit_tool.h"

/* nvbit interface file */
#include "nvbit.h"

/* for channel */
#include "utils/channel.hpp"

/* contains definition of the inst_trace_t structure */
#include "common.h"

#define TRACER_VERSION "4"

/* Channel used to communicate from GPU to CPU receiving thread */
#define CHANNEL_SIZE (1l << 20)

/* ---- NVBit 1.7 per-context state ---- */
enum class RecvThreadState { WORKING, STOP, FINISHED };

struct CTXstate {
  int id;
  ChannelDev *channel_dev;
  ChannelHost channel_host;
  volatile RecvThreadState recv_thread_done = RecvThreadState::STOP;
  volatile bool recv_thread_receiving = false;
  dev_tool_state_t *tool_state;  /* cudaMallocManaged */
};

/* lock */
pthread_mutex_t mutex;

/* map to store context state */
std::unordered_map<CUcontext, CTXstate *> ctx_state_map;

/* skip flag used to avoid re-entry on the nvbit_callback when issuing
 * flush_channel kernel call */
bool skip_flag = false;
uint32_t instr_begin_interval = 0;
uint32_t instr_end_interval = UINT32_MAX;
int verbose = 0;
int enable_compress = 1;
int print_core_id = 0;
int exclude_pred_off = 1;
int active_from_start = 1;
/* used to select region of interest when active from start is 0 */
bool active_region = true;

/* Should we terminate the program once we are done tracing? */
int terminate_after_limit_number_of_kernels_reached = 0;
int user_defined_folders = 0;

/* opcode to id map and reverse map  */
std::map<std::string, int> opcode_to_id_map;
std::map<int, std::string> id_to_opcode_map;

std::string cwd = getcwd(NULL,0);
std::string traces_location = cwd + "/traces/";
std::string kernelslist_location = cwd + "/traces/kernelslist";
std::string stats_location = cwd + "/traces/stats.csv";

/* kernel instruction counter, updated by the GPU */
uint64_t dynamic_kernel_limit_start =
    0;                                 // 0 means start from the begging kernel
uint64_t dynamic_kernel_limit_end = 0; // 0 means no limit

enum address_format { list_all = 0, base_stride = 1, base_delta = 2 };

void nvbit_at_init() {
  setenv("CUDA_MANAGED_FORCE_DEVICE_ALLOC", "1", 1);
  GET_VAR_INT(
      instr_begin_interval, "INSTR_BEGIN", 0,
      "Beginning of the instruction interval where to apply instrumentation");
  GET_VAR_INT(instr_end_interval, "INSTR_END", UINT32_MAX,
              "End of the instruction interval where to apply instrumentation");
  GET_VAR_INT(exclude_pred_off, "EXCLUDE_PRED_OFF", 1,
              "Exclude predicated off instruction from count");
  GET_VAR_INT(dynamic_kernel_limit_end, "DYNAMIC_KERNEL_LIMIT_END", 0,
              "Limit of the number kernel to be printed, 0 means no limit");
  GET_VAR_INT(dynamic_kernel_limit_start, "DYNAMIC_KERNEL_LIMIT_START", 0,
              "start to report kernel from this kernel id, 0 means starts from "
              "the beginning, i.e. first kernel");
  GET_VAR_INT(
         active_from_start, "ACTIVE_FROM_START", 1,
         "Start instruction tracing from start or wait for cuProfilerStart "
         "and cuProfilerStop. If set to 0, DYNAMIC_KERNEL_LIMIT options have no effect");
  GET_VAR_INT(verbose, "TOOL_VERBOSE", 0, "Enable verbosity inside the tool");
  GET_VAR_INT(enable_compress, "TOOL_COMPRESS", 1, "Enable traces compression");
  GET_VAR_INT(print_core_id, "TOOL_TRACE_CORE", 0,
              "write the core id in the traces");
  GET_VAR_INT(terminate_after_limit_number_of_kernels_reached, "TERMINATE_UPON_LIMIT", 0, 
              "Stop the process once the current kernel > DYNAMIC_KERNEL_LIMIT_END");
  GET_VAR_INT(user_defined_folders, "USER_DEFINED_FOLDERS", 0, "Uses the user defined "
              "folder TRACES_FOLDER path environment");
  std::string pad(100, '-');
  printf("%s\n", pad.c_str());

  if (active_from_start == 0) {
    active_region = false;
  }

  /* set mutex as recursive */
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&mutex, &attr);
}

/* Set used to avoid re-instrumenting the same functions multiple times */
std::unordered_set<CUfunction> already_instrumented;

/* instrument each memory instruction adding a call to the above instrumentation
 * function */
void instrument_function_if_needed(CUcontext ctx, CUfunction func) {
  assert(ctx_state_map.find(ctx) != ctx_state_map.end());
  CTXstate *ctx_state = ctx_state_map[ctx];

  std::vector<CUfunction> related_functions =
      nvbit_get_related_functions(ctx, func);

  /* add kernel itself to the related function vector */
  related_functions.push_back(func);

  /* iterate on function */
  for (auto f : related_functions) {
    /* "recording" function was instrumented, if set insertion failed
     * we have already encountered this function */
    if (!already_instrumented.insert(f).second) {
      continue;
    }

    const std::vector<Instr *> &instrs = nvbit_get_instrs(ctx, f);
    if (verbose) {
      printf("Inspecting function %s at address 0x%lx\n",
             nvbit_get_func_name(ctx, f), nvbit_get_func_addr(ctx, f));
    }

    uint32_t cnt = 0;
    /* iterate on all the static instructions in the function */
    for (auto instr : instrs) {
      if (cnt < instr_begin_interval || cnt >= instr_end_interval) {
        cnt++;
        continue;
      }

      if (verbose) {
        instr->printDecoded();
      }

      if (opcode_to_id_map.find(instr->getOpcode()) == opcode_to_id_map.end()) {
        int opcode_id = opcode_to_id_map.size();
        opcode_to_id_map[instr->getOpcode()] = opcode_id;
        id_to_opcode_map[opcode_id] = instr->getOpcode();
      }

      int opcode_id = opcode_to_id_map[instr->getOpcode()];

      /* --- operand analysis --- */
      int src_oprd[MAX_SRC];
      int srcNum = 0;
      int dst_oprd = -1;
      int mem_oper_idx = -1;

      /* predicate operand analysis */
      int pred_dst = -1;
      int pred_src[MAX_SRC];
      int predSrcNum = 0;
      for (int i = 0; i < MAX_SRC; i++) pred_src[i] = -1;

      /* find dst reg: handle special case if oprd[0] is mem (store/RED) */
      if (instr->getNumOperands() > 0) {
        const InstrType::operand_t *op0 = instr->getOperand(0);
        if (op0->type == InstrType::OperandType::REG) {
          dst_oprd = op0->u.reg.num;
        } else if (op0->type == InstrType::OperandType::MREF) {
          src_oprd[srcNum++] = op0->u.mref.ra_num;
          mem_oper_idx = 0;
        } else if (op0->type == InstrType::OperandType::PRED) {
          pred_dst = op0->u.reg.num;
        }
      }

      /* find src regs, mem, and predicates (operands 1..N) */
      for (int i = 1; i < instr->getNumOperands(); i++) {
        const InstrType::operand_t *op = instr->getOperand(i);
        if (op->type == InstrType::OperandType::MREF) {
          if (srcNum < MAX_SRC) {
            src_oprd[srcNum++] = op->u.mref.ra_num;
          }
          if (mem_oper_idx == -1) mem_oper_idx = 0;
        } else if (op->type == InstrType::OperandType::REG) {
          if (srcNum < MAX_SRC) {
            src_oprd[srcNum++] = op->u.reg.num;
          }
        } else if (op->type == InstrType::OperandType::PRED) {
          if (predSrcNum < MAX_SRC) {
            pred_src[predSrcNum++] = op->u.reg.num;
          }
        }
      }

      /* pack predicate info: bits[3:0]=dst, [7:4]=srcNum,
       * [11:8]..[27:24]=src1..src5; 0xF means -1/none */
      int32_t pred_packed = 0;
      pred_packed |= (pred_dst >= 0 ? (pred_dst & 0xF) : 0xF);
      pred_packed |= ((predSrcNum & 0xF) << 4);
      for (int i = 0; i < MAX_SRC; i++) {
        int32_t v = (i < predSrcNum && pred_src[i] >= 0) ?
                    (pred_src[i] & 0xF) : 0xF;
        pred_packed |= (v << (8 + i * 4));
      }

      /* --- insert instrumentation call (15 params max due to NVBit 1.7
       * mref_addr64 limit on sm_86) --- */
      nvbit_insert_call(instr, "instrument_inst", IPOINT_BEFORE);

      /* 1. pass predicate value */
      nvbit_add_call_arg_guard_pred_val(instr);

      /* 2. send opcode id */
      nvbit_add_call_arg_const_val32(instr, opcode_id);

      /* 3. send vpc (instruction offset) */
      nvbit_add_call_arg_const_val32(instr, (int)instr->getOffset());

      /* 4. mem address (mref_addr64 for mem, const 0 for non-mem) */
      /* 5. width (>0 for mem instructions, 0 for non-mem; replaces is_mem) */
      if (mem_oper_idx >= 0) {
        nvbit_add_call_arg_mref_addr64(instr, 0);
        nvbit_add_call_arg_const_val32(instr, (int)instr->getSize());
      } else {
        nvbit_add_call_arg_const_val64(instr, 0);
        nvbit_add_call_arg_const_val32(instr, 0);
      }

      /* 6. dst reg */
      nvbit_add_call_arg_const_val32(instr, dst_oprd);

      /* 7-11. src regs */
      for (int i = 0; i < srcNum; i++) {
        nvbit_add_call_arg_const_val32(instr, src_oprd[i]);
      }
      for (int i = srcNum; i < MAX_SRC; i++) {
        nvbit_add_call_arg_const_val32(instr, -1);
      }

      /* 12. src count */
      nvbit_add_call_arg_const_val32(instr, srcNum);

      /* 13. predicate packed info */
      nvbit_add_call_arg_const_val32(instr, pred_packed);

      /* 14. pointer to channel_dev */
      nvbit_add_call_arg_const_val64(instr, (uint64_t)ctx_state->channel_dev);

      /* 15. pointer to tool_state */
      nvbit_add_call_arg_const_val64(instr, (uint64_t)ctx_state->tool_state);

      cnt++;
    }
  }
}

__global__ void flush_channel(ChannelDev *ch_dev) {
  /* push memory access with negative cta id to communicate the kernel is
   * completed */
  inst_trace_t ma;
  ma.cta_id_x = -1;
  ch_dev->push(&ma, sizeof(inst_trace_t));

  /* flush channel */
  ch_dev->flush();
}

static FILE *resultsFile = NULL;
static FILE *kernelsFile = NULL;
static FILE *statsFile = NULL;
static int kernelid = 1;
static bool first_call = true;

unsigned old_total_insts = 0;
unsigned old_total_reported_insts = 0;

void nvbit_at_cuda_event(CUcontext ctx, int is_exit, nvbit_api_cuda_t cbid,
                         const char *name, void *params, CUresult *pStatus) {

  if (skip_flag)
    return;

  assert(ctx_state_map.find(ctx) != ctx_state_map.end());
  CTXstate *ctx_state = ctx_state_map[ctx];

  if (first_call == true) {

    first_call = false;

    if (mkdir("traces", S_IRWXU | S_IRWXG | S_IROTH | S_IXOTH) == -1) {
      if (errno == EEXIST) {
        // alredy exists
      } else {
        // something else
        std::cout << "cannot create folder error:" << strerror(errno)
                  << std::endl;
        return;
      }
    }

    if (active_from_start && !dynamic_kernel_limit_start || dynamic_kernel_limit_start == 1)
      active_region = true;
    else {
      if (active_from_start)
        active_region = false;
    }
    
    if(user_defined_folders == 1)
    {
      std::string usr_folder = std::getenv("TRACES_FOLDER");
      std::string temp_traces_location = usr_folder;
      std::string temp_kernelslist_location = usr_folder + "/kernelslist";
      std::string temp_stats_location = usr_folder + "/stats.csv";
      traces_location.resize(temp_traces_location.size());
      kernelslist_location.resize(temp_kernelslist_location.size());
      stats_location.resize(temp_stats_location.size());
      traces_location.replace(traces_location.begin(), traces_location.end(),temp_traces_location);
      kernelslist_location.replace(kernelslist_location.begin(), kernelslist_location.end(),temp_kernelslist_location);
      stats_location.replace(stats_location.begin(), stats_location.end(),temp_stats_location);
      printf("\n Traces location is %s \n", traces_location.c_str());
      printf("Kernelslist location is %s \n", kernelslist_location.c_str());
      printf("Stats location is %s \n", stats_location.c_str());
    }

    kernelsFile = fopen(kernelslist_location.c_str(), "w");
    statsFile = fopen(stats_location.c_str(), "w");
    fprintf(statsFile,
            "kernel id, kernel mangled name, grid_dimX, grid_dimY, grid_dimZ, "
            "#blocks, block_dimX, block_dimY, block_dimZ, #threads, "
            "total_insts, total_reported_insts\n");
    fclose(statsFile);
  }

  if (cbid == API_CUDA_cuMemcpyHtoD_v2) {
    if (!is_exit) {
      cuMemcpyHtoD_v2_params *p = (cuMemcpyHtoD_v2_params *)params;
      char buffer[1024];
      kernelsFile = fopen(kernelslist_location.c_str(), "a");
      sprintf(buffer, "MemcpyHtoD,0x%016lx,%lld", p->dstDevice, p->ByteCount);
      fprintf(kernelsFile, buffer);
      fprintf(kernelsFile, "\n");
      fclose(kernelsFile);
    }

  } else if (cbid == API_CUDA_cuLaunchKernel_ptsz ||
             cbid == API_CUDA_cuLaunchKernel) {
    cuLaunchKernel_params *p = (cuLaunchKernel_params *)params;

    if (!is_exit) {

      if (active_from_start && dynamic_kernel_limit_start && kernelid == dynamic_kernel_limit_start)
        active_region = true;

      if (terminate_after_limit_number_of_kernels_reached && dynamic_kernel_limit_end != 0 && kernelid > dynamic_kernel_limit_end)
      {
        exit(0);
      }

      int nregs;
      CUDA_SAFECALL(
          cuFuncGetAttribute(&nregs, CU_FUNC_ATTRIBUTE_NUM_REGS, p->f));

      int shmem_static_nbytes;
      CUDA_SAFECALL(cuFuncGetAttribute(
          &shmem_static_nbytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, p->f));

      int binary_version;
      CUDA_SAFECALL(cuFuncGetAttribute(&binary_version,
                                       CU_FUNC_ATTRIBUTE_BINARY_VERSION, p->f));

      instrument_function_if_needed(ctx, p->f);

      if (active_region) {
        nvbit_enable_instrumented(ctx, p->f, true);
        ctx_state->tool_state->stop_report = false;
      } else {
        nvbit_enable_instrumented(ctx, p->f, false);
        ctx_state->tool_state->stop_report = true;
      }

      char buffer[1024];
      sprintf(buffer, std::string(traces_location+"/kernel-%d.trace").c_str(), kernelid);

      if (!ctx_state->tool_state->stop_report) {
        resultsFile = fopen(buffer, "w");

        printf("Writing results to %s\n", buffer);

        fprintf(resultsFile, "-kernel name = %s\n",
                nvbit_get_func_name(ctx, p->f, true));
        fprintf(resultsFile, "-kernel id = %d\n", kernelid);
        fprintf(resultsFile, "-grid dim = (%d,%d,%d)\n", p->gridDimX,
                p->gridDimY, p->gridDimZ);
        fprintf(resultsFile, "-block dim = (%d,%d,%d)\n", p->blockDimX,
                p->blockDimY, p->blockDimZ);
        fprintf(resultsFile, "-shmem = %d\n",
                shmem_static_nbytes + p->sharedMemBytes);
        fprintf(resultsFile, "-nregs = %d\n", nregs);
        fprintf(resultsFile, "-binary version = %d\n", binary_version);
        fprintf(resultsFile, "-cuda stream id = %lu\n", (uint64_t)p->hStream);
        fprintf(resultsFile, "-shmem base_addr = 0x%016lx\n",
                (uint64_t)nvbit_get_shmem_base_addr(ctx));
        fprintf(resultsFile, "-local mem base_addr = 0x%016lx\n",
                (uint64_t)nvbit_get_local_mem_base_addr(ctx));
        fprintf(resultsFile, "-nvbit version = %s\n", NVBIT_VERSION);
        fprintf(resultsFile, "-accelsim tracer version = %s\n", TRACER_VERSION);
        fprintf(resultsFile, "\n");

        fprintf(resultsFile,
                "#traces format = threadblock_x threadblock_y threadblock_z "
                "warpid_tb PC mask dest_num [reg_dests] opcode src_num "
                "[reg_srcs] mem_width [adrrescompress?] [mem_addresses]\n");
        fprintf(resultsFile, "\n");
      }

      kernelsFile = fopen(kernelslist_location.c_str(), "a");
      // This will be a relative path to the traces file
      sprintf(buffer,"kernel-%d.trace", kernelid);
      if (!ctx_state->tool_state->stop_report) {
        fprintf(kernelsFile, buffer);
        fprintf(kernelsFile, "\n");
      }
      fclose(kernelsFile);

      statsFile = fopen(stats_location.c_str(), "a");
      unsigned blocks = p->gridDimX * p->gridDimY * p->gridDimZ;
      unsigned threads = p->blockDimX * p->blockDimY * p->blockDimZ;

      fprintf(statsFile, "%s, %s, %d, %d, %d, %d, %d, %d, %d, %d, ", buffer,
              nvbit_get_func_name(ctx, p->f, true), p->gridDimX, p->gridDimY,
              p->gridDimZ, blocks, p->blockDimX, p->blockDimY, p->blockDimZ,
              threads);

      fclose(statsFile);

      kernelid++;
      ctx_state->recv_thread_receiving = true;

    } else {
      /* make sure current kernel is completed */
      cudaDeviceSynchronize();
      {
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
          fprintf(stderr, "CUDA error after kernel sync: %s (%d)\n",
                  cudaGetErrorString(err), (int)err);
        }
        assert(err == cudaSuccess);
      }

      /* make sure we prevent re-entry on the nvbit_callback when issuing
       * the flush_channel kernel */
      skip_flag = true;

      /* issue flush of channel so we are sure all the memory accesses
       * have been pushed */
      flush_channel<<<1, 1>>>(ctx_state->channel_dev);
      cudaDeviceSynchronize();
      {
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
          fprintf(stderr, "CUDA error after flush_channel: %s (%d)\n",
                  cudaGetErrorString(err), (int)err);
        }
        assert(err == cudaSuccess);
      }

      /* unset the skip flag */
      skip_flag = false;

      /* wait here until the receiving thread has not finished with the
       * current kernel */
      while (ctx_state->recv_thread_receiving) {
        pthread_yield();
      }

      unsigned total_insts_per_kernel =
          ctx_state->tool_state->total_dynamic_instr_counter - old_total_insts;
      old_total_insts = ctx_state->tool_state->total_dynamic_instr_counter;

      unsigned reported_insts_per_kernel =
          ctx_state->tool_state->reported_dynamic_instr_counter - old_total_reported_insts;
      old_total_reported_insts = ctx_state->tool_state->reported_dynamic_instr_counter;

      statsFile = fopen(stats_location.c_str(), "a");
      fprintf(statsFile, "%d,%d", total_insts_per_kernel,
              reported_insts_per_kernel);
      fprintf(statsFile, "\n");
      fclose(statsFile);

      if (!ctx_state->tool_state->stop_report)
        fclose(resultsFile);

      if (active_from_start && dynamic_kernel_limit_end && kernelid > dynamic_kernel_limit_end)
        active_region = false;
    }
  } else if (cbid == API_CUDA_cuProfilerStart && is_exit) {
      if (!active_from_start) {
        active_region = true;
      }
  } else if (cbid == API_CUDA_cuProfilerStop && is_exit) {
      if (!active_from_start) {
        active_region = false;
      }
  }
}

bool is_number(const std::string &s) {
  std::string::const_iterator it = s.begin();
  while (it != s.end() && std::isdigit(*it))
    ++it;
  return !s.empty() && it == s.end();
}

unsigned get_datawidth_from_opcode(const std::vector<std::string> &opcode) {
  for (unsigned i = 0; i < opcode.size(); ++i) {
    if (is_number(opcode[i])) {
      return (std::stoi(opcode[i], NULL) / 8);
    } else if (opcode[i][0] == 'U' && is_number(opcode[i].substr(1))) {
      // handle the U* case
      unsigned bits;
      sscanf(opcode[i].c_str(), "U%u", &bits);
      return bits / 8;
    }
  }

  return 4; // default is 4 bytes
}

bool check_opcode_contain(const std::vector<std::string> &opcode,
                          std::string param) {
  for (unsigned i = 0; i < opcode.size(); ++i)
    if (opcode[i] == param)
      return true;

  return false;
}

bool base_stride_compress(const uint64_t *addrs, const std::bitset<32> &mask,
                          uint64_t &base_addr, int &stride) {

  // calulcate the difference between addresses
  // write cosnsctive addresses with constant stride in a more
  // compressed way (i.e. start adress and stride)
  bool const_stride = true;
  bool first_bit1_found = false;
  bool last_bit1_found = false;

  for (int s = 0; s < 32; s++) {
    if (mask.test(s) && !first_bit1_found) {
      first_bit1_found = true;
      base_addr = addrs[s];
      if (s < 31 && mask.test(s + 1))
        stride = addrs[s + 1] - addrs[s];
      else {
        const_stride = false;
        break;
      }
    } else if (first_bit1_found && !last_bit1_found) {
      if (mask.test(s)) {
        if (stride != addrs[s] - addrs[s - 1]) {
          const_stride = false;
          break;
        }
      } else
        last_bit1_found = true;
    } else if (last_bit1_found) {
      if (mask.test(s)) {
        const_stride = false;
        break;
      }
    }
  }

  return const_stride;
}

void base_delta_compress(const uint64_t *addrs, const std::bitset<32> &mask,
                         uint64_t &base_addr, std::vector<long long> &deltas) {

  // save the delta from the previous address
  bool first_bit1_found = false;
  uint64_t last_address = 0;
  for (int s = 0; s < 32; s++) {
    if (mask.test(s) && !first_bit1_found) {
      base_addr = addrs[s];
      first_bit1_found = true;
      last_address = addrs[s];
    } else if (mask.test(s) && first_bit1_found) {
      deltas.push_back(addrs[s] - last_address);
      last_address = addrs[s];
    }
  }
}

void *recv_thread_fun(void *args) {
  CUcontext ctx = (CUcontext)args;

  pthread_mutex_lock(&mutex);
  assert(ctx_state_map.find(ctx) != ctx_state_map.end());
  CTXstate *ctx_state = ctx_state_map[ctx];
  ChannelHost *ch_host = &ctx_state->channel_host;
  pthread_mutex_unlock(&mutex);

  char *recv_buffer = (char *)malloc(CHANNEL_SIZE);

  while (ctx_state->recv_thread_done == RecvThreadState::WORKING) {
    uint32_t num_recv_bytes = 0;
    if (ctx_state->recv_thread_receiving &&
        (num_recv_bytes = ch_host->recv(recv_buffer, CHANNEL_SIZE)) > 0) {
      uint32_t num_processed_bytes = 0;
      while (num_processed_bytes < num_recv_bytes) {
        inst_trace_t *ma = (inst_trace_t *)&recv_buffer[num_processed_bytes];

        /* when we get this cta_id_x it means the kernel has completed */
        if (ma->cta_id_x == -1) {
          ctx_state->recv_thread_receiving = false;
          break;
        }

        fprintf(resultsFile, "%d ", ma->cta_id_x);
        fprintf(resultsFile, "%d ", ma->cta_id_y);
        fprintf(resultsFile, "%d ", ma->cta_id_z);
        fprintf(resultsFile, "%d ", ma->warpid_tb);
        if (print_core_id) {
          fprintf(resultsFile, "%d ", ma->sm_id);
          fprintf(resultsFile, "%d ", ma->warpid_sm);
        }
        fprintf(resultsFile, "%04x ", ma->vpc); // Print the virtual PC
        fprintf(resultsFile, "%08x ", ma->active_mask & ma->predicate_mask);

        // Print predicate register info (v4 format)
        if (ma->PredDst >= 0)
          fprintf(resultsFile, "P%d ", ma->PredDst);
        else
          fprintf(resultsFile, "-1 ");

        unsigned pred_src_count = 0;
        for (int s = 0; s < MAX_SRC; s++)
          if (ma->PredSrcs[s] >= 0)
            pred_src_count++;
        fprintf(resultsFile, "%d ", pred_src_count);
        for (int s = 0; s < MAX_SRC; s++)
          if (ma->PredSrcs[s] >= 0)
            fprintf(resultsFile, "P%d ", ma->PredSrcs[s]);

        if (ma->GPRDst >= 0) {
          fprintf(resultsFile, "1 ");
          fprintf(resultsFile, "R%d ", ma->GPRDst);
        } else
          fprintf(resultsFile, "0 ");

        // Print the opcode.
        fprintf(resultsFile, "%s ", id_to_opcode_map[ma->opcode_id].c_str());
        unsigned src_count = 0;
        for (int s = 0; s < MAX_SRC; s++) // GPR srcs count.
          if (ma->GPRSrcs[s] >= 0)
            src_count++;
        fprintf(resultsFile, "%d ", src_count);

        for (int s = 0; s < MAX_SRC; s++) // GPR srcs.
          if (ma->GPRSrcs[s] >= 0)
            fprintf(resultsFile, "R%d ", ma->GPRSrcs[s]);

        // print addresses
        std::bitset<32> mask(ma->active_mask & ma->predicate_mask);
        if (ma->is_mem) {
          std::istringstream iss(id_to_opcode_map[ma->opcode_id]);
          std::vector<std::string> tokens;
          std::string token;
          while (std::getline(iss, token, '.')) {
            if (!token.empty())
              tokens.push_back(token);
          }
          fprintf(resultsFile, "%d ", get_datawidth_from_opcode(tokens));

          bool base_stride_success = false;
          uint64_t base_addr = 0;
          int stride = 0;
          std::vector<long long> deltas;

          if (enable_compress) {
            // try base+stride format
            base_stride_success =
                base_stride_compress(ma->addrs, mask, base_addr, stride);
            if (!base_stride_success) {
              // if base+stride fails, try base+delta format
              base_delta_compress(ma->addrs, mask, base_addr, deltas);
            }
          }

          if (base_stride_success && enable_compress) {
            // base + stride format
            fprintf(resultsFile, "%u 0x%llx %d ", address_format::base_stride,
                    base_addr, stride);
          } else if (!base_stride_success && enable_compress) {
            // base + delta format
            fprintf(resultsFile, "%u 0x%llx ", address_format::base_delta,
                    base_addr);
            for (int s = 0; s < (int)deltas.size(); s++) {
              fprintf(resultsFile, "%lld ", deltas[s]);
            }
          } else {
            // list all the addresses
            fprintf(resultsFile, "%u ", address_format::list_all);
            for (int s = 0; s < 32; s++) {
              if (mask.test(s))
                fprintf(resultsFile, "0x%016lx ", ma->addrs[s]);
            }
          }
        } else {
          fprintf(resultsFile, "0 ");
        }

        fprintf(resultsFile, "\n");

        num_processed_bytes += sizeof(inst_trace_t);
      }
    }
  }
  free(recv_buffer);
  ctx_state->recv_thread_done = RecvThreadState::FINISHED;
  return NULL;
}

void init_context_state(CUcontext ctx) {
  CTXstate *ctx_state = ctx_state_map[ctx];
  ctx_state->recv_thread_done = RecvThreadState::WORKING;

  /* allocate channel_dev and tool_state via cudaMallocManaged */
  cudaMallocManaged(&ctx_state->channel_dev, sizeof(ChannelDev));
  cudaMallocManaged(&ctx_state->tool_state, sizeof(dev_tool_state_t));
  ctx_state->tool_state->total_dynamic_instr_counter = 0;
  ctx_state->tool_state->reported_dynamic_instr_counter = 0;
  ctx_state->tool_state->stop_report = false;

  ctx_state->channel_host.init((int)ctx_state_map.size() - 1, CHANNEL_SIZE,
                               ctx_state->channel_dev, recv_thread_fun, ctx);
  nvbit_set_tool_pthread(ctx_state->channel_host.get_thread());
}

void nvbit_at_ctx_init(CUcontext ctx) {
  pthread_mutex_lock(&mutex);
  assert(ctx_state_map.find(ctx) == ctx_state_map.end());
  CTXstate *ctx_state = new CTXstate;
  ctx_state_map[ctx] = ctx_state;
  pthread_mutex_unlock(&mutex);
}

void nvbit_tool_init(CUcontext ctx) {
  pthread_mutex_lock(&mutex);
  assert(ctx_state_map.find(ctx) != ctx_state_map.end());
  init_context_state(ctx);
  pthread_mutex_unlock(&mutex);
}

void nvbit_at_ctx_term(CUcontext ctx) {
  pthread_mutex_lock(&mutex);
  skip_flag = true;

  assert(ctx_state_map.find(ctx) != ctx_state_map.end());
  CTXstate *ctx_state = ctx_state_map[ctx];

  /* Notify receiver thread and wait for it to finish */
  ctx_state->recv_thread_done = RecvThreadState::STOP;
  while (ctx_state->recv_thread_done != RecvThreadState::FINISHED)
    ;

  ctx_state->channel_host.destroy(false);
  cudaFree(ctx_state->channel_dev);
  cudaFree(ctx_state->tool_state);

  skip_flag = false;
  delete ctx_state;
  pthread_mutex_unlock(&mutex);
}