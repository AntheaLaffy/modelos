// The upstream DPS math/scheduler runs with L1's typed four-pointer ABI.
#include "qwen-gpu.h"
__device__ void dps_bridge_barrier(unsigned *state) {
  __threadfence();
  __syncthreads();
  if (!threadIdx.x) {
    unsigned generation = atomicAdd(state + 1, 0);
    if (atomicAdd(state, 1) == gridDim.x - 1) {
      atomicExch(state, 0);
      __threadfence();
      atomicAdd(state + 1, 1);
    } else {
      while (atomicAdd(state + 1, 0) == generation) {}
    }
  }
  __syncthreads();
}

__device__ void dps_bridge_step(unsigned *command, const unsigned char *weights,
                               unsigned char *scratch) {
  constexpr auto L = qwen::workspace_layout();
#if DPS_PARALLEL_PREFILL
  static_assert(L.total+0x10000<=0x1000000, "prefill workspace overlaps cache");
#else
  static_assert(L.total<0xf0000, "DPS workspace overlaps cache");
#endif
  const auto header = reinterpret_cast<const q_header *>(weights);
  auto table = reinterpret_cast<QwenDpsLayerWeights *>(scratch + 0x1000);
  auto &p = *reinterpret_cast<qwen::Params *>(scratch);
  auto ws = scratch + 0x10000;
  auto sync = reinterpret_cast<unsigned *>(ws + L.sync);
  auto barrier = reinterpret_cast<unsigned *>(scratch + 0x3b10000);
  const unsigned linear = blockIdx.x * blockDim.x + threadIdx.x;
  if (linear < 28) {
    const auto &w = header->layer[linear];
    table[linear] = {weights + w.ln1, weights + w.qn, weights + w.kn, weights + w.ln2,
      {weights + w.wq, nullptr, 1.0f, 0}, {weights + w.wk, nullptr, 1.0f, 0},
      {weights + w.wv, nullptr, 1.0f, 0}, {weights + w.wo, nullptr, 1.0f, 0},
      {weights + w.wg, nullptr, 1.0f, 0}, {weights + w.wu, nullptr, 1.0f, 0},
      {weights + w.wd, nullptr, 1.0f, 0}};
  }
  for (unsigned i = linear; i < qwen::C_NUM * qwen::CSTRIDE; i += gridDim.x * blockDim.x)
    sync[i] = 0;
#if DPS_PARALLEL_PREFILL
  if(linear<128)reinterpret_cast<unsigned *>(ws+L.prefill_ready)[linear]=0;
#endif
  if (!linear) {
    p.embed = reinterpret_cast<const half *>(weights + header->embedding);
    p.final_norm = reinterpret_cast<const half *>(weights + header->norm);
    p.cos_t = reinterpret_cast<const half *>(weights + header->rope_cos);
    p.sin_t = reinterpret_cast<const half *>(weights + header->rope_sin);
    p.lm = {weights + header->embedding, nullptr, 1.0f, 0};
    p.layers = table;
#if DPS_PARALLEL_PREFILL
    p.k_cache=reinterpret_cast<half *>(scratch+0x1000000);
    p.v_cache=reinterpret_cast<half *>(scratch+0x2000000);
#else
    p.k_cache=reinterpret_cast<half *>(scratch+0x100000);
    p.v_cache=reinterpret_cast<half *>(scratch+0x1000000);
#endif
    p.sync = sync;
    p.tokens = reinterpret_cast<int *>(command + 128);
    p.output_log = reinterpret_cast<int *>(command + 512);
    p.hidden = reinterpret_cast<half *>(ws + L.hidden);
    p.h1 = reinterpret_cast<half *>(ws + L.h1);
    p.q = reinterpret_cast<half *>(ws + L.q);
    p.k = reinterpret_cast<half *>(ws + L.k);
    p.v = reinterpret_cast<half *>(ws + L.v);
    p.attn_out = reinterpret_cast<half *>(ws + L.attn_out);
    p.act = reinterpret_cast<half *>(ws + L.act);
    p.attn_part = reinterpret_cast<float *>(ws + L.attn_part);
    p.lm_part = reinterpret_cast<qwen::LmPart *>(ws + L.lm_part);
    p.n_pre = command[2] - 1;
    p.total_tiles = p.n_pre * qwen::T_STEP + command[3] * (qwen::T_STEP + qwen::T_LM);
    p.start_pos = 0;
    p.max_seq = 256;
    p.eos_token = -1;
    p.sched_mode = DPS_BRIDGE_SCHED;
    p.attn_scale = 0.08838834764831844f;
    p.trace = nullptr;
    p.trace_first = p.trace_count = 0;
#if DPS_PARALLEL_PREFILL
    p.prefill_count=(command[2]>1&&command[2]<=128)?command[2]:0;
    p.prefill_params=p.prefill_count?reinterpret_cast<qwen::Params *>(ws+L.prefill_params):nullptr;
    p.prefill_ready=p.prefill_count?reinterpret_cast<unsigned *>(ws+L.prefill_ready):nullptr;
    p.prefill_ws=p.prefill_count?ws+L.prefill_ws:nullptr;
#endif
    command[5] = 0;
    unsigned long long tick;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tick));
    *reinterpret_cast<unsigned long long *>(command + 12) = tick;
  }
  dps_bridge_barrier(barrier);
  qwen::qwen_dps_kernel<QWEN_DPS_FP16>(p);
  dps_bridge_barrier(barrier);
  if (!linear) {
    unsigned long long tick;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tick));
    *reinterpret_cast<unsigned long long *>(command + 14) = tick;
    unsigned serial;
    asm volatile("ld.acquire.sys.global.u32 %0,[%1];" : "=r"(serial) : "l"(command) : "memory");
    asm volatile("st.release.sys.global.u32 [%0],%1;" :: "l"(command + 1), "r"(serial) : "memory");
  }
}

extern "C" __global__ __launch_bounds__(320, 1)
void qwen_dps_request(unsigned *command, const unsigned char *weights,
                   unsigned char *scratch, float *unused_logits) {
  dps_bridge_step(command, weights, scratch);
}
