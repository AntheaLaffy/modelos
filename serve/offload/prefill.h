/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OFFLOAD_PREFILL_H
#define MODELOS_OFFLOAD_PREFILL_H
/* Strata's batched prompt path (Prefill::run_impl, src/prefill/prefill.cpp)
 * on the Flash owner. Its kernels are Strata's own modules, carried by the
 * Image (serve/image/prefill_modules.py) and loaded into VRAM once when the
 * Model binds. Each launch then binds fresh arguments to a kernel's entry. */
#if defined(MOS_PREFILL_MODULES) && MOS_PREFILL_MODULES
#include "prefill-resident.h"
#include "prefill-share.h"
#include "prefill-profile.h"
#include "prefill-cache.h"
#include "prefill-ple.h"
/* One chunk's device buffers (Prefill::carve), as GPU addresses. */
#define PF_USE_COPY_CHANNEL 1
#define PF_CPU_TASKS_MAX 1024U
#define PF_CPU_SHARE_PERMILLE 0U   /* CPU share of the prompt: of the non-resident Experts a layer routes to (fewest tokens first) this many per mille go to the CPU pool. 0 = off: at 450 (g167) copies fell 7.1 -> 3.5-4.3 GB and layers 16+ ran 1.7 ms faster, but the CPU (about 0.2 ms an Expert, Strata's pool 75 us) held layers 4-15 up for ~13 ms each: prefill 505-555 ms, no gain */
#define PF_CPU_ROWS_MAX 1536U
#define PF_CPU_TASK_WAVE 64U
struct prefill_buffers {
 u64 emb,R,grs,xn16,lo,lo16,gated,inj,mixed,mixed_bf,mixed_bf_lo,mixed_h;
 u64 qkv,z,ab,gate,beta,hbuf,y,y_h,chunk,scratch;
 u64 logits,w,xq,gu,h,hq,dm,sgate,sup,sh_h,shared,sg,grp_gu,grp_d,fixup,ring;
 u64 ple_key,ple_query,ple_gated,ple_value,ple_gate,ple_bf,ple_bf_lo;   /* one sub-batch of the PLE block */
 u64 gemm_partials; /* parallel GEMM -> existing cuBLAS reduction, live until chained reduction completes */
 u64 qf,kc,vc,q,idx_raw,q_idx,sel_scores,sel_ids,attn,attn_h;   /* QSA: projections, rotated queries, selection, attention */
};
/* The chain being written: launches written by the CPU into a RAM stage,
 * each bank 0 and QMD at the offset it keeps in the VRAM list. */
struct prefill_list {u64 used,root;u32 count,*last,phases;};
struct prefill_path {
 bool resident_prefix;   /* copied from the Instance policy before a prompt */
 struct joint_object code;   /* every module's relocated image, in VRAM */
 u64 module_va[MOS_PREFILL_MODULES];
 /* Each kernel's entry: program and module constant banks at their VRAM
  * addresses; bank 0 is the launch's own. */
 struct mos_native_prepared kernels[MOS_PREFILL_KERNELS];
 struct joint_object tpl;       /* each kernel's constant bank template, RAM */
 u64 tpl_off[MOS_PREFILL_KERNELS];
 u32 local_bytes,shared_bytes;   /* the largest per-thread local and static shared need */
 u32 weights;                    /* per-layer tensors the Image places */
 struct joint_object work;       /* one chunk's buffers, VRAM */
 struct joint_object stage,list; /* launch descriptors: RAM as written, VRAM as run */
 struct joint_object push;       /* the run pushbuffer and its semaphores, RAM */
 struct joint_object host;       /* routing and grouping tables, RAM */
 u64 ids,slot,src,identity,bounds,cnt,off,order,ple,steps,fill;   /* offsets in host */
 struct prefill_buffers buf;
 struct prefill_list run;
 struct mos_native_dma copy[32];  /* Expert copies the next segment reads */
 u64 scratch_elements,ticket,ring_stride,fixup_bytes;
 u32 units,copies,push_words,d_value,c_value;
 struct mos_native_local local;  /* the context's local memory, for the QMDs' frames */
 u64 run_us[64],run_mb[64],last_bytes;
 /* Per-layer observed totals/counts. Policy uses the global quarter EMA below:
  * CPU pool work per Expert and GPU Expert span per streamed GPU Expert. */
 u64 share_cpu_ns[MOS_PREFILL_LAYERS],share_gpu_ns[MOS_PREFILL_LAYERS];
 u32 share_cpu_n[MOS_PREFILL_LAYERS],share_gpu_n[MOS_PREFILL_LAYERS];
 u16 share_take[MOS_PREFILL_LAYERS];   /* Experts each layer handed to the CPU, for the instrumentation line */
 u32 cpu_layer,cpu_experts_layer,walk_layer;   /* the layer the pending CPU tasks belong to, and how many Experts it handed over */
 u64 share_c_ema,share_g_ema; /* quarter EMA, ns per CPU/GPU streamed Expert */
 u32 share_gpu_layer,share_gpu_experts;bool share_gpu_pending;
 struct prefill_share_gate share_gate;
 /* Wall starts before routing readback and ends after CPU output H2D,
  * before combine. Two pairs survive the next routing run's start. */
 u32 share_wall_set,share_wall_arm;bool share_wall_active,share_wall_route;
 u32 share_wall_pending_set,share_wall_pending_arm,share_wall_layer,share_wall_streamed;
 bool share_wall_pending;
 bool serial,profiled,skip_copies;u32 prompts;       /* the first prompt launches each kernel alone to time it */
 u64 kernel_ns[MOS_PREFILL_KERNELS],kernel_count[MOS_PREFILL_KERNELS];
 u64 wait_ns,ple_ns,runs,bind_ns,launches,copy_bytes,copy_count,resident,segments;       /* the last prompt's time in PLE rows and in run waits; runs posted */
 u64 upload_ns,post_ns,complete_wait_ns,cpu_work_ns,draft_ns,gpu_expert_ns,gpu_streamed;
 u64 gpu_last_ns,wall_ns,paired_wall_ns,paired_gpu_ns;u32 paired_samples;
 u32 gpu_samples,gpu_invalid,wall_samples,wall_invalid,wall_shared,wall_gate_on;
 struct joint_object stamp;    /* diagnostic completion slots (2), or three timestamp slots per segment (6), RAM */
 struct joint_object group_tables; /* GPU-read grouping and QSA step metadata, published with each descriptor list */
 u32 table_bytes;u64 table_dma_bytes;
 u32 serial_gemms;u64 gemm_semaphore_bytes;
 u32 parallel_gemms;u64 gemm_partial_bytes,gemm_partial_output_bytes;
 u32 stamp_n,stamp_armed,profile_layer,profile_phase;
 u16 stamp_k[16384],stamp_layer[16384];u8 stamp_phase[16384];u32 *stamp_q[16384];
 struct joint_object hmix,hout,cpuws;   /* CPU share: the MoE input rows on the host, the CPU Experts' output rows, per-task scratch */
 struct prefill_cpu_task {const void *blob;u32 layer,expert,row0,nt;} cpu_task[PF_CPU_TASKS_MAX];
 u32 d2h_rows,cpu_seq,   /* cpu_seq: the CPU release counter the compute output join waits on */ cpu_n_tasks,cpu_rows_gpu,cpu_ws_stride,cpu_wave0,cpu_wave;bool d2h,d2h_wait;u64 cpu_ns,cpu_experts,cpu_rows_total,disk_experts;
 struct joint_object cpush;     /* the copy channel's pushbuffer for one run (RAM) */
 u32 cache_full_roots,cache_reused_roots,resident_chain_groups;
 u32 qmd_time_marks,ce_time_marks;
 struct prefill_ple_job ple_job;
 u64 ple_finished_at,ple_wait_ns;u32 ple_gpu_polls;
 struct mos_expert_input disk_input;u64 disk_ticket,disk_input_bytes,disk_wait_ns;
 u64 share_gpu_first_ns;u32 disk_groups,ring_epoch;bool disk_cc,drain_tail;
 u32 ring_wait,ring_release_count,ring_wait_count,pipelined_batches; /* per-group gather reader release, independent of product-chain D */
 u32 cwords;u64 cticket;bool use_cc;   /* Expert copies on the copy-engine channel (m3 context 2) while compute runs on its own */
 s64 delta;   /* session addresses of the sequence being launched (bank s: -s*0x10000000); 0 = the session bank */
 bool ready;
};
#endif
#endif
