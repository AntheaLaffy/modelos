/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OFFLOAD_PREFILL_H
#define MODELOS_OFFLOAD_PREFILL_H
/* Strata's batched prompt path (Prefill::run_impl, src/prefill/prefill.cpp)
 * on the Flash owner. Its kernels are Strata's own modules, carried by the
 * Image (models/flash/programs.py) and loaded into VRAM once when the
 * Model binds. Each launch then binds fresh arguments to a kernel's entry. */
#include "../../models/flash/prompt.h"
#include "../../models/flash/decision.h"
#include "prefill-resident.h"
#include "prefill-share.h"
#include "prefill-ple.h"
#include "../../os/engine/inputs.h"
/* One chunk's device buffers (Prefill::carve), as GPU addresses. */
#define PF_USE_COPY_CHANNEL 1
#define PF_CPU_TASKS_MAX 1024U
#define PF_CPU_SHARE_PERMILLE 0U   /* CPU share of the prompt: of the non-resident Experts a layer routes to (fewest tokens first) this many per mille go to the CPU pool. 0 = off: at 450 (g167) copies fell 7.1 -> 3.5-4.3 GB and layers 16+ ran 1.7 ms faster, but the CPU (about 0.2 ms an Expert, Strata's pool 75 us) held layers 4-15 up for ~13 ms each: prefill 505-555 ms, no gain */
#define PF_CPU_ROWS_MAX 1536U
#define PF_CPU_TASK_WAVE 64U
struct prefill_seq {u32 row0,rows,bank;int history[2];};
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
struct prefill_path {
 bool resident_prefix;   /* copied from the Instance policy before a prompt */
 struct joint_object code;   /* every module's relocated image, in VRAM */
 struct mos_flash_prompt_source source;
 struct joint_object metadata; /* charged per-Image host binding arrays */
 u64 *module_va,*module_offset;
 struct mos_prefill_entry *entries;
 /* Each kernel's entry: program and module constant banks at their VRAM
  * addresses; bank 0 is the launch's own. */
 struct mos_native_prepared *kernels;
 struct joint_object tpl;       /* each kernel's constant bank template, RAM */
 u64 *tpl_off;
 u32 local_bytes,shared_bytes;   /* the largest per-thread local and static shared need */
 u32 weights;                    /* per-layer tensors the Image places */
 struct joint_object work;       /* one chunk's buffers, VRAM */
 struct joint_object stage,list; /* launch descriptors: RAM as written, VRAM as run */
 /* Two run pushbuffers. Layer l+1 is encoded into the other one while l
  * is still on the device, so the wait for l's fence no longer stops the
  * next layer from being built. `push` names the one being written. */
 struct joint_object push_pair[2];
 struct joint_object *push;u32 push_stage;
 struct joint_object host;       /* routing and grouping tables, RAM */
 u64 ids,slot,src,identity,bounds,cnt,order,ple,steps,pins,input_keys;   /* slot: device offset; others: host/published-prefix offsets */
 struct mos_flash_choice_layout choice;struct mos_flash_rows_layout rows;u64 choice_host;bool choice_readback;

 u64 cpu_ready_ns; /* first worker with H/END-fenced rows, for CPU observation */
 struct mos_inputs inputs;u32 input_count; /* one frozen Expert placement per main prompt chunk */
 struct prefill_buffers buf;
 struct mos_native_program_list run;
 struct mos_native_dma copy[32];  /* Expert copies the next segment reads */
 u64 scratch_elements,ticket,ring_stride,fixup_bytes;
 u32 units,copies,push_words,d_value,c_value;
 struct mos_native_local local;  /* the context's local memory, for the QMDs' frames */
 /* Per-layer observed totals/counts. Policy uses the global quarter EMA below:
  * CPU pool work per Expert and GPU Expert span per streamed GPU Expert. */
 u64 *share_cpu_ns,*share_gpu_ns;
 u32 *share_cpu_n,*share_gpu_n;
 u16 *share_take;   /* Experts each layer handed to the CPU, for the instrumentation line */
 u32 cpu_layer,cpu_experts_layer,walk_layer;   /* the layer the pending CPU tasks belong to, and how many Experts it handed over */
 u64 share_c_ema,share_g_ema; /* quarter EMA, ns per CPU/GPU streamed Expert */
 u32 share_gpu_layer,share_gpu_experts;bool share_gpu_pending;
 struct prefill_share_gate share_gate;
 /* Wall starts before routing readback and ends after CPU output H2D,
  * before combine. Two pairs survive the next routing run's start. */
 u32 share_wall_set,share_wall_arm;bool share_wall_active,share_wall_route;
 u32 share_wall_pending_set,share_wall_pending_arm,share_wall_layer,share_wall_streamed;
 bool share_wall_pending;
 u64 wait_ns,ple_ns,runs,bind_ns,launches,copy_bytes,copy_count,resident,segments;       /* the last prompt's time in PLE rows and in run waits; runs posted */
 u64 upload_ns,post_ns,complete_wait_ns,cpu_work_ns,draft_ns,gpu_expert_ns,gpu_streamed;
 u64 gpu_last_ns,wall_ns,paired_wall_ns,paired_gpu_ns;u32 paired_samples;
 u32 gpu_samples,gpu_invalid,wall_samples,wall_invalid,wall_shared,wall_gate_on;
 struct joint_object group_tables; /* published policy/row shadow followed by device-owned slots */
 u32 table_bytes;u64 table_dma_bytes;
 u32 serial_gemms;u64 gemm_semaphore_bytes;
 u32 parallel_gemms;u64 gemm_partial_bytes,gemm_partial_output_bytes;
 struct joint_object hmix,hout,cpuws;   /* CPU share: the MoE input rows on the host, the CPU Experts' output rows, per-task scratch */
 struct prefill_cpu_task {const void *blob;u32 layer,expert,row0,nt;} cpu_task[PF_CPU_TASKS_MAX];
 u32 d2h_rows,cpu_seq,   /* cpu_seq: the CPU release counter the compute output join waits on */ cpu_n_tasks,cpu_rows_gpu,cpu_ws_stride,cpu_wave0,cpu_wave;bool d2h,counts_readback;u64 cpu_ns,cpu_experts,cpu_rows_total,disk_experts;
 struct joint_object cpush;     /* the copy channel's pushbuffer for one run (RAM) */
 u32 cache_full_roots,cache_reused_roots,resident_chain_groups;
 u32 qmd_time_marks,ce_time_marks;
 struct prefill_ple_job ple_job;
 u64 ple_finished_at,ple_wait_ns;u32 ple_gpu_polls;
 struct mos_expert_input disk_input;u64 disk_ticket,disk_input_bytes,disk_wait_ns;
 u64 share_gpu_first_ns;u32 disk_groups,ring_epoch;bool disk_cc;
 u32 ring_wait,ring_release_count,ring_wait_count,pipelined_batches; /* per-group gather reader release, independent of product-chain D */
 u32 cwords;u64 cticket,upload_ticket;bool use_cc;   /* Expert copies on the copy-engine channel (m3 context 2) while compute runs on its own */
 u32 state_slot;   /* selected Image slot; every state address uses its admitted view */
 bool ready;
};
#endif
