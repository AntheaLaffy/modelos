/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OFFLOAD_PREFILL_H
#define MODELOS_OFFLOAD_PREFILL_H
/* Strata's batched prompt path (Prefill::run_impl, src/prefill/prefill.cpp)
 * on the Flash owner. Its kernels are Strata's own modules, carried by the
 * Image (serve/image/prefill_modules.py) and loaded into VRAM once when the
 * Model binds. Each launch then binds fresh arguments to a kernel's entry. */
#if defined(MOS_PREFILL_MODULES) && MOS_PREFILL_MODULES
/* One chunk's device buffers (Prefill::carve), as GPU addresses. */
#define PF_USE_COPY_CHANNEL 1
#define PF_CC_RUN 1   /* 1: the run's Expert copies go through the copy channel; 0: leased for the self-test only */   /* 1: the prompt path leases the copy-engine channel (see joint_copy_get) */
struct prefill_buffers {
 u64 emb,R,grs,xn16,lo,lo16,gated,inj,mixed,mixed_bf,mixed_bf_lo,mixed_h;
 u64 qkv,z,ab,gate,beta,hbuf,y,y_h,chunk,scratch;
 u64 logits,w,xq,gu,h,hq,dm,sgate,sup,sh_h,shared,sg,grp_gu,grp_d,fixup,ring;
 u64 ple_key,ple_query,ple_gated,ple_value,ple_gate,ple_bf,ple_bf_lo;   /* one sub-batch of the PLE block */
 u64 qf,kc,vc,q,idx_raw,q_idx,sel_scores,sel_ids,attn,attn_h;   /* QSA: projections, rotated queries, selection, attention */
};
/* The chain being written: launches written by the CPU into a RAM stage,
 * each bank 0 and QMD at the offset it keeps in the VRAM list. */
struct prefill_list {u64 used,root;u32 count,*last;};
struct prefill_path {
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
 u64 ids,slot,src,identity,bounds,cnt,off,order,ple,steps;   /* offsets in host */
 struct prefill_buffers buf;
 struct prefill_list run;
 struct mos_native_dma copy[32];  /* Expert copies the next segment reads */
 u64 scratch_elements,ticket,ring_stride,fixup_bytes;
 u32 units,copies,push_words,d_value,c_value;
 struct mos_native_local local;  /* the context's local memory, for the QMDs' frames */
 u64 run_us[64],run_mb[64],last_bytes;
 bool serial,profiled,skip_copies;u32 prompts;       /* the first prompt launches each kernel alone to time it */
 u64 kernel_ns[MOS_PREFILL_KERNELS],kernel_count[MOS_PREFILL_KERNELS];
 u64 wait_ns,ple_ns,runs,bind_ns,launches,copy_bytes,copy_count,resident;       /* the last prompt's time in PLE rows and in run waits; runs posted */
 struct joint_object stamp;    /* measurement (PF_MEASURE 2): a completion timestamp slot per launch, RAM */
 u32 stamp_n,stamp_armed;u16 stamp_k[16384];u32 *stamp_q[16384];
 struct joint_object cpush;     /* the copy channel's pushbuffer for one run (RAM) */
 u32 cwords;u64 cticket;bool use_cc;   /* Expert copies on the copy-engine channel (m3 context 2) while compute runs on its own */
 s64 delta;   /* session addresses of the sequence being launched (bank s: -s*0x10000000); 0 = the session bank */
 bool ready;
};
#endif
#endif
