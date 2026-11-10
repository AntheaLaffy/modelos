/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_OFFLOAD_PREFILL_H
#define MODELOS_OFFLOAD_PREFILL_H
/* Strata's batched prompt path (Prefill::run_impl, src/prefill/prefill.cpp)
 * on the Flash owner. Its kernels are Strata's own modules, carried by the
 * Image (serve/image/prefill_modules.py) and loaded into VRAM once when the
 * Model binds. Each launch then binds fresh arguments to a kernel's entry. */
#if defined(MOS_PREFILL_MODULES) && MOS_PREFILL_MODULES
/* One chunk's device buffers (Prefill::carve), as GPU addresses. */
struct prefill_buffers {
 u64 emb,R,grs,xn16,lo,lo16,gated,inj,mixed,mixed_bf,mixed_bf_lo,mixed_h;
 u64 qkv,z,ab,gate,beta,hbuf,y,y_h,chunk,scratch;
};
/* Launches written by the CPU into a RAM stage, each constant bank 0 and
 * QMD at the offset it keeps in the VRAM list, chained in order. */
struct prefill_list {u64 used,root;u32 count,*last;};
struct prefill_path {
 struct joint_object code;   /* every module's relocated image, in VRAM */
 u64 module_va[MOS_PREFILL_MODULES];
 /* Each kernel's entry: program and module constant banks at their VRAM
  * addresses; bank 0 is the launch's own. */
 struct mos_native_prepared kernels[MOS_PREFILL_KERNELS];
 u32 local_bytes,shared_bytes;   /* the largest per-thread local and static shared need */
 u32 weights;                    /* per-layer tensors the Image places */
 struct joint_object work;       /* one chunk's buffers, VRAM */
 struct joint_object stage,list; /* launch descriptors: RAM as written, VRAM as run */
 struct prefill_buffers buf;
 struct prefill_list run;
 u64 scratch_elements,ticket;
 u32 value;
 bool ready;
};
#endif
#endif
