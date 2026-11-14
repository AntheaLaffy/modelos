/* SPDX-License-Identifier: MIT */
/* Strata's batched prompt path on the Flash owner (see prefill.h). Included
 * by model.c: it uses the owner's objects, frame and channel. */
#include "prefill-share.h"
#include "prefill-gemm.h"
/* Strata's prompt kernels are compiled with these launch shapes
 * (src/prefill/kernels.cu); a launch of them must use the same. */
enum {
 PF_BLOCK=256,                  /* the elementwise and row kernels */
 PF_CONV_BLOCK=128,             /* gdn_conv*: channels per block */
 PF_CONV_TILE=64,               /* CONV_TILE: tokens per gdn_conv_tiled tile */
 PF_CHUNKED_MIN=128,            /* kGdnChunkedMin: the chunked recurrence from this many tokens */
 PF_GCH=32,PF_GSB=2048,PF_GDV=16, /* gdn_chunk_*: tokens per chunk and per super-block, value columns per scan block */
 PF_CB=32,PF_RG=4,              /* gdn_rec_kh3: value columns per block, row groups */
 PF_UPMIX_ROWS=128,PF_UPMIX_COLS=32,PF_UPMIX_MIN=33, /* gr_upmix_cuda tile; hc_upmix_min_t */
 PF_PLE_BATCH=128,                  /* tokens a PLE sub-batch holds (Strata uses the idle scratch region) */
 PF_RMS_REP=1024,PF_GATE=512,        /* native_ple_postops: block sizes of its row norm and gate */
 PF_ROPE_BLOCK=32,                  /* rope_kernel: one thread a rotated pair */
 PF_KV_APPEND_BLOCK=64,PF_KV_APPEND_Z=8, /* kv_append_kernel: block, and grid z (head_dim/32 groups) */
 PF_IDX_BLOCK=4,PF_IDX_THREADS=256,PF_IDX_DIM=128, /* indexer pooling (cells a block), append_* threads, its key width */
 PF_SEL_BATCH=256,                  /* queries scored and selected at once */
 PF_TC_QT=16,PF_TC_NB=32,PF_TC_ITER=4,PF_TC_THREADS=128, /* block_scores_tc_kernel */
 PF_TOPK_THREADS=1024,              /* block_topk_reg_kernel<33> */
 PF_ATTN_THREADS=128,PF_ATTN_SHARED=25520, /* prompt_attn_i8v3_kernel; sizeof(Smem3) */
};
/* Semaphores and the run pushbuffer, in the push object (RAM): D counts
 * finished chain segments, C finished Expert copies, the list copy has its
 * own word; pushbuffer words follow. */
enum {PF_INJ_LD=8};   /* the hyper-connection inject's row stride: its 4 columns in a 16-byte-aligned row of 8 */
enum {PF_COPY_CHANNEL=1,PF_BULK_COPY=1};
#ifndef MOS_PREFILL_DENSE_DISPATCH
#define MOS_PREFILL_DENSE_DISPATCH 0
#endif
/* Functional on GPU, but the affected serial/output-tile scene regressed.
 * Retain it for diagnosis; the normal path keeps the faster measured layout. */
enum {PF_DENSE_DISPATCH=MOS_PREFILL_DENSE_DISPATCH};
#define PF_CPU_SHARE_AUTO 0xFFFFFFFFu   /* cpu_share_permille = this: the measured split, Strata's `auto` default */
enum {PF_SEM_D=0,PF_SEM_C=16,PF_SEM_LIST=32,PF_SEM_X=48,PF_SEM_H=52,PF_SEM_Y=56,PF_LIST_PUSH=64,PF_SEM_G0=256,PF_SEM_G1=272,PF_SEM_WALL=288,PF_SEM_START=352,PF_SEM_RING=368,PF_SEM_END=384,PF_PUSH=4096,PF_PUBLISH_WORDS=28};
#define PF_WAIT_NS 20000000000ULL   /* a run's wait */
#define PF_WEIGHT(l,role) (&o->prefill.source.weights.tensor[(u64)(l)*MOS_PREFILL_ROLES+MOS_PREFILL_W_##role])

/* GGUF block geometry of a format (elements and bytes per block). */
static int prefill_slot_address(struct joint_owner *o,u64 *address) {
 return mos_model_flash_slot_address(o->live,o->prefill.state_slot,*address,address);
}
static int prefill_blocks(struct joint_owner *o,u32 type,u32 *elements,u32 *bytes) {
 for(u32 n=0;n<o->prefill.source.weights.block_count;n++)
  if(o->prefill.source.weights.blocks[n].type==type){*elements=o->prefill.source.weights.blocks[n].elements;*bytes=o->prefill.source.weights.blocks[n].bytes;return 0;}
 return -EOPNOTSUPP;
}
/* Strata's dequant kernel of a dense format. */
static int prefill_dequant(struct joint_owner *o,u32 type,u32 *kernel,u32 *elements,u32 *bytes) {
 switch(type) {
 case 8:*kernel=MOS_PREFILL_DEQUANT_Q8_0;break;
 case 12:*kernel=MOS_PREFILL_DEQUANT_Q4_K;break;
 case 13:*kernel=MOS_PREFILL_DEQUANT_Q5_K;break;
 case 14:*kernel=MOS_PREFILL_DEQUANT_Q6_K;break;
 case 20:*kernel=MOS_PREFILL_DEQUANT_IQ4_NL;break;
 case 23:*kernel=MOS_PREFILL_DEQUANT_IQ4_XS;break;
 default:return -EOPNOTSUPP;
 }
 return prefill_blocks(o,type,elements,bytes);
}

/* A launch's arguments in ordinal order, each at its C width. */
/* A launch's arguments as the flat parameter block the cubin declares: each
 * at the offset its alignment gives (checked against every kernel's layout in
 * the Strata executable), padding zero. */
struct prefill_args {u8 data[1144];u32 n,used;int error;};
static void prefill_arg(struct prefill_args *p,const void *v,size_t bytes) {
 u32 align=bytes%8==0?8:bytes%4==0?4:bytes%2==0?2:1,at=ALIGN(p->used,align);
 if(p->error)return;
 if(at>sizeof(p->data)||bytes>sizeof(p->data)-at){p->error=-ENOSPC;return;}
 memcpy(p->data+at,v,bytes);p->n++;p->used=at+bytes;
}
#define PA64(p,x) do{u64 _x=(u64)(x);prefill_arg(p,&_x,8);}while(0)
#define PA32(p,x) do{u32 _x=(u32)(x);prefill_arg(p,&_x,4);}while(0)
#define PA8(p,x) do{u8 _x=(u8)(x);prefill_arg(p,&_x,1);}while(0)
#define PAF(p,x) do{float _x=(x);prefill_arg(p,&_x,4);}while(0)

/* Append one launch to the current chain: bank 0 and QMD written into the
 * stage at the offsets they keep in the VRAM list, chained after the
 * previous QMD. Only a chain's tail keeps its release (the next D value). */
static int prefill_submit(struct joint_owner *o);
static int prefill_run_start(struct joint_owner *o);
static int prefill_push(struct prefill_path *p,const u32 *w,u32 n);
static int prefill_launch(struct joint_owner *o,u32 k,u32 gx,u32 gy,u32 gz,u32 bx,u32 by,u32 bz,u32 dynamic,
 const struct prefill_args *args) {
 if(args->error)return args->error;
 struct prefill_path *p=&o->prefill;
 if(k>=p->source.kernels||!p->entries[k].name)return -EOPNOTSUPP;
 const struct mos_native_prepared *entry=p->kernels+k;
 struct mos_native_program_op op={.prototype=entry,
  .bank_template=(const u8 *)p->tpl.cpu+p->tpl_off[k],.template_bytes=entry->constant0_bytes,
  .parameters=args->data,.parameter_capacity=sizeof(args->data),.parameter_used=args->used,
  .grid={gx,gy,gz},.block={bx,by,bz},.dynamic_shared=dynamic,
  .windows={o->graphs.context->shared_window,o->graphs.context->local_window},.local=p->local,
  .release_address=p->push->va+PF_SEM_D,.release_value=p->d_value+1,.first_root=p->d_value==0};
 u64 begin=role_now_ns();
 int rc=mos_native_program_append(&p->run,p->stage.cpu,p->stage.bytes,p->list.va,&op);
 if(rc)pr_err("ROLE_FLASH_PREFILL_LAUNCH_ERROR status=%d kernel=%s args=%u used=%u\n",rc,p->entries[k].name,args->n,args->used);
 else {p->bind_ns+=role_now_ns()-begin;p->launches++;}
 return rc;
}
/* A run: chains of launches (segments) and the pushbuffer that orders them
 * with the Expert copies they read. The registers come first when another
 * producer last held the channel. */
static int prefill_run_start(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;
 if(p->ticket||p->cticket||p->upload_ticket)return -EBUSY;
 /* Alternate the region so a run's device reads cannot see the next run's
  * writes. Both are clean here: the gate above proves the previous run's
  * tickets retired, and each start resets its own semaphores below. */
 p->push_stage^=1;p->push=&p->push_pair[p->push_stage];
 p->run=(struct mos_native_program_list){0};p->d_value=p->c_value=0;p->copies=0;p->cwords=p->use_cc&&!o->upload_transfer.lease?PF_PUBLISH_WORDS:0;p->cticket=0;
 p->share_gpu_pending=false;memset((u8 *)p->push->cpu+PF_SEM_G0,0,32);
 p->gpu_last_ns=0;p->ring_wait=0;p->ring_epoch=0;
 WRITE_ONCE(*(u32 *)((u8 *)p->push->cpu+PF_SEM_RING),0);
 p->share_wall_route=false;p->counts_readback=p->choice_readback=false;
 WRITE_ONCE(*(u32 *)((u8 *)p->push->cpu+PF_SEM_D),0);WRITE_ONCE(*(u32 *)((u8 *)p->push->cpu+PF_SEM_C),0);
 WRITE_ONCE(*(u32 *)((u8 *)p->push->cpu+PF_SEM_LIST),0);   /* PF_SEM_X is NOT reset: the CPU release counts up, so a wait for value n cannot be met by an earlier release */
 int words=joint_context_registers(o,(u32 *)((u8 *)p->push->cpu+PF_PUSH),(p->push->bytes-PF_PUSH)/sizeof(u32));
 if(words<0)return words;
 p->push_words=words;
 if(p->use_cc){u32 ready[6];int rc=mos_native_acquire_external_pushbuffer(p->push->va+PF_SEM_LIST,1,ready);if(rc)return rc;rc=prefill_push(p,ready,6);if(rc)return rc;}

 return 0;
}
static int prefill_push(struct prefill_path *p,const u32 *w,u32 n) {
 if((u64)(p->push_words+n)*sizeof(u32)>p->push->bytes-PF_PUSH)return -ENOSPC;
 memcpy((u32 *)((u8 *)p->push->cpu+PF_PUSH)+p->push_words,w,n*sizeof(u32));p->push_words+=n;return 0;
}
/* Queue an Expert copy that the next segment reads. */
static int prefill_copy(struct prefill_path *p,u64 source,u64 destination,u32 bytes) {
 if(p->copies>=ARRAY_SIZE(p->copy))return -ENOSPC;
 p->copy_bytes+=bytes;p->copy_count++;
 p->copy[p->copies++]=(struct mos_native_dma){source,destination,p->push->va+PF_SEM_C,bytes,0};return 0;
}
/* Close the current chain as a segment: its queued copies (running while
 * the previous segment computes), then the wait for that segment and for
 * the copies, then the chain, whose tail releases the next D value. */
static int prefill_segment(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;struct mos_native_program_list *l=&p->run;u32 w[32];int rc;size_t n;
 if(!l->count)return p->copies?-EINVAL:0;
 if(p->copies) {
  p->c_value++;for(u32 i=0;i<p->copies;i++)p->copy[i].value=p->c_value;
  if(p->use_cc) {
   /* Only the gather reads the ring. Reuse its half after that reader,
    * while the previous group's products still consume compact group buffers. */
   u32 *at=(u32 *)p->cpush.cpu+p->cwords;u32 cap=p->cpush.bytes/sizeof(u32)-p->cwords;
   if(p->ring_wait){
    if(cap<6)return -ENOSPC;
    rc=mos_native_acquire_external_pushbuffer(p->push->va+PF_SEM_RING,p->ring_wait,at);if(rc)return rc;
    at+=6;cap-=6;p->cwords+=6;p->ring_wait_count++;
   }
   /* Every item reads stable RAM and writes a distinct slot in this ring
    * half. Pipeline only these independent transfers; the existing final
    * NONE+SYS C release fences the batch. Descriptor and join copies stay ordered. */
   rc=mos_native_dma_batch_pipelined_pushbuffer(p->copy,p->copies,at,cap,&n);if(rc)return rc;
   p->pipelined_batches++;
   p->cwords+=n;p->copies=0;p->ring_wait=0;
  } else {
  u32 *at=(u32 *)((u8 *)p->push->cpu+PF_PUSH)+p->push_words;
  rc=mos_native_dma_batch_pipelined_pushbuffer(p->copy,p->copies,at,(p->push->bytes-PF_PUSH)/sizeof(u32)-p->push_words,&n);if(rc)return rc;
  p->push_words+=n;p->copies=0;
  }
 }

 if(p->d_value){rc=mos_native_acquire_pushbuffer(p->push->va+PF_SEM_D,p->d_value,w);if(rc||(rc=prefill_push(p,w,6)))return rc;}
 if(p->c_value){
  if(p->use_cc){rc=mos_native_acquire_external_pushbuffer(p->push->va+PF_SEM_C,p->c_value,w);if(rc)return rc;rc=prefill_push(p,w,6);}
  else{rc=mos_native_acquire_pushbuffer(p->push->va+PF_SEM_C,p->c_value,w);if(rc||(rc=prefill_push(p,w,6)))return rc;}
  if(rc)return rc;
 }

 rc=mos_native_program_root(l->root,p->d_value==0,w);if(rc)return rc;
 rc=prefill_push(p,w,8);if(rc)return rc;
 if(p->d_value)p->cache_reused_roots++;else p->cache_full_roots++;

 p->d_value++;p->segments++;l->count=0;l->root=0;l->last=NULL;
 return 0;
}
/* Copy the written descriptors into the VRAM list. */
static int prefill_run_copy(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;size_t words;
 struct mos_native_dma copies[]={{p->stage.va,p->list.va,p->push->va+PF_SEM_LIST,p->run.used,1},
  {p->host.va,p->group_tables.va,p->push->va+PF_SEM_LIST,p->table_bytes,1}};
 int rc=mos_native_dma_batch_pushbuffer(copies,2,(u32 *)((u8 *)p->push->cpu+PF_LIST_PUSH),PF_PUBLISH_WORDS,&words);if(rc)return rc;
 p->ticket=0;
 rc=mos_native_post(&o->channel,p->push->va+PF_LIST_PUSH,words,(u32 *)((u8 *)p->push->cpu+PF_SEM_LIST),1,&p->ticket);
 if(!rc)p->table_dma_bytes+=p->table_bytes;return rc;
}
/* Post one Run with a terminal SYS fence covering its chains and readback. */
static int prefill_run_post(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;
 int rc=prefill_segment(o);if(rc)return rc;
 bool readback=p->d2h||p->counts_readback||p->choice_readback;
 if(readback) {
  const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;u32 w[6],count=0;size_t n;
  WRITE_ONCE(*(u32 *)((u8 *)p->push->cpu+PF_SEM_H),0);
  if(p->d_value){rc=mos_native_acquire_pushbuffer(p->push->va+PF_SEM_D,p->d_value,w);if(rc||(rc=prefill_push(p,w,6)))return rc;}
  struct mos_native_dma copy[5];
  /* The original histogram runs in VRAM. Its counts and optional CPU-share
   * activations become visible at the same H fence and the same Run END. */
  if(p->counts_readback)copy[count++]=(struct mos_native_dma){p->group_tables.va+p->cnt,p->host.va+p->cnt,p->push->va+PF_SEM_H,g->experts*sizeof(u32),1};
  if(p->choice_readback)copy[count++]=(struct mos_native_dma){p->buf.gu+p->choice.device_flags,p->host.va+p->choice_host+p->choice.flags,p->push->va+PF_SEM_H,(g->experts+1)*sizeof(u32),1};
  if(p->choice_readback) {
   copy[count++]=(struct mos_native_dma){p->buf.gu+p->rows.order,p->host.va+p->order,p->push->va+PF_SEM_H,(g->experts+3)*sizeof(u32),1};
   copy[count++]=(struct mos_native_dma){p->group_tables.va+p->bounds,p->host.va+p->bounds,p->push->va+PF_SEM_H,(g->experts+1)*sizeof(u32),1};
  }
  if(p->d2h)copy[count++]=(struct mos_native_dma){p->buf.mixed,p->hmix.va,p->push->va+PF_SEM_H,p->d2h_rows*g->n*4,1};
  u32 *at=(u32 *)((u8 *)p->push->cpu+PF_PUSH)+p->push_words;
  rc=mos_native_dma_batch_pushbuffer(copy,count,at,(p->push->bytes-PF_PUSH)/sizeof(u32)-p->push_words,&n);if(rc)return rc;
  p->push_words+=n;p->d2h=p->counts_readback=p->choice_readback=false;
 }
 if(p->use_cc) {
  /* LIST publishes immutable descriptors and grouping tables. With two
   * leases it has its own CE/runlist; Expert transfers start independently.
   * Compute's LIST acquire joins the publication without a host round trip. */
  struct mos_native_dma publish[]={{p->stage.va,p->list.va,p->push->va+PF_SEM_LIST,p->run.used,1},
   {p->host.va,p->group_tables.va,p->push->va+PF_SEM_LIST,p->table_bytes,1}};size_t words;
  u32 *commands=(u32 *)((u8 *)p->push->cpu+PF_LIST_PUSH);
  rc=mos_native_dma_batch_pushbuffer(publish,2,commands,PF_PUBLISH_WORDS,&words);if(rc)return rc;
  if(o->upload_transfer.lease) {
   rc=mos_native_post(mos_ce_transfer_channel(&o->upload_transfer),p->push->va+PF_LIST_PUSH,words,
    (u32 *)((u8 *)p->push->cpu+PF_SEM_LIST),1,&p->upload_ticket);if(rc)return rc;
  } else {
   memcpy(p->cpush.cpu,commands,words*sizeof(u32));
  }
  p->table_dma_bytes+=p->table_bytes;
  if(p->cwords) {
   u32 done=p->c_value?PF_SEM_C:PF_SEM_LIST,value=p->c_value?p->c_value:1;
   rc=mos_native_post(mos_ce_transfer_channel(&o->copy_transfer),p->cpush.va,p->cwords,
    (u32 *)((u8 *)p->push->cpu+done),value,&p->cticket);if(rc)return rc;
  }
 }

 p->ticket=0;
 /* Retire the auto route's secondary SYS timestamp, including the arm
  * without H readback, at the actual route QMD completion. */
 u32 done=p->share_wall_route?PF_SEM_WALL+32*p->share_wall_set:PF_SEM_D;
 u32 *completed=(u32 *)((u8 *)p->push->cpu+done),value=p->share_wall_route?1:p->d_value;
 u64 completed_va=p->push->va+done;

 /* The QMD release alone can precede its secondary release, trailing FE
  * methods, or activation readback. Join them on the device before the one
  * Run completion. Only this receipt permits reusing commands or mappings. */
 u32 w[8];
 rc=mos_native_acquire_external_pushbuffer(completed_va,value,w);if(rc)return rc;rc=prefill_push(p,w,6);if(rc)return rc;
 if(readback) {
  rc=mos_native_acquire_pushbuffer(p->push->va+PF_SEM_H,1,w);if(rc)return rc;rc=prefill_push(p,w,6);if(rc)return rc;
 }
 rc=mos_native_timestamp_pushbuffer(p->push->va+PF_SEM_END,w);if(rc)return rc;rc=prefill_push(p,w,8);if(rc)return rc;
 completed=(u32 *)((u8 *)p->push->cpu+PF_SEM_END);value=1;
 return mos_native_post(&o->channel,p->push->va+PF_PUSH,p->push_words,completed,value,&p->ticket);
}

/* Install while the chain tail is still owned by the encoder. The actual
 * QMD completion supplies the timestamp; FE waits keep start/end ordering. */
static int prefill_share_qmd_mark(struct joint_owner *o,u32 offset) {
 struct prefill_path *p=&o->prefill;
 if(!p->run.count)return -EINVAL;
 int rc=mos_native_secondary_release(p->run.last,p->push->va+offset,1,1);
 if(!rc)p->qmd_time_marks++;return rc;
}
static int prefill_share_wait(struct joint_owner *o,u32 offset) {
 struct prefill_path *p=&o->prefill;u32 w[6];int rc;
 rc=mos_native_acquire_external_pushbuffer(p->push->va+offset,1,w);if(rc)return rc;return prefill_push(p,w,6);
}
/* CE timestamps still cover the boundary after CPU output H2D, which no
 * QMD tail represents. D fences prior SM work; acquire fences this marker. */
static int prefill_share_mark(struct joint_owner *o,u32 offset) {
 struct prefill_path *p=&o->prefill;u32 w[8];int rc;
 if(p->d_value){rc=mos_native_acquire_external_pushbuffer(p->push->va+PF_SEM_D,p->d_value,w);if(rc)return rc;rc=prefill_push(p,w,6);if(rc)return rc;}
 rc=mos_native_timestamp_pushbuffer(p->push->va+offset,w);if(rc)return rc;rc=prefill_push(p,w,8);if(rc)return rc;
 rc=mos_native_acquire_external_pushbuffer(p->push->va+offset,1,w);if(rc)return rc;rc=prefill_push(p,w,6);
 if(!rc)p->ce_time_marks++;return rc;
}
/* A route uses the actual QMD tail; the optional ordered boundary waits
 * on that device release before subsequent methods. */
static int prefill_share_boundary(struct joint_owner *o,u32 offset,bool ordered) {
 int rc;

 rc=prefill_share_qmd_mark(o,offset);if(rc)return rc;
 rc=prefill_segment(o);if(rc)return rc;
 return ordered?prefill_share_wait(o,offset):0;
}
/* The CPU result joins ONLY after the GPU Experts. Expert CE traffic never
 * waits for X; this compute-stream H2D follows X and fences Y before combine. */
static int prefill_cpu_join(struct joint_owner *o,u64 destination,u32 bytes) {
 struct prefill_path *p=&o->prefill;u32 w[6];size_t words;int rc;
 u32 value=++p->cpu_seq;
 rc=mos_native_acquire_external_pushbuffer(p->push->va+PF_SEM_X,value,w);if(rc)return rc;rc=prefill_push(p,w,6);if(rc)return rc;
 struct mos_native_dma copy={p->hout.va,destination,p->push->va+PF_SEM_Y,bytes,value};
 rc=mos_native_dma_batch_pushbuffer(&copy,1,(u32 *)((u8 *)p->push->cpu+PF_PUSH)+p->push_words,
  (p->push->bytes-PF_PUSH)/sizeof(u32)-p->push_words,&words);if(rc)return rc;
 p->push_words+=words;p->copy_bytes+=bytes;p->copy_count++;
 rc=mos_native_acquire_external_pushbuffer(p->push->va+PF_SEM_Y,value,w);if(rc)return rc;return prefill_push(p,w,6);
}

/* Y = X . W^T on the prompt GEMM module (FP16 or BF16 operands, FP32 sums);
 * accumulate adds into Y (Strata's beta 1). */
/* cuBLAS's prompt GEMMs (cublasGemmEx, FP32 out): its CUTLASS kernels with the 360-byte parameter
 * block built from the shape (tools/offload/cutlass_params.py checks the same rebuild against the
 * capture of Strata's prefill). Rows are the tokens; cuBLAS computes C^T = W . X^T. */
struct prefill_tile {u32 tile_m,tile_n,tile_k,a_steps,b_steps,threads,shared;};
static const struct prefill_tile prefill_tiles[2]={{64,128,64,24,56,128,73728},{64,64,64,24,24,128,98304}};
static void prefill_put32(u8 *p,u32 at,u32 v){memcpy(p+at,&v,4);}
static void prefill_put64(u8 *p,u32 at,u64 v){memcpy(p+at,&v,8);}
static int prefill_cutlass(struct joint_owner *o,bool bf16,u64 x,u32 ldx,u64 w,u64 y,u32 ldy,u32 rows,u32 cols,u32 depth,u32 accumulate) {
 static const s64 epilogue[8]={4,8,-4,-4,32,128,256,64};
 struct prefill_path *path=&o->prefill;
 /* The source engine's cuBLAS dispatch uses this existing narrower tile
  * for the common GDN/QSA output projection, not the modulo-only choice. */
 u32 t=cols%128||(PF_DENSE_DISPATCH&&!bf16&&cols==o->prefill.source.weights.geometry->n&&depth==o->prefill.source.weights.geometry->zv)?1:0;
 const struct prefill_tile *tile=prefill_tiles+t;struct prefill_args a={0};u8 p[360]={0};
 u32 tiled_m=DIV_ROUND_UP(rows,tile->tile_m),tiled_n=DIV_ROUND_UP(cols,tile->tile_n);
 u32 tiles=tiled_m*tiled_n,splits=1;
 /* Captured native QKV uses serial split-K2. Only split a large output
  * whose second partition fills its SM waves; retain the generic path for
  * other shapes. These are the SAME captured kernels, with their existing
  * serial semaphore ABI, not parallel split-K without a reduction. */
 if(PF_DENSE_DISPATCH&&path->units&&depth>=2560&&!(depth%128)&&tiles>path->units&&
  100ULL*tiles/((u64)path->units*DIV_ROUND_UP(tiles,path->units))<90&&
  200ULL*tiles/((u64)path->units*DIV_ROUND_UP(2*tiles,path->units))>=90)splits=2;
 u32 log=tiled_n>=6?3:tiled_n>=3?2:tiled_n>=2?1:0,k_size=ALIGN(DIV_ROUND_UP(depth,splits),64);
 prefill_put32(p,0,rows);prefill_put32(p,4,cols);prefill_put32(p,8,depth);prefill_put32(p,12,tiled_m);prefill_put32(p,16,tiled_n);
 prefill_put32(p,20,splits);prefill_put32(p,24,log);prefill_put32(p,32,splits);prefill_put32(p,36,k_size);
 if(splits>1) {
  u64 at=ALIGN(path->run.used,256),bytes=(u64)tiles*sizeof(u32);
  if(at>path->stage.bytes||bytes>path->stage.bytes-at)return -ENOSPC;
  /* Unique storage per launch, zeroed in RAM and uploaded in the existing
   * descriptor publication before compute's LIST acquire. Do not reuse it
   * until the complete run retires. QMDs/arguments are carved after it. */
  memset((u8 *)path->stage.cpu+at,0,bytes);path->run.used=at+bytes;
  prefill_put64(p,48,path->list.va+at);
  path->serial_gemms++;path->gemm_semaphore_bytes+=bytes;
 }
 /* A and B advance along K: A's rows are ldx apart, B's (the weight) depth apart. */
 prefill_put64(p,56,ldx);prefill_put64(p,64,8*(s64)ldx);prefill_put64(p,72,2*tile->tile_k-(s64)tile->a_steps*ldx);prefill_put64(p,80,2*tile->tile_k);
 prefill_put64(p,88,depth);prefill_put64(p,96,8*(s64)depth);prefill_put64(p,104,2*tile->tile_k-(s64)tile->b_steps*depth);prefill_put64(p,112,2*tile->tile_k);
 for(u32 i=0;i<8;i++){prefill_put64(p,120+8*i,epilogue[i]*(s64)ldy);prefill_put64(p,184+8*i,epilogue[i]*(s64)ldy);}
 prefill_put32(p,248,0x3f800000);prefill_put32(p,252,accumulate?0x3f800000:0);prefill_put32(p,256,0xffffffff);
 prefill_put64(p,280,x);prefill_put64(p,288,w);prefill_put64(p,296,y);prefill_put64(p,304,y);
 prefill_arg(&a,p,sizeof(p));
 u32 swizzle=1U<<log,kernel=bf16?(t?MOS_PREFILL_CUTLASS_BF16_64X64:MOS_PREFILL_CUTLASS_BF16_128X64):(t?MOS_PREFILL_CUTLASS_F16_64X64:MOS_PREFILL_CUTLASS_F16_128X64);
 return prefill_launch(o,kernel,tiled_m*swizzle,DIV_ROUND_UP(tiled_n,swizzle),splits,tile->threads,1,1,tile->shared,&a);
}
/* Y = X . W^T (FP16 or BF16 operands, FP32 sums); accumulate adds into Y (beta 1). The
 * kernels' own alignment (align8 on the depth and rows, 16 bytes on the output) applies. */
static int prefill_gemm(struct joint_owner *o,bool bf16,u64 x,u32 ldx,u64 w,u64 y,u32 ldy,u32 rows,u32 cols,u32 depth,u32 accumulate) {
 if(!cols||depth%8||ldx%8||ldy%4||cols>ldy||(x&15)||(w&15)||(y&15))return -EOPNOTSUPP;
#if MOS_PREFILL_PARALLEL_DISPATCH
 struct prefill_parallel_shape shape;
 if((o->prefill.source.flags&1)&&prefill_parallel_shape(bf16,rows,cols,depth,&shape)) {
  struct prefill_path *p=&o->prefill;struct prefill_args a={0};u8 params[360];int rc;
  u64 bytes=(u64)rows*cols*shape.parts*sizeof(float);
  if(bytes>p->gemm_partial_bytes)return -ENOSPC;
  prefill_parallel_params(params,&shape,rows,cols,depth,ldx,ldy,x,w,y,p->buf.gemm_partials);
  prefill_arg(&a,params,360);
  u32 tn=DIV_ROUND_UP(cols,64),log=tn>=6?3:tn>=3?2:tn>=2?1:0,swizzle=1U<<log;
  u32 kernel=shape.tile_k==32?(bf16?MOS_PREFILL_CUTLASS_BF16_64X64_K32:MOS_PREFILL_CUTLASS_F16_64X64_K32):
   (bf16?MOS_PREFILL_CUTLASS_BF16_64X64:MOS_PREFILL_CUTLASS_F16_64X64);
  rc=prefill_launch(o,kernel,DIV_ROUND_UP(rows,64)*swizzle,DIV_ROUND_UP(tn,swizzle),shape.parts,128,1,1,shape.shared,&a);if(rc)return rc;
  /* Valid device scalar addresses instead of copying the capture's CPU-stack
   * scalar addresses. Both representations agree; same LIST publication. */
  u64 at=ALIGN(p->run.used,8);
  if(at>p->stage.bytes||8>p->stage.bytes-at)return -ENOSPC;
  prefill_put32((u8 *)p->stage.cpu+at,0,0x3f800000);
  prefill_put32((u8 *)p->stage.cpu+at,4,accumulate?0x3f800000:0);p->run.used=at+8;
  prefill_reduce_params(params,rows,cols,ldy,shape.parts,accumulate,p->buf.gemm_partials,y,p->list.va+at);
  a=(struct prefill_args){0};prefill_arg(&a,params,224);
  rc=prefill_launch(o,MOS_PREFILL_CUTLASS_SPLIT_REDUCE,DIV_ROUND_UP(cols,32),DIV_ROUND_UP(rows,16),1,32,16,1,0,&a);
  if(!rc){p->parallel_gemms++;p->gemm_partial_output_bytes+=bytes;}return rc;
 }
#endif
 return prefill_cutlass(o,bf16,x,ldx,w,y,ldy,rows,cols,depth,accumulate);
}
/* native_proj: the GGUF blocks dequantized to FP16 in the scratch, then the FP16 product. */
static int prefill_native(struct joint_owner *o,const struct mos_prefill_weight *w,u64 x,u32 ldx,u64 y,u32 ldy,u32 rows) {
 struct prefill_path *p=&o->prefill;struct prefill_args a={0};u32 kernel,elements,bytes;
 int rc=prefill_dequant(o,w->type,&kernel,&elements,&bytes);if(rc)return rc;
 if(!w->native||w->ne0%elements||(u64)w->ne0*w->ne1>p->scratch_elements)return -EINVAL;
 u64 groups=w->ne0/32;
 PA64(&a,w->native);PA64(&a,(u64)w->ne0/elements*bytes);PA64(&a,0);PA64(&a,w->ne1);PA64(&a,groups);PA64(&a,w->ne0);PA64(&a,p->buf.scratch);
 rc=prefill_launch(o,kernel,DIV_ROUND_UP((u64)w->ne1*groups,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
 return prefill_gemm(o,false,x,ldx,p->buf.scratch,y,ldy,rows,w->ne1,w->ne0,0);
}
/* bf16_proj: the BF16 weight on the BF16 activations, then on their low
 * halves when the stage keeps them (STRATA_PREFILL_BF16X2). */
static int prefill_bf16(struct joint_owner *o,const struct mos_prefill_weight *w,u64 x,u64 x_lo,u32 ldx,u64 y,u32 ldy,u32 rows) {
 u32 cols=w->ne1?w->ne1:1;
 if(!w->data)return -EINVAL;
 int rc=prefill_gemm(o,true,x,ldx,w->data,y,ldy,rows,cols,w->ne0,0);
 return rc||!x_lo?rc:prefill_gemm(o,true,x_lo,ldx,w->data,y,ldy,rows,cols,w->ne0,1);
}

/* The hyper-connection read of a half (run_impl "hc read"): the row scales
 * and BF16 image when the previous write did not leave them, the low-rank
 * down projection, SiLU, the up projection mixed into the half's input
 * (mixed, its BF16 and FP16 images) and the inject logits. */
static int prefill_hc_read(struct joint_owner *o,u32 l,u32 half,u32 rows,bool normed) {
 const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;const struct prefill_buffers *b=&o->prefill.buf;
 const struct mos_prefill_weight *wn=half?PF_WEIGHT(l,HC_FFN_NORM):PF_WEIGHT(l,HC_ATTN_NORM);
 const struct mos_prefill_weight *wd=half?PF_WEIGHT(l,HC_FFN_DOWN):PF_WEIGHT(l,HC_ATTN_DOWN);
 const struct mos_prefill_weight *wu=half?PF_WEIGHT(l,HC_FFN_UP):PF_WEIGHT(l,HC_ATTN_UP);
 const struct mos_prefill_weight *wi=half?PF_WEIGHT(l,HC_FFN_INJECT):PF_WEIGHT(l,HC_ATTN_INJECT);
 u32 d=g->n*g->hc;struct prefill_args a;int rc;
 if(!normed) {
  a=(struct prefill_args){0};
  PA64(&a,b->R);PA64(&a,wn->data);PAF(&a,g->eps);PA64(&a,b->grs);PA64(&a,b->xn16);PA64(&a,0);PA64(&a,d);PA32(&a,0);
  rc=prefill_launch(o,MOS_PREFILL_NORM_RS,rows*g->hc,1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
 }
 rc=prefill_bf16(o,wd,b->xn16,0,d,b->lo,g->lr,rows);if(rc)return rc;
 a=(struct prefill_args){0};
 PA64(&a,b->lo);PA64(&a,b->lo16);PA64(&a,0);PA64(&a,(u64)rows*g->lr);
 rc=prefill_launch(o,MOS_PREFILL_SILU,DIV_ROUND_UP((u64)rows*g->lr,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
 a=(struct prefill_args){0};
 if(rows>=PF_UPMIX_MIN) {
  PA64(&a,b->lo16);PA64(&a,wu->data);PA64(&a,b->R);PA64(&a,b->grs);PA64(&a,wn->data);PA64(&a,b->mixed);
  PA64(&a,b->mixed_bf);PA64(&a,b->mixed_h);PA64(&a,b->mixed_bf_lo);PA64(&a,rows);
  rc=prefill_launch(o,MOS_PREFILL_UPMIX,g->n/PF_UPMIX_COLS,DIV_ROUND_UP(rows,PF_UPMIX_ROWS),1,PF_BLOCK,1,1,0,&a);
 } else {
  rc=prefill_bf16(o,wu,b->lo16,0,g->lr,b->gated,d,rows);if(rc)return rc;
  PA64(&a,b->R);PA64(&a,b->grs);PA64(&a,wn->data);PA64(&a,b->gated);PA64(&a,b->mixed);PA64(&a,b->mixed_bf);
  PA64(&a,rows);PA64(&a,b->mixed_h);PA64(&a,b->mixed_bf_lo);
  rc=prefill_launch(o,MOS_PREFILL_MIX_R,DIV_ROUND_UP((u64)rows*g->n,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);
 }
 if(rc)return rc;
 return prefill_bf16(o,wi,b->xn16,0,d,b->inj,PF_INJ_LD,rows);
}
/* The hyper-connection write of a half, fused with the next half's row
 * scales and BF16 image (gr_write_norm_rs) when a next half follows. */
static int prefill_hc_write(struct joint_owner *o,const struct mos_prefill_weight *next,u32 rows) {
 const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;const struct prefill_buffers *b=&o->prefill.buf;
 struct prefill_args a={0};u32 d=g->n*g->hc;
 if(next) {
  PA64(&a,b->R);PA64(&a,b->emb);PA64(&a,b->inj);PA64(&a,PF_INJ_LD);PA64(&a,next->data);PAF(&a,g->eps);PA64(&a,b->grs);
  PA64(&a,b->xn16);PA64(&a,0);PA64(&a,d);PA32(&a,0);
  return prefill_launch(o,MOS_PREFILL_WRITE_NORM_RS,rows*g->hc,1,1,PF_BLOCK,1,1,0,&a);
 }
 PA64(&a,b->R);PA64(&a,b->emb);PA64(&a,b->inj);PA64(&a,PF_INJ_LD);PA64(&a,rows);
 return prefill_launch(o,MOS_PREFILL_WRITE,DIV_ROUND_UP((u64)rows*d,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);
}
/* The GDN half of layer l (its gdn-th GDN layer): projections in, gates,
 * the causal convolution, the recurrence on the session's state (chunked
 * from PF_CHUNKED_MIN rows), the gated norm and the out projection into bo. */
static int prefill_gdn(struct joint_owner *o,u32 l,u32 gdn,u32 rows) {
 const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;const struct prefill_buffers *b=&o->prefill.buf;
 u32 c=g->zv+2*g->hk*g->s,heads=g->hv/g->hk;
 u64 state=o->state_layout.running.gdn+(u64)gdn*o->state_layout.running.gdn_layer_bytes,conv=state+o->prefill.source.weights.state->gdn_conv_offset;
 struct prefill_args a;int rc;
 rc=prefill_slot_address(o,&state);if(rc)return rc;rc=prefill_slot_address(o,&conv);if(rc)return rc;
 rc=prefill_native(o,PF_WEIGHT(l,ATTN_QKV),b->mixed_h,g->n,b->qkv,c,rows);if(rc)return rc;
 rc=prefill_native(o,PF_WEIGHT(l,ATTN_GATE),b->mixed_h,g->n,b->z,g->zv,rows);if(rc)return rc;
 rc=prefill_bf16(o,PF_WEIGHT(l,SSM_ALPHA),b->mixed_bf,b->mixed_bf_lo,g->n,b->ab,2*g->hv,rows);if(rc)return rc;
 rc=prefill_bf16(o,PF_WEIGHT(l,SSM_BETA),b->mixed_bf,b->mixed_bf_lo,g->n,b->ab+(u64)g->hv*sizeof(float),2*g->hv,rows);if(rc)return rc;
 a=(struct prefill_args){0};
 PA64(&a,b->ab);PA64(&a,PF_WEIGHT(l,SSM_DT_BIAS)->data);PA64(&a,PF_WEIGHT(l,SSM_A)->data);PA64(&a,b->gate);PA64(&a,b->beta);PA64(&a,rows);
 rc=prefill_launch(o,MOS_PREFILL_GDN_GATES,DIV_ROUND_UP((u64)rows*g->hv,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
 a=(struct prefill_args){0};
 if(rows<=PF_CONV_TILE) {
  PA64(&a,conv);PA64(&a,b->qkv);PA64(&a,PF_WEIGHT(l,SSM_CONV1D)->data);PA64(&a,b->hbuf);PA64(&a,rows);
  rc=prefill_launch(o,MOS_PREFILL_GDN_CONV,c/PF_CONV_BLOCK,1,1,PF_CONV_BLOCK,1,1,0,&a);if(rc)return rc;
 } else {
  PA64(&a,conv);PA64(&a,b->qkv);PA64(&a,PF_WEIGHT(l,SSM_CONV1D)->data);PA64(&a,b->hbuf);PA64(&a,rows);
  rc=prefill_launch(o,MOS_PREFILL_GDN_CONV_TILED,c/PF_CONV_BLOCK,DIV_ROUND_UP(rows,PF_CONV_TILE),1,PF_CONV_BLOCK,1,1,0,&a);
  if(rc)return rc;
  a=(struct prefill_args){0};
  PA64(&a,conv);PA64(&a,b->qkv);PA64(&a,rows);
  rc=prefill_launch(o,MOS_PREFILL_GDN_CONV_HIST,c/PF_CONV_BLOCK,1,1,PF_CONV_BLOCK,1,1,0,&a);if(rc)return rc;
 }
 a=(struct prefill_args){0};
 PA64(&a,b->hbuf);PAF(&a,g->eps);
 rc=prefill_launch(o,MOS_PREFILL_GDN_L2,2*g->hk,rows,1,g->s,1,1,0,&a);if(rc)return rc;
 if(rows>=PF_CHUNKED_MIN) {
  /* gdn_rec_chunked: per super-block, the chunks' prep then the scan. */
  u64 nb=DIV_ROUND_UP(min_t(u64,PF_GSB,rows),PF_GCH),tsz=nb*g->hv*PF_GCH*PF_GCH*sizeof(float);
  u32 prep=sizeof(float)*(2*PF_GCH*(g->s+1)+2*PF_GCH*(PF_GCH+1));
  u32 scan=sizeof(float)*(3*PF_GCH*(g->s+4)+heads*(g->s*PF_GDV+3*PF_GCH*PF_GDV));
  for(u64 t0=0;t0<rows;t0+=PF_GSB) {
   u32 chunks=DIV_ROUND_UP(min_t(u64,PF_GSB,rows-t0),PF_GCH);
   a=(struct prefill_args){0};
   PA64(&a,b->hbuf);PA64(&a,b->gate);PA64(&a,b->beta);PA64(&a,b->chunk);PA64(&a,b->chunk+tsz);PA64(&a,b->chunk+2*tsz);
   PA64(&a,t0);PA64(&a,rows);
   rc=prefill_launch(o,MOS_PREFILL_GDN_CHUNK_PREP,chunks,g->hk,1,PF_BLOCK,1,1,prep,&a);if(rc)return rc;
   a=(struct prefill_args){0};
   PA64(&a,state);PA64(&a,b->hbuf);PA64(&a,b->beta);PA64(&a,b->chunk);PA64(&a,b->chunk+tsz);PA64(&a,b->chunk+2*tsz);
   PA64(&a,b->y);PA64(&a,t0);PA32(&a,chunks);PA64(&a,rows);
   rc=prefill_launch(o,MOS_PREFILL_GDN_CHUNK_SCAN,g->hk,g->s/PF_GDV,1,128*heads,1,1,scan,&a);if(rc)return rc;
  }
 } else {
  a=(struct prefill_args){0};
  PA64(&a,state);PA64(&a,b->hbuf);PA64(&a,b->gate);PA64(&a,b->beta);PA64(&a,b->y);PA64(&a,rows);
  rc=prefill_launch(o,MOS_PREFILL_GDN_REC_KH3,g->hk*(g->s/PF_CB),1,1,PF_CB,PF_RG,heads,0,&a);if(rc)return rc;
 }
 a=(struct prefill_args){0};
 PA64(&a,b->z);PA64(&a,PF_WEIGHT(l,SSM_NORM)->data);PAF(&a,g->eps);PA64(&a,b->y);PA64(&a,b->y_h);PA64(&a,g->zv);
 rc=prefill_launch(o,MOS_PREFILL_GDN_OUT_NORM,rows,g->hv,1,g->s,1,1,0,&a);if(rc)return rc;
 return prefill_native(o,PF_WEIGHT(l,SSM_OUT),b->y_h,g->zv,b->emb,g->n,rows);
}

/* ggml's MMQ for one Expert group (mmq::Context::run -> mul_mat_q_case ->
 * mul_mat_q_switch_J -> launch_mul_mat_q): the J with the fewest column
 * tiles whose shared memory fits, stream-k blocks, and the fixup when the
 * tiles do not divide among them. The rows come from ggml's own table. */
enum {PF_MMQ_GROUP=16,PF_MMQ_TAIL=4096,PF_STAGE_GROUP=32,PF_QUANT_BLOCK=128,PF_Q8_BLOCK=144,PF_Q8_VALUES=128,
 PF_SHARED_LIMIT=100*1024};
struct prefill_fastdiv {u32 mp,l,d;};
static struct prefill_fastdiv prefill_fastdiv(u32 d) {
 u32 l=0;while(l<32&&(1ULL<<l)<d)l++;
 return (struct prefill_fastdiv){(u32)(((1ULL<<32)*((1ULL<<l)-d))/d+1),l,d};
}
#define PAFD(p,x) do{struct prefill_fastdiv _f=prefill_fastdiv(x);prefill_arg(p,&_f,12);}while(0)
static u64 prefill_q8_bytes(u64 rows,u64 cols) {return rows*ALIGN(cols,512)/PF_Q8_VALUES*PF_Q8_BLOCK+PF_Q8_VALUES*PF_Q8_BLOCK;}
struct prefill_product {u32 type,w_rows,w_cols,n,total_rows,max_rows,ld_dst;u64 w,expert_bytes,xq,bounds,ids,dst;};
static int prefill_mmq(struct joint_owner *o,const struct prefill_product *q) {
 struct prefill_path *p=&o->prefill;const struct mos_prefill_mmq *best=NULL;struct prefill_args a;
 u32 fallback=q->w_rows%128!=0,elements,bytes,best_tiles=~0U;int rc;
 rc=prefill_blocks(o,q->type,&elements,&bytes);if(rc)return rc;
 for(u32 r=0;r<p->source.mmq_rows&&best_tiles>1;r++) {
  const struct mos_prefill_mmq *m=p->source.mmq+r;
  if(m->type!=q->type||m->fallback!=fallback||m->shared>PF_SHARED_LIMIT)continue;
  u32 tiles=DIV_ROUND_UP(q->max_rows,m->j);
  if(tiles<best_tiles){best=m;best_tiles=tiles;}
 }
 if(!best)return -EOPNOTSUPP;
 u32 nty=DIV_ROUND_UP(q->w_rows,best->i),ntx=DIV_ROUND_UP(q->max_rows,best->j),ntiles=ntx*nty*q->n;
 u32 grid=nty,gy=ntx,gz=q->n,fixup=0;
 if(best->stream_k) {
  u32 waves=DIV_ROUND_UP(ntiles,p->units),efficiency=100*ntiles/(p->units*waves);
  grid=efficiency>=90?ntiles:p->units;gy=gz=1;fixup=ntiles%grid!=0;
  if(fixup&&(u64)grid*best->i*best->j*sizeof(float)>p->fixup_bytes)return -ENOSPC;
 }
 a=(struct prefill_args){0};
 PA64(&a,q->w);PA64(&a,q->xq);PA64(&a,q->ids);PA64(&a,q->bounds);PA64(&a,q->dst);PA64(&a,fixup?p->buf.fixup:0);PA64(&a,0);
 PAFD(&a,q->w_cols/elements);PA32(&a,q->w_rows);PA32(&a,q->total_rows);PA32(&a,q->w_cols/elements);PA32(&a,q->total_rows);
 PA32(&a,q->ld_dst);PAFD(&a,1);PAFD(&a,q->n);PA32(&a,q->expert_bytes/bytes);PA32(&a,0);PA32(&a,0);
 PAFD(&a,1);PAFD(&a,1);PA32(&a,0);PA32(&a,0);PA32(&a,0);PAFD(&a,ntx);
 rc=prefill_launch(o,best->kernel,grid,gy,gz,32,best->threads/32,1,best->shared,&a);if(rc||!fixup)return rc;
 a=(struct prefill_args){0};
 PA64(&a,q->ids);PA64(&a,q->bounds);PA64(&a,q->dst);PA64(&a,p->buf.fixup);PAFD(&a,q->w_cols/elements);
 PA32(&a,q->w_rows);PA32(&a,q->total_rows);PA32(&a,q->ld_dst);PAFD(&a,q->n);PA32(&a,0);PAFD(&a,1);PA32(&a,0);PAFD(&a,ntx);
 return prefill_launch(o,best->fixup,grid,best->i/32,1,32,best->threads/64,1,0,&a);
}
/* quantize_mmq_q8_1 for the weight type's layout: a scatter writes each
 * token once to all its grouped rows (slot), else rows in order. */
static int prefill_quantize(struct joint_owner *o,u32 type,u64 x,u64 slot,u64 xq,u32 cols,u32 rows,u32 out_rows,u32 per_token) {
 struct prefill_path *p=&o->prefill;const struct mos_prefill_mmq *m=NULL;struct prefill_args a={0};u64 width=ALIGN(cols,512);
 for(u32 r=0;r<p->source.mmq_rows&&!m;r++)if(p->source.mmq[r].type==type)m=p->source.mmq+r;
 if(!m||m->layout>=p->source.quantize_rows)return -EOPNOTSUPP;
 u32 kernel=p->source.quantize[m->layout][slot!=0];
 if(kernel>=p->source.kernels)return -EOPNOTSUPP;
 PA64(&a,x);PA64(&a,slot);PA64(&a,xq);PA64(&a,cols);
 if(slot){PA64(&a,0);PA64(&a,cols);PA64(&a,0);}
 else{PA64(&a,cols);PA64(&a,(u64)rows*cols);PA64(&a,(u64)rows*cols);}
 PA64(&a,width);PA32(&a,out_rows);PA32(&a,1);PA32(&a,per_token);
 return prefill_launch(o,kernel,rows,DIV_ROUND_UP(width,4*PF_QUANT_BLOCK),1,PF_QUANT_BLOCK,1,1,0,&a);
}

/* The shared Expert's scalar gate per token: Strata's bf16_f32_mmvf_multi_kernel (a BF16 row
 * against FP32 activations, eight tokens a launch), its block size chosen by the depth as
 * mmvf_block_size does. */
static int prefill_gate(struct joint_owner *o,const struct mos_prefill_weight *w,u64 x,u64 y,u32 rows) {
 static const u32 kernels[]={MOS_PREFILL_MMVF_32,MOS_PREFILL_MMVF_64,MOS_PREFILL_MMVF_96,MOS_PREFILL_MMVF_128,
  MOS_PREFILL_MMVF_160,MOS_PREFILL_MMVF_192,MOS_PREFILL_MMVF_224,MOS_PREFILL_MMVF_256};
 u32 depth=w->ne0,best=32,iterations=(depth+63)/64;
 if(!w->data||depth&1)return -EINVAL;
 for(u32 c=64;c<=256;c+=32){u32 it=(depth+2*c-1)/(2*c);if(it<iterations){iterations=it;best=c;}}
 for(u32 t0=0;t0<rows;t0+=8) {
  struct prefill_args a={0};u32 n=min_t(u32,8,rows-t0);
  PA64(&a,x+(u64)t0*depth*sizeof(float));PA64(&a,depth);PA64(&a,w->data);PA64(&a,y+(u64)t0*sizeof(float));PA64(&a,1);PA32(&a,depth);PA32(&a,n);
  int rc=prefill_launch(o,kernels[(best-32)/32],1,1,1,best,1,1,0,&a);if(rc)return rc;
 }
 return 0;
}
/* Append Rust's original-operator composition to this same Program list.
 * Placement policy is frozen by the chunk's canonical input epoch scope. */
static int prefill_choice_op(void *context,const struct mos_flash_choice_op *op) {
 struct prefill_args a={0};
 if(op->used>sizeof(op->args))return -EINVAL;
 memcpy(a.data,op->args,op->used);a.used=op->used;
 return prefill_launch(context,op->role,op->grid,1,1,op->block,1,1,op->shared,&a);
}
static int prefill_choice(struct joint_owner *o,u32 l,bool armed) {
 struct prefill_path *p=&o->prefill;const struct mos_prefill_geometry *g=p->source.weights.geometry;
 u8 *ram=(u8 *)p->host.cpu+p->choice_host;
 u32 *take=(u32 *)(ram+p->choice.take),*cp=(u32 *)(ram+p->choice.cpu_patch),*gp=(u32 *)(ram+p->choice.gpu_patch);
 u32 cpu=0,gpu=0;
 for(u32 e=0;e<g->experts;e++) {
  const struct mos_strata_residency *r=o->instance.tier.residency+(u64)l*g->experts+e;
  bool resident=(r->flags&MOS_STRATA_GPU)&&r->gpu_va&&r->slot>=0;
  if(resident||!(r->flags&MOS_STRATA_RAM)){cp[2*cpu]=e;cp[2*cpu+1]=0;cpu++;}
  if(resident){gp[2*gpu]=e;gp[2*gpu+1]=0;gpu++;}
 }
 /* Only policy parameters are host data. Counts, candidates, stable ranks,
  * the selected prefix and its row budget are produced on the device. */
 for(u32 n=0;n<=g->experts;n++) {
  if(!armed)take[n]=0;
  else if(o->policy.cpu_share_permille==PF_CPU_SHARE_AUTO)
   take[n]=prefill_share_take(p->share_c_ema,p->share_g_ema,n,g->experts);
  else take[n]=min_t(u32,g->experts,((u64)n*o->policy.cpu_share_permille+500)/1000);
 }
 struct mos_flash_choice_input input={.experts=g->experts,.entries=p->source.chunk*g->top_k,
  .cpu_patches=cpu,.gpu_patches=gpu,.host=p->host.va+p->choice_host,.device=p->buf.gu,.counts=p->group_tables.va+p->cnt,
  .roles={MOS_PREFILL_GROUP_COUNT,MOS_PREFILL_CHOICE_SCAN,MOS_PREFILL_CHOICE_MAP,MOS_PREFILL_CHOICE_PATCH,
   MOS_PREFILL_CHOICE_GATHER,MOS_PREFILL_CHOICE_DIAGONAL,MOS_PREFILL_CHOICE_COPY}};
 int rc=mos_flash_choice_compose(&input,o,prefill_choice_op);
 if(!rc)p->choice_readback=true;
 return rc;
}
/* GPU-produced row metadata belongs to the same route H/END receipt.
 * Previous-layer workers finish before this route through their existing X
 * join; current workers are created only after its complete readback. */
static int prefill_rows(struct joint_owner *o,u32 l,u32 rows,bool choice) {
 struct prefill_path *p=&o->prefill;const struct mos_prefill_geometry *g=p->source.weights.geometry;
 u32 *tier=(u32 *)((u8 *)p->host.cpu+p->choice_host+p->rows.tiers);
 for(u32 e=0;e<g->experts;e++) {
  const struct mos_strata_residency *r=o->instance.tier.residency+(u64)l*g->experts+e;
  bool resident=(r->flags&MOS_STRATA_GPU)&&r->gpu_va&&r->slot>=0;
  tier[e]=p->resident_prefix&&!resident?1:0;
 }
 struct mos_flash_choice_input input={.experts=g->experts,.entries=p->source.chunk*g->top_k,
  .host=p->host.va+p->choice_host,.device=p->buf.gu,.counts=p->group_tables.va+p->cnt,
  .roles={MOS_PREFILL_GROUP_COUNT,MOS_PREFILL_CHOICE_SCAN,MOS_PREFILL_CHOICE_MAP,MOS_PREFILL_CHOICE_PATCH,
   MOS_PREFILL_CHOICE_GATHER,MOS_PREFILL_CHOICE_DIAGONAL,MOS_PREFILL_CHOICE_COPY}};
 struct mos_flash_rows_input row={.ids=p->host.va+p->ids,.slot=p->group_tables.va+p->slot,
  .src=p->host.va+p->src,.bounds=p->group_tables.va+p->bounds,.rows=rows,.top_k=g->top_k,
  .place_role=MOS_PREFILL_GROUP_PLACE,.choice=choice};
 int rc=mos_flash_rows_compose(&input,&row,o,prefill_choice_op);
 if(!rc)p->choice_readback=true;
 return rc;
}
/* The MoE half up to its readback (run_impl): the hyper-connection read,
 * the router on the BF16 input and its low half, and the top-k route. */
static int prefill_moe_route(struct joint_owner *o,u32 l,u32 rows,bool normed) {
 const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;struct prefill_path *p=&o->prefill;
 const struct prefill_buffers *b=&p->buf;struct prefill_args a={0};
 int rc=prefill_hc_read(o,l,1,rows,normed);if(rc)return rc;
 rc=prefill_bf16(o,PF_WEIGHT(l,FFN_GATE_INP),b->mixed_bf,b->mixed_bf_lo,g->n,b->logits,g->experts,rows);if(rc)return rc;
 /* route_kernel<16> holds 16 x 32 experts a lane group, as Strata picks it. */
 if(g->experts!=16*32||g->top_k!=10)return -EOPNOTSUPP;
 PA64(&a,b->logits);PA64(&a,p->host.va+p->ids);PA64(&a,b->w);PA64(&a,rows);
 rc=prefill_launch(o,MOS_PREFILL_ROUTE16,DIV_ROUND_UP(rows,8),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
 /* LIST publishes this zero initializer before either QMD. The count kernel
  * writes VRAM atomically; the terminal Run copies only its E counters back. */
 memset((u8 *)p->host.cpu+p->cnt,0,g->experts*sizeof(u32));
 a=(struct prefill_args){0};
 PA64(&a,p->host.va+p->ids);PA64(&a,(u64)rows*g->top_k);PA32(&a,g->experts);PA64(&a,p->group_tables.va+p->cnt);
 rc=prefill_launch(o,MOS_PREFILL_GROUP_COUNT,DIV_ROUND_UP(rows*g->top_k,PF_BLOCK),1,1,PF_BLOCK,1,1,g->experts*sizeof(u32),&a);if(rc)return rc;
 p->counts_readback=true;
 p->share_wall_active=false;
 memset((u8 *)p->host.cpu+p->choice_host+p->choice.flags,0,(g->experts+1)*sizeof(u32));
 bool share=o->policy.cpu_share_permille&&p->use_cc&&p->hmix.cpu&&rows<1024;
 bool choose=share;
 /* Previous-layer CPU tasks run when this chain is posted in submit().
  * Choice commands use separate scratch and must preserve those tasks. */
 if(share&&o->policy.cpu_share_permille==PF_CPU_SHARE_AUTO) {
  p->share_wall_arm=prefill_share_arm(&p->share_gate,l);
  p->share_wall_set=(p->share_gate.layers-1)&1;p->share_wall_active=true;
  u32 at=PF_SEM_WALL+32*p->share_wall_set;
  /* This pair was observed before its reuse two layers later. Unlike G0/G1
   * it must survive run_start between this route and its Expert walk. */
  memset((u8 *)p->push->cpu+at,0,32);
  rc=prefill_share_boundary(o,at,false);if(rc)return rc;
  p->share_wall_route=true;
  share=p->share_wall_arm;
 }
 if(choose){rc=prefill_choice(o,l,share);if(rc)return rc;}
 rc=prefill_rows(o,l,rows,choose);if(rc)return rc;
 if(share){p->d2h=true;p->d2h_rows=rows;}
 return 0;
}
/* After the readback: Strata's host grouping and its staged walk (chunks
 * below stream_all_min, CPU share off). Experts in VRAM are read in place;
 * the others come up through the ring of PF_STAGE_GROUP slots, half a
 * ring a group, copied while the previous group computes. Each group of
 * PF_MMQ_GROUP Experts is gathered for GU, then one global SwiGLU/H
 * quantization, then each down plane. All products share the same row space.
 * The shared Expert follows the readback (stream_ahead), and the
 * combine writes R, fused with the next layer's norm when one follows. */
/* While a chunk's walk runs, the tier may swap its Experts (policy plan ->
 * placement) between two reads of the residency table. A swapped-out Expert
 * loses its RAM view under the walk, which then finds flags=DISK mid-chunk
 * (g186: layer 18, expert 214). A chunk freezes every possible Expert input
 * before routing, retaining epochs through the final compute/copy fence. */
/* Freeze placement before the first route, so device decisions and every
 * later layer use the same operands. MTP draft is a separate fenced Op. */
static int prefill_inputs_begin(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;
 if(!p->input_count||o->instance.tier.group.count!=p->input_count)return -EINVAL;
 return mos_inputs_begin(&p->inputs,&o->instance.tier.group,
  (const u32 *)((const u8 *)p->host.cpu+p->input_keys),p->input_count,0,
  (struct mos_input_lease *)((u8 *)p->host.cpu+p->pins),p->input_count);
}
/* Copy-free groups read their resident blobs and may follow the current
 * chain, including a preceding streamed group. Its pending copies still
 * precede that complete chain. Close BEFORE adding a new group's copies. */
static int prefill_group_start(struct joint_owner *o,const struct mos_residency *table,
 const u32 *order,u32 first,u32 count) {
 if(mos_prefill_group_needs_copy(table,order,first,count))return prefill_segment(o);
 if(o->prefill.run.count)o->prefill.resident_chain_groups++;
 return 0;
}
/* Retire the current run before reusing the fixed warm staging prefix or
 * either ring half. Preserve the FIRST actual G0 timestamp across epochs;
 * intermediate runs do not yet have a G1 observation to publish. */
static int prefill_disk_flush(struct joint_owner *o,u32 group) {
 struct prefill_path *p=&o->prefill;bool pending=p->share_gpu_pending;
 p->share_gpu_pending=false;
 int rc=prefill_submit(o);if(rc){p->share_gpu_pending=pending;return rc;}
 if(pending&&!p->share_gpu_first_ns)
  p->share_gpu_first_ns=READ_ONCE(*(u64 *)((u8 *)p->push->cpu+PF_SEM_G0+8));
 rc=prefill_run_start(o);if(rc)return rc;
 p->share_gpu_pending=pending;p->ring_epoch=group;p->disk_groups++;return 0;
}
/* One original typed Expert input, one existing warm RAM prefix and one
 * real CE transfer into this group's ring. No all-layer cache admission or
 * CPU packing copy. The same scratch cannot be overwritten before its exact
 * CE ticket retires; uncertain disk/CE ownership remains in the owner. */
static int prefill_disk_copy(struct joint_owner *o,u32 layer,u32 expert,u64 ring) {
 struct prefill_path *p=&o->prefill;const struct mos_expert_layer *l=o->layers+layer;
 if(p->disk_ticket||p->disk_input.state!=MOS_EXPERT_EMPTY)return -EBUSY;
 if(!o->expert_stage.cpu||l->format->blob_bytes>o->expert_stride)return -ENOSPC;
 int rc=mos_expert_input_start(&p->disk_input,l->tensors,l->format,expert,
  MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,o->expert_stage.cpu,o->expert_stride);
 if(rc)return rc;
 u64 begin=role_now_ns(),end=begin+PF_WAIT_NS;
 while(!(rc=mos_expert_input_poll(&p->disk_input))){if(role_now_ns()>=end)return -ETIMEDOUT;role_pause();}
 if(rc<0){int retired=mos_expert_input_retire(&p->disk_input);return retired?-117:rc;}
 p->disk_input_bytes+=p->disk_input.copied_bytes;
 rc=mos_expert_input_retire(&p->disk_input);if(rc)return rc;
 u64 signal=o->frame.va+o->release_offset+o->copy_release_offset;
 struct mos_native_dma copy={o->expert_stage.va,ring,signal,l->format->blob_bytes,1};
 u64 push=o->expert_stage.va+o->placement_command_offset;
 u32 *commands=(void *)((u8 *)o->expert_stage.cpu+o->placement_command_offset);
 rc=mos_native_dma_pushbuffer(&copy,commands);if(rc)return rc;
 p->disk_cc=p->use_cc;
 struct mos_native_channel *channel=p->disk_cc?mos_ce_transfer_channel(&o->copy_transfer):&o->channel;
 rc=mos_native_post(channel,push,17,(u32 *)((u8 *)o->frame.cpu+o->release_offset+o->copy_release_offset),1,&p->disk_ticket);
 if(rc)return rc;
 end=role_now_ns()+PF_WAIT_NS;
 while(!(rc=mos_native_poll(channel,p->disk_ticket))){
  if(role_now_ns()>=end)return -ETIMEDOUT;
  u32 *word=NULL,expected=0;
  if(mos_native_release_word(channel,&word,&expected)!=1||!word)return -EUCLEAN;
  mos_role_wait_word(word,expected,4096);
 }
 if(rc!=1)return rc;
 p->disk_ticket=0;p->disk_experts++;p->copy_count++;p->copy_bytes+=copy.bytes;
 p->disk_wait_ns+=role_now_ns()-begin;return 0;
}
/* Original fused::place_kernel: published fill offsets are its only table
 * input. Slot stays device-owned; src is a coherent RAM output consumed by
 * CPU workers only after this exact generation's SYS release. */
/* Gather only the current product's plane. Both passes share the same
 * monotonic ring-reader sequence, including across disk-flush epochs. */
static int prefill_moe_gather(struct joint_owner *o,u32 l,const u32 *order,u32 first,u32 count,
 u32 group,bool gate_up,u64 gub,u64 db) {
 struct prefill_path *p=&o->prefill;const struct prefill_buffers *b=&p->buf;
 const struct mos_prefill_geometry *g=p->source.weights.geometry;
 const struct mos_strata_expert_format *f=&o->instance.binding.image->formats[l];
 struct {u64 blob[PF_MMQ_GROUP];s64 up,down,gu_stride,d_stride,tail;} ga={0};
 u64 half=gub/2;int rc;
 if(!count||count>PF_MMQ_GROUP)return -EINVAL;
 if(gub%32||db%16||f->up_offset%16||f->down_offset%16||gub>0xffffffffU||db>0xffffffffU
  ||half>f->blob_bytes||f->up_offset>f->blob_bytes-half
  ||db>f->blob_bytes||f->down_offset>f->blob_bytes-db)return -EINVAL;
 bool disk=mos_prefill_group_needs_disk(o->instance.tier.residency+(u64)l*g->experts,order,first,count);
 if(disk){rc=prefill_disk_flush(o,group);if(rc)return rc;}
 rc=prefill_group_start(o,o->instance.tier.residency+(u64)l*g->experts,order,first,count);if(rc)return rc;
 for(u32 i=0;i<count;i++) {
  const struct mos_strata_residency *r=o->instance.tier.residency+(u64)l*g->experts+order[first+i];
  if((r->flags&MOS_STRATA_GPU)&&r->gpu_va&&r->slot>=0){ga.blob[i]=r->gpu_va;if(gate_up)p->resident++;continue;}
  u64 ring=b->ring+(u64)prefill_ring_slot(group,i,PF_STAGE_GROUP,PF_MMQ_GROUP)*p->ring_stride;
  if(!(r->flags&(MOS_STRATA_GPU|MOS_STRATA_RAM))) {
   rc=prefill_disk_copy(o,l,order[first+i],ring);if(rc)return rc;
  } else {
   if(!(r->flags&MOS_STRATA_RAM)||!r->ram_gpu_va)return -ENODATA;
   p->ring_wait=prefill_ring_reuse_wait(group,p->ring_epoch);
   if(gate_up) {
    if(f->up_offset==half)rc=prefill_copy(p,r->ram_gpu_va,ring,gub);
    else {
     rc=prefill_copy(p,r->ram_gpu_va,ring,half);if(rc)return rc;
     rc=prefill_copy(p,r->ram_gpu_va+f->up_offset,ring+f->up_offset,half);
    }
   } else rc=prefill_copy(p,r->ram_gpu_va+f->down_offset,ring+f->down_offset,db);
   if(rc)return rc;
  }
  ga.blob[i]=ring;
 }
 ga.up=f->up_offset/16;ga.down=f->down_offset/16;ga.gu_stride=gub/16;ga.d_stride=db/16;
 u64 na=gate_up?gub/32:0,nc=gate_up?0:db/16,nz=PF_MMQ_TAIL/16;
 struct prefill_args a={0};prefill_arg(&a,&ga,sizeof(ga));PA32(&a,0);PA32(&a,count);
 PA64(&a,na);PA64(&a,nc);PA64(&a,nz);PA64(&a,b->grp_gu);PA64(&a,b->grp_d);PA64(&a,0);
 rc=prefill_launch(o,MOS_PREFILL_GROUP_GATHER,DIV_ROUND_UP(2*na+nc+2*nz,PF_BLOCK),count,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
 if(p->use_cc){
  rc=mos_native_secondary_release(p->run.last,p->push->va+PF_SEM_RING,group+1,0);if(rc)return rc;
  p->ring_release_count++;
 }
 return 0;
}
/* One row numbering for GU, H/Hq and D. No group-relative bounds, sliced
 * H buffers or host-computed row0/row-count operands enter these products. */
static int prefill_moe_products(struct joint_owner *o,u32 l,const u32 *order,const u32 *cnt,
 u32 ng,u32 rows_gpu,u32 entries,u64 gub,u64 db) {
 struct prefill_path *p=&o->prefill;const struct prefill_buffers *b=&p->buf;
 const struct mos_prefill_geometry *g=p->source.weights.geometry;
 const struct mos_strata_expert_format *f=&o->instance.binding.image->formats[l];
 u32 groups=DIV_ROUND_UP(ng,PF_MMQ_GROUP);int rc;
 for(u32 phase=0;phase<2;phase++) {
  if(phase&&rows_gpu) {
   struct prefill_args a={0};PA64(&a,b->gu);PA64(&a,b->h);PA64(&a,rows_gpu);PA64(&a,g->ff);PA8(&a,0);
   rc=prefill_launch(o,MOS_PREFILL_MMQ_SWIGLU,DIV_ROUND_UP((u64)rows_gpu*g->ff,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
   rc=prefill_quantize(o,f->down_type,b->h,0,b->hq,g->ff,rows_gpu,entries,0);if(rc)return rc;
  }
  for(u32 q=0;q<groups;q++) {
   u32 first=q*PF_MMQ_GROUP,count=min_t(u32,PF_MMQ_GROUP,ng-first),most=0;
   for(u32 i=0;i<count;i++)most=max_t(u32,most,cnt[order[first+i]]);
   rc=prefill_moe_gather(o,l,order,first,count,phase*groups+q,phase==0,gub,db);if(rc)return rc;
   struct prefill_product product={.type=phase?f->down_type:f->gu_type,
    .w_rows=phase?g->n:2*g->ff,.w_cols=phase?g->ff:g->n,.n=count,
    .total_rows=entries,.max_rows=most,.ld_dst=phase?g->n:2*g->ff,
    .w=phase?b->grp_d:b->grp_gu,.expert_bytes=phase?db:gub,.xq=phase?b->hq:b->xq,
    .bounds=p->group_tables.va+p->bounds+(u64)first*4,.ids=p->group_tables.va+p->identity,.dst=phase?b->dm:b->gu};
   rc=prefill_mmq(o,&product);if(rc)return rc;
  }
 }
 return 0;
}
static int prefill_moe_walk(struct joint_owner *o,u32 l,u32 rows,const struct mos_prefill_weight *next) {
 const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;struct prefill_path *p=&o->prefill;
 const struct prefill_buffers *b=&p->buf;struct prefill_args a;
 u8 *host=p->host.cpu;
 const u32 *bounds=(const u32 *)(host+p->bounds),*cnt=(const u32 *)(host+p->cnt),*order=(const u32 *)(host+p->order);
 u32 e_count=g->experts,k=g->top_k,entries=rows*k,ff=g->ff,two=2*g->ff;int rc;
 const struct mos_strata_expert_format *f=&o->instance.binding.image->formats[l];
 u32 gu_elements,gu_bytes,d_elements,d_bytes;
 if(f->tail_offset)return -EOPNOTSUPP;   /* scaled (NVFP4) formats take swiglu_scaled; not this pack */
 p->share_gpu_first_ns=0;
 p->walk_layer=l;p->cpu_experts_layer=0;   /* the layer this walk serves, for the per-layer share measurement */
 if((rc=prefill_blocks(o,f->gu_type,&gu_elements,&gu_bytes))||(rc=prefill_blocks(o,f->down_type,&d_elements,&d_bytes)))return rc;
 u64 gub=(u64)two*(g->n/gu_elements)*gu_bytes,db=(u64)g->n*(ff/d_elements)*d_bytes;
 /* Validate device row descriptors; no owner routing or prefix sum. */
 u32 counted=0;for(u32 e=0;e<e_count;e++) {
  u32 routed=READ_ONCE(cnt[e]);if(routed>entries-counted)return -ERANGE;counted+=routed;
 }
 if(counted!=entries)return -ERANGE;
 const u32 *chosen=(const u32 *)(host+p->choice_host+p->choice.flags);
 u32 n=order[e_count],ng=order[e_count+1],rows_gpu=order[e_count+2],streamed=READ_ONCE(chosen[e_count]);
 if(!n||n>e_count||ng>n||rows_gpu>entries||streamed>n||n-ng>streamed)return -ERANGE;
 if(entries-rows_gpu>PF_CPU_ROWS_MAX)return -ERANGE;
 if(bounds[0]||bounds[n]!=entries||bounds[ng]!=rows_gpu)return -ERANGE;
 for(u32 e=0;e<e_count;e++)if(chosen[e]>1||(chosen[e]&&(!cnt[e]||cnt[e]>8)))return -ERANGE;
 u64 seen[16]={0}; /* the original scan admits at most1024 Expert threads */
 for(u32 j=0;j<n;j++) {
  u32 e=order[j];if(e>=e_count||seen[e/64]&(1ULL<<(e%64)))return -ERANGE;
  seen[e/64]|=1ULL<<(e%64);
  if(bounds[j]>bounds[j+1]||bounds[j+1]>entries||bounds[j+1]-bounds[j]!=cnt[e]||!cnt[e]
   ||!!chosen[e]!=(j>=ng))return -ERANGE;
 }
 p->share_take[l]=n-ng;

 /* The shared Expert, on the half's input. */
 rc=prefill_native(o,PF_WEIGHT(l,FFN_GATE_SHEXP),b->mixed_h,g->n,b->sgate,ff,rows);if(rc){pr_err("ROLE_FLASH_PREFILL_WALK_ERROR status=%d line=%d layer=%u\n",rc,__LINE__,l);return rc;}
 rc=prefill_native(o,PF_WEIGHT(l,FFN_UP_SHEXP),b->mixed_h,g->n,b->sup,ff,rows);if(rc){pr_err("ROLE_FLASH_PREFILL_WALK_ERROR status=%d line=%d layer=%u\n",rc,__LINE__,l);return rc;}
 a=(struct prefill_args){0};PA64(&a,b->sgate);PA64(&a,b->sup);PA64(&a,b->sh_h);PA64(&a,rows);
 rc=prefill_launch(o,MOS_PREFILL_SWIGLU_PAIR,DIV_ROUND_UP((u64)rows*ff,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc){pr_err("ROLE_FLASH_PREFILL_WALK_ERROR status=%d line=%d layer=%u\n",rc,__LINE__,l);return rc;}
 rc=prefill_native(o,PF_WEIGHT(l,FFN_DOWN_SHEXP),b->sh_h,ff,b->shared,g->n,rows);if(rc){pr_err("ROLE_FLASH_PREFILL_WALK_ERROR status=%d line=%d layer=%u\n",rc,__LINE__,l);return rc;}
 rc=prefill_gate(o,PF_WEIGHT(l,FFN_GATE_INP_SHEXP),b->mixed,b->sg,rows);if(rc){pr_err("ROLE_FLASH_PREFILL_WALK_ERROR status=%d line=%d layer=%u\n",rc,__LINE__,l);return rc;}
 /* Each token's activations once to all its grouped rows. */
 rc=prefill_quantize(o,f->gu_type,b->mixed,p->group_tables.va+p->slot,b->xq,g->n,rows,entries,k);if(rc){pr_err("ROLE_FLASH_PREFILL_WALK_ERROR status=%d line=%d layer=%u\n",rc,__LINE__,l);return rc;}
 p->share_gpu_experts=streamed-(n-ng);p->share_gpu_layer=l;
 if(p->share_gpu_experts) {
  rc=prefill_share_boundary(o,PF_SEM_G0,true);if(rc)return rc;
  p->share_gpu_pending=true;
 }

 rc=prefill_moe_products(o,l,order,cnt,ng,rows_gpu,entries,gub,db);
 if(rc)return rc;
 rc=p->share_gpu_pending?prefill_share_boundary(o,PF_SEM_G1,true):prefill_segment(o);
 if(rc){pr_err("ROLE_FLASH_PREFILL_WALK_ERROR status=%d line=%d layer=%u\n",rc,__LINE__,l);return rc;}
 if(ng<n) {   /* the CPU Experts: tasks of <= 8 tokens, run after this layer's run is posted; their rows go to dm once the CPU flag is set */
  u32 nt=0;
  for(u32 j=ng;j<n;j++) {
   u32 e=order[j],row0=bounds[j];
   for(u32 t0=0;t0<cnt[e];t0+=8) {
    if(nt>=PF_CPU_TASKS_MAX)return -ENOSPC;
    p->cpu_task[nt++]=(struct prefill_cpu_task){NULL,l,e,row0+t0,min_t(u32,8,cnt[e]-t0)};
   }
  }
  p->cpu_n_tasks=nt;p->cpu_rows_gpu=rows_gpu;p->cpu_experts+=n-ng;p->cpu_rows_total+=entries-rows_gpu;
  p->cpu_layer=l;p->cpu_experts_layer=n-ng;
  rc=prefill_cpu_join(o,b->dm+(u64)rows_gpu*g->n*sizeof(float),(entries-rows_gpu)*g->n*sizeof(float));
  if(rc)return rc;
 }
 if(p->share_wall_active&&streamed&&(!p->share_wall_arm||ng<n)&&l+1!=p->share_gate.first_layer1) {
  rc=prefill_share_mark(o,PF_SEM_WALL+32*p->share_wall_set+16);
  if(rc)return rc;
  p->share_wall_pending=true;p->share_wall_pending_set=p->share_wall_set;
  p->share_wall_pending_arm=p->share_wall_arm?2:1;
  p->share_wall_layer=l;p->share_wall_streamed=streamed;
 }

 a=(struct prefill_args){0};
 if(next) {
  u32 d=g->n*g->hc;
  PA64(&a,b->dm);PA64(&a,p->group_tables.va+p->slot);PA64(&a,b->w);PA64(&a,b->shared);PA64(&a,b->sg);PA64(&a,0);PA64(&a,b->R);
  PA64(&a,b->inj);PA64(&a,PF_INJ_LD);PA64(&a,next->data);PAF(&a,g->eps);PA64(&a,b->grs);PA64(&a,b->xn16);PA64(&a,0);
  PA64(&a,d);PA32(&a,0);
  return prefill_launch(o,MOS_PREFILL_MOE_COMBINE_WRITE_NORM_RS,rows,1,1,PF_BLOCK,1,1,0,&a);
 }
 PA64(&a,b->dm);PA64(&a,p->group_tables.va+p->slot);PA64(&a,b->w);PA64(&a,b->shared);PA64(&a,b->sg);PA64(&a,b->emb);PA64(&a,rows);PA64(&a,0);
 rc=prefill_launch(o,MOS_PREFILL_MOE_COMBINE4,DIV_ROUND_UP((u64)rows*(g->n/4),PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc){pr_err("ROLE_FLASH_PREFILL_WALK_ERROR status=%d line=%d layer=%u\n",rc,__LINE__,l);return rc;}
 return prefill_hc_write(o,NULL,rows);
}

/* rms_rows: rows of `cols` values normed in place, each row's weights the same vector. */
static int prefill_rms_rows(struct joint_owner *o,u64 x,const struct mos_prefill_weight *w,u32 rows,u32 cols,u32 ld) {
 struct prefill_args a={0};
 PA64(&a,x);PA64(&a,w->data);PA64(&a,cols);PA64(&a,ld);PAF(&a,o->prefill.source.weights.geometry->eps);
 return prefill_launch(o,MOS_PREFILL_RMS_ROWS,rows,1,1,PF_BLOCK,1,1,0,&a);
}
/* The rotary constants the window launched its kernels with, as the
 * arguments rope_kernel and the indexer's appends take (RopeKernelArgs, the
 * angle table and the position table). */
static void prefill_rope_args(struct joint_owner *o,struct prefill_args *a) {
 const struct mos_flash_rotary *r=&o->prefill.source.weights.state->rotary;
 struct {u64 cos,sin;u32 max_pos,pad;} table={r->cos,r->sin,r->max_pos,0};
 PA32(a,r->theta_scale);PA32(a,r->freq_scale);PA32(a,r->corr_low);
 PA32(a,r->corr_high);PA32(a,r->ext_factor);PA32(a,r->attn_factor);
 PA64(a,r->mrope);prefill_arg(a,&table,sizeof(table));
}
static int prefill_rope(struct joint_owner *o,u64 x,u32 rows,u32 heads,u32 dim,u32 ld,u64 p0) {
 struct prefill_args a={0};
 PA64(&a,x);PA64(&a,heads);PA64(&a,dim);PA64(&a,ld);PA64(&a,p0);prefill_rope_args(o,&a);
 return prefill_launch(o,MOS_PREFILL_ROPE,rows*heads,1,1,PF_ROPE_BLOCK,1,1,0,&a);
}
/* fwht256_inplace_cuda: the orthonormal Walsh-Hadamard transform of rows of 256 (kv_rot: the
 * keys, values, queries and the attention output are rotated, as the window Programs do). */
static int prefill_fwht(struct joint_owner *o,u64 x,u32 rows) {
 struct prefill_args a={0};
 PA64(&a,x);PA64(&a,x);PA64(&a,rows);PA32(&a,0x3d800000);
 return prefill_launch(o,MOS_PREFILL_FWHT256,DIV_ROUND_UP(rows,4),1,1,32,4,1,0,&a);
}
/* The QSA half of layer l (its qsa-th QSA layer): the projections, the keys
 * and values appended to the INT8 pools, the indexer's appends of the chunk's
 * keys, the block scores and top-k selection per query, the attention on the
 * selected cells, the gate and the output projection into bo. p0 is the
 * chunk's first position. */
static int prefill_qsa(struct joint_owner *o,u32 l,u32 qsa,u64 p0,u32 rows) {
 const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;struct prefill_path *p=&o->prefill;const struct prefill_buffers *b=&p->buf;
 if(qsa>=o->state_layout.running.qsa_layers||qsa>=o->state_layout.positional_count)return -EINVAL;
 struct mos_checkpoint_q8 kvd=o->state_layout.positional[qsa];const struct mos_checkpoint_q8 *kv=&kvd;
 struct mos_checkpoint_qsa idxd=o->state_layout.running.qsa[qsa];const struct mos_checkpoint_qsa *indexer=&idxd;
 u64 *projected[]={&kvd.key,&kvd.value,&kvd.key_scale,&kvd.value_scale,&kvd.page_table_va,
  &idxd.tail,&idxd.dead,&idxd.pooled,&idxd.block_position};
 for(u32 i=0;i<ARRAY_SIZE(projected);i++){int rc=prefill_slot_address(o,projected[i]);if(rc)return rc;}
 u32 qz=g->heads*g->head_dim,kvw=g->kv_heads*g->head_dim,iq=g->idx_heads*g->idx_dim;
 u32 cap=g->idx_top_k+PF_IDX_BLOCK-1,max_blocks=indexer->pooled_rows;
 s32 *steps=(s32 *)((u8 *)p->host.cpu+p->steps);
 struct prefill_args a;int rc;
 if(p0>indexer->max_cells||rows>indexer->max_cells-p0)return -EINVAL;
 for(u32 t=0;t<rows;t++) {
  u64 pos=p0+t;steps[4*t]=pos;steps[4*t+1]=pos+1;steps[4*t+2]=(pos+1)/PF_IDX_BLOCK;steps[4*t+3]=min_t(u64,pos+1,cap);
 }
 rc=prefill_native(o,PF_WEIGHT(l,ATTN_K),b->mixed_h,g->n,b->kc,kvw,rows);if(rc)return rc;
 rc=prefill_native(o,PF_WEIGHT(l,ATTN_V),b->mixed_h,g->n,b->vc,kvw,rows);if(rc)return rc;
 rc=prefill_native(o,PF_WEIGHT(l,ATTN_Q),b->mixed_h,g->n,b->qf,2*qz,rows);if(rc)return rc;
 rc=prefill_bf16(o,PF_WEIGHT(l,INDEXER_K_PROJ),b->mixed_bf,b->mixed_bf_lo,g->n,b->idx_raw,g->idx_dim,rows);if(rc)return rc;
 rc=prefill_bf16(o,PF_WEIGHT(l,INDEXER_Q_PROJ),b->mixed_bf,b->mixed_bf_lo,g->n,b->q_idx,iq,rows);if(rc)return rc;
 rc=prefill_rms_rows(o,b->kc,PF_WEIGHT(l,ATTN_K_NORM),rows*g->kv_heads,g->head_dim,g->head_dim);if(rc)return rc;
 rc=prefill_rope(o,b->kc,rows,g->kv_heads,g->head_dim,kvw,p0);if(rc)return rc;
 rc=prefill_fwht(o,b->kc,rows*g->kv_heads);if(rc)return rc;
 rc=prefill_fwht(o,b->vc,rows*g->kv_heads);if(rc)return rc;
 /* The keys and values into the INT8 pools (no host copy: empty host pools). */
 {
  u8 none[64]={0};
  a=(struct prefill_args){0};
  PA64(&a,b->kc);PA64(&a,b->vc);PA64(&a,p0);PA64(&a,kv->page_table_va);PA64(&a,kv->page_size);PA64(&a,0);PA64(&a,0);
  PA64(&a,kv->key);PA64(&a,kv->value);PA64(&a,kv->key_scale);PA64(&a,kv->value_scale);prefill_arg(&a,none,sizeof(none));prefill_arg(&a,none,sizeof(none));
  rc=prefill_launch(o,MOS_PREFILL_KV_APPEND,rows,g->kv_heads,PF_KV_APPEND_Z,PF_KV_APPEND_BLOCK,1,1,0,&a);if(rc)return rc;
 }
 a=(struct prefill_args){0};
 PA64(&a,b->qf);PA64(&a,b->q);PA64(&a,rows);
 rc=prefill_launch(o,MOS_PREFILL_SPLIT_Q,DIV_ROUND_UP((u64)rows*qz,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
 rc=prefill_rms_rows(o,b->q,PF_WEIGHT(l,ATTN_Q_NORM),rows*g->heads,g->head_dim,g->head_dim);if(rc)return rc;
 rc=prefill_rope(o,b->q,rows,g->heads,g->head_dim,qz,p0);if(rc)return rc;
 rc=prefill_fwht(o,b->q,rows*g->heads);if(rc)return rc;
 rc=prefill_rms_rows(o,b->q_idx,PF_WEIGHT(l,INDEXER_Q_NORM),rows*g->idx_heads,g->idx_dim,g->idx_dim);if(rc)return rc;
 rc=prefill_rope(o,b->q_idx,rows,g->idx_heads,g->idx_dim,iq,p0);if(rc)return rc;
 /* The indexer's appends: the first key pair when the chunk starts the
  * sequence, every block the chunk completes, and the open block's tail. */
 {
  const struct mos_prefill_weight *gamma=PF_WEIGHT(l,INDEXER_K_NORM);
  s64 first=p0<=PF_IDX_BLOCK-1?0:(p0-(PF_IDX_BLOCK-1)+PF_IDX_BLOCK-1)/PF_IDX_BLOCK;
  s64 hi=p0+rows-1>=PF_IDX_BLOCK-1?(s64)(p0+rows-1-(PF_IDX_BLOCK-1))/PF_IDX_BLOCK:-1;
  if(p0==0) {
   a=(struct prefill_args){0};
   PA64(&a,b->idx_raw);PA64(&a,gamma->data);PAF(&a,g->eps);PA64(&a,indexer->dead);PA64(&a,indexer->pooled);prefill_rope_args(o,&a);
   rc=prefill_launch(o,MOS_PREFILL_INDEXER_FIRST,1,1,1,PF_IDX_THREADS,1,1,0,&a);if(rc)return rc;
  }
  if(hi>=first) {
   a=(struct prefill_args){0};
   PA64(&a,b->idx_raw);PA64(&a,rows);PA64(&a,p0);PA32(&a,0);PA64(&a,gamma->data);PAF(&a,g->eps);PA64(&a,indexer->tail);
   PA64(&a,indexer->dead);PA64(&a,indexer->pooled);PA64(&a,indexer->block_position);PA64(&a,first);PA64(&a,hi);prefill_rope_args(o,&a);
   rc=prefill_launch(o,MOS_PREFILL_INDEXER_BLOCKS,hi-first+1,1,1,PF_IDX_THREADS,1,1,0,&a);if(rc)return rc;
  }
  a=(struct prefill_args){0};
  PA64(&a,b->idx_raw);PA64(&a,rows);PA64(&a,p0);PA64(&a,indexer->tail);
  rc=prefill_launch(o,MOS_PREFILL_INDEXER_TAIL,PF_IDX_BLOCK-1,1,1,g->idx_dim,1,1,0,&a);if(rc)return rc;
 }
 /* Scores and selection, PF_SEL_BATCH queries at a time (a query reads the
  * completed blocks and the spare slot for its own tail). */
 for(u32 t0=0;t0<rows;t0+=PF_SEL_BATCH) {
  u32 nq=min_t(u32,PF_SEL_BATCH,rows-t0);
  u64 qi=b->q_idx+(u64)t0*iq*sizeof(float),st=p->group_tables.va+p->steps+(u64)t0*4*sizeof(s32),ids=b->sel_ids+(u64)t0*cap*sizeof(s32);
  u64 active=(u64)steps[4*(t0+nq-1)+2]+1,reach=min_t(u64,active,max_blocks),per=PF_TC_NB*PF_TC_ITER;
  u32 bytes=(PF_TC_QT*(iq+4)+PF_TC_NB*(g->idx_dim+4))*sizeof(float);
  a=(struct prefill_args){0};
  PA64(&a,indexer->pooled);PA64(&a,qi);PA64(&a,st);PA64(&a,nq);PA64(&a,max_blocks);PA64(&a,reach);PA64(&a,b->sel_scores);
  rc=prefill_launch(o,MOS_PREFILL_SCORES_TC,DIV_ROUND_UP(reach,per),DIV_ROUND_UP(nq,PF_TC_QT),1,PF_TC_THREADS,1,1,bytes,&a);if(rc)return rc;
  a=(struct prefill_args){0};
  PA64(&a,indexer->dead);PA64(&a,qi);PA64(&a,st);PA64(&a,max_blocks);PA64(&a,b->sel_scores);
  rc=prefill_launch(o,MOS_PREFILL_SCORES_TAIL,nq,1,1,32,1,1,0,&a);if(rc)return rc;
  a=(struct prefill_args){0};
  PA64(&a,b->sel_scores);PA64(&a,st);PA64(&a,max_blocks);PA64(&a,cap);PA64(&a,ids);
  rc=prefill_launch(o,MOS_PREFILL_TOPK_REG,nq,1,1,PF_TOPK_THREADS,1,1,0,&a);if(rc)return rc;
 }
 /* The attention on the selected cells (prompt_attn_i8v3_kernel), the
  * output rotation, gate and projection. */
 {
  u64 pools[9]={0,0,kv->key,kv->value,kv->key_scale,kv->value_scale,0,0,kv->page_table_va};
  a=(struct prefill_args){0};
  PA64(&a,b->q);prefill_arg(&a,pools,sizeof(pools));PA64(&a,b->sel_ids);PA64(&a,p->group_tables.va+p->steps);
  PA32(&a,g->kv_heads);PA32(&a,kv->page_size);PA32(&a,g->attn_scale);PA64(&a,b->attn);PA32(&a,cap);
  rc=prefill_launch(o,MOS_PREFILL_PROMPT_ATTN,rows,g->kv_heads,1,PF_ATTN_THREADS,1,1,PF_ATTN_SHARED,&a);if(rc)return rc;
 }
 rc=prefill_fwht(o,b->attn,rows*g->heads);if(rc)return rc;
 a=(struct prefill_args){0};
 PA64(&a,b->attn);PA64(&a,b->qf);PA64(&a,b->attn_h);PA64(&a,rows);PA64(&a,qz);
 rc=prefill_launch(o,MOS_PREFILL_GATE_ATTN,DIV_ROUND_UP((u64)rows*qz,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
 return prefill_native(o,PF_WEIGHT(l,ATTN_OUTPUT),b->attn_h,qz,b->emb,g->n,rows);
}

/* The chunk's embeddings (run_impl C-4): each token's row of the embedding
 * table dequantized to float, then broadcast to the hyper-connection streams. */
static int prefill_embed(struct joint_owner *o,const int *tokens,u32 rows) {
 const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;const struct prefill_buffers *b=&o->prefill.buf;
 const struct mos_prefill_weight *table=&o->prefill.source.weights.global[MOS_PREFILL_G_TOKEN_EMBD];
 u32 elements,bytes,d=g->n*g->hc;int rc;struct prefill_args a;
 if(!table->native||table->ne0!=g->n)return -EINVAL;
 if(table->type!=23)return -EOPNOTSUPP;   /* the row dequantizer instantiated for the table's format */
 rc=prefill_blocks(o,table->type,&elements,&bytes);if(rc)return rc;
 for(u32 t=0;t<rows;t++) {
  if(tokens[t]<0||(u32)tokens[t]>=table->ne1)return -ERANGE;
  a=(struct prefill_args){0};
  PA64(&a,table->native);PA64(&a,(u64)g->n/elements*bytes);PA64(&a,(u32)tokens[t]);PA64(&a,1);PA64(&a,g->n/32);PA64(&a,g->n);
  PA64(&a,b->emb+(u64)t*g->n*sizeof(float));
  rc=prefill_launch(o,MOS_PREFILL_DEQUANT_IQ4_XS_F32,DIV_ROUND_UP(g->n/32,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
 }
 a=(struct prefill_args){0};
 PA64(&a,b->emb);PA64(&a,b->R);PA64(&a,rows);
 return prefill_launch(o,MOS_PREFILL_BROADCAST,DIV_ROUND_UP((u64)rows*d,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);
}
/* Progress the existing PLE CPU/Move dependency on the owner while the
 * first route is executing. It uses the same single window and queue; the
 * Expert walk cannot start until the complete PLE job has retired. */
static int prefill_ple_progress(struct prefill_path *p) {
 bool active=p->ple_job.active;int rc=prefill_ple_job_poll(&p->ple_job);
 if(active&&!p->ple_job.active)p->ple_finished_at=role_now_ns();
 return rc;
}
static int prefill_wait(struct joint_owner *o,u64 ticket,u64 timeout) {
 struct prefill_path *p=&o->prefill;u64 end=role_now_ns()+timeout;int rc;
 do {
  rc=mos_native_poll(&o->channel,ticket);
  if(p->ple_job.active){p->ple_gpu_polls++;prefill_ple_progress(p);}
  if(!rc){
   if(role_now_ns()>=end)return -ETIMEDOUT;
   u32 *word=NULL,expected=0;
   if(mos_native_release_word(&o->channel,&word,&expected)!=1||!word)return -EUCLEAN;
   mos_role_wait_word(word,expected,4096);
  }
 }while(!rc);
 return rc==1?0:rc;
}
/* The PLE block at layer 1 (run_impl ple_batch): the key and value
 * projections as products over a sub-batch of the chunk's rows, then
 * native_ple_postops_batch's seven launches on the stream residual. */
static int prefill_ple(struct joint_owner *o,u32 rows) {
 u64 history=o->state_layout.running.ple;int projected=prefill_slot_address(o,&history);if(projected)return projected;
 const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;struct prefill_path *p=&o->prefill;const struct prefill_buffers *b=&p->buf;
 const struct mos_prefill_weight *key=PF_WEIGHT(1,PLE_KEY),*value=PF_WEIGHT(1,PLE_VALUE);
 u32 d=g->n*g->hc;struct prefill_args a;int rc;
 if(g->layers<2||!key->data||!value->data)return -EINVAL;
 for(u32 s0=0;s0<rows;s0+=PF_PLE_BATCH) {
  u32 nb=min_t(u32,PF_PLE_BATCH,rows-s0);u64 emb=p->host.va+p->ple+(u64)s0*g->n*sizeof(float),hidden=b->R+(u64)s0*d*sizeof(float);
  a=(struct prefill_args){0};
  PA64(&a,emb);PA64(&a,b->ple_bf);PA64(&a,b->ple_bf_lo);PA64(&a,(u64)nb*g->n);
  rc=prefill_launch(o,MOS_PREFILL_TO_BF16,DIV_ROUND_UP((u64)nb*g->n,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
  rc=prefill_bf16(o,key,b->ple_bf,b->ple_bf_lo,g->n,b->ple_key,d,nb);if(rc)return rc;
  rc=prefill_bf16(o,value,b->ple_bf,b->ple_bf_lo,g->n,b->ple_value,g->n,nb);if(rc)return rc;
  a=(struct prefill_args){0};
  PA64(&a,b->ple_key);PA64(&a,PF_WEIGHT(1,PLE_NORM_KEY)->data);PA64(&a,b->ple_key);
  rc=prefill_launch(o,MOS_PREFILL_PLE_RMS,nb*g->hc,1,1,PF_RMS_REP,1,1,0,&a);if(rc)return rc;
  a=(struct prefill_args){0};
  PA64(&a,hidden);PA64(&a,PF_WEIGHT(1,PLE_NORM_QUERY)->data);PA64(&a,b->ple_query);
  rc=prefill_launch(o,MOS_PREFILL_PLE_RMS,nb*g->hc,1,1,PF_RMS_REP,1,1,0,&a);if(rc)return rc;
  a=(struct prefill_args){0};
  PA64(&a,b->ple_key);PA64(&a,b->ple_query);PA64(&a,b->ple_gate);PA32(&a,g->ple_scale);
  rc=prefill_launch(o,MOS_PREFILL_PLE_GATE,nb*g->hc,1,1,PF_GATE,1,1,0,&a);if(rc)return rc;
  a=(struct prefill_args){0};
  PA64(&a,b->ple_value);PA64(&a,b->ple_gate);PA64(&a,b->ple_gated);PA32(&a,nb);
  rc=prefill_launch(o,MOS_PREFILL_PLE_BROADCAST,DIV_ROUND_UP((u64)nb*d,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
  a=(struct prefill_args){0};
  PA64(&a,b->ple_gated);PA64(&a,PF_WEIGHT(1,PLE_NORM_CONV)->data);PA64(&a,b->ple_query);
  rc=prefill_launch(o,MOS_PREFILL_PLE_RMS,nb*g->hc,1,1,PF_RMS_REP,1,1,0,&a);if(rc)return rc;
  a=(struct prefill_args){0};
  PA64(&a,history);PA64(&a,b->ple_query);PA64(&a,o->prefill.source.weights.state->ple_conv);PA64(&a,hidden);PA64(&a,b->ple_gated);PA32(&a,nb);
  rc=prefill_launch(o,MOS_PREFILL_PLE_CONV_RESIDUAL,DIV_ROUND_UP((u64)nb*d,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
  a=(struct prefill_args){0};
  PA64(&a,history);PA64(&a,b->ple_query);PA32(&a,nb);
  rc=prefill_launch(o,MOS_PREFILL_PLE_HISTORY_ROWS,DIV_ROUND_UP(d,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
 }
 return 0;
}

/* One chunk's buffers (Prefill::carve, attention and GDN sets), sized from
 * the source engine's chunk and the model geometry, in one VRAM object. */
static int prefill_workspace(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;struct prefill_buffers *b=&p->buf;
 const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;
 const struct mos_strata_tier_image *image=&o->expert_source.image;
 u64 t=p->source.chunk,d=(u64)g->n*g->hc,c=g->zv+2ULL*g->hk*g->s,tk=t*g->top_k,end=0,gub=0,db=0,blob=0;
 u64 nb=DIV_ROUND_UP(min_t(u64,PF_GSB,t),PF_GCH),max_j=0,max_i=0;int rc;
 u64 qz=(u64)g->heads*g->head_dim,cap=g->idx_top_k+PF_IDX_BLOCK-1,max_blocks=0;
 for(u32 qsa=0;qsa<o->state_layout.running.qsa_layers;qsa++)
  max_blocks=max_t(u64,max_blocks,o->state_layout.running.qsa[qsa].pooled_rows);
 for(u32 l=0;l<o->prefill.source.weights.geometry->layers;l++)for(u32 r=0;r<MOS_PREFILL_ROLES;r++)
  if(o->prefill.source.weights.tensor[(u64)l*MOS_PREFILL_ROLES+r].native)p->scratch_elements=max_t(u64,p->scratch_elements,(u64)o->prefill.source.weights.tensor[(u64)l*MOS_PREFILL_ROLES+r].ne0*o->prefill.source.weights.tensor[(u64)l*MOS_PREFILL_ROLES+r].ne1);
 for(u32 l=0;l<image->layers;l++) {
  const struct mos_strata_expert_format *f=&image->formats[l];u32 ge,gb,de,dbb;
  if((rc=prefill_blocks(o,f->gu_type,&ge,&gb))||(rc=prefill_blocks(o,f->down_type,&de,&dbb)))return rc;
  gub=max_t(u64,gub,2ULL*f->n_ff*(f->n_embd/ge)*gb);db=max_t(u64,db,(u64)f->n_embd*(f->n_ff/de)*dbb);blob=max_t(u64,blob,f->blob_bytes);
 }
 for(u32 r=0;r<p->source.mmq_rows;r++){max_j=max_t(u64,max_j,p->source.mmq[r].j);max_i=max_t(u64,max_i,p->source.mmq[r].i);}
 if(tk>0x7fffffffU)return -EINVAL;
 rc=mos_flash_choice_layout(g->experts,tk,&p->choice);if(rc)return rc;
 rc=mos_flash_rows_layout(g->experts,tk,&p->rows);if(rc)return rc;
 rc=m3_gpu_compute_units(&p->units);if(rc)return rc;
 p->gemm_partial_bytes=0;
 p->ring_stride=ALIGN(blob,256);p->fixup_bytes=(u64)p->units*max_i*max_j*sizeof(float);
#if MOS_PREFILL_PARALLEL_DISPATCH
 if(p->source.flags&1)p->gemm_partial_bytes=min_t(u64,t,192)*max_t(u64,11ULL*g->lr,max_t(u64,7ULL*g->experts,5ULL*g->ff))*sizeof(float);
#endif
 struct {u64 *at,bytes;} carve[]={
  {&b->emb,t*g->n*4},{&b->R,t*d*4},{&b->grs,t*g->hc*4},{&b->xn16,t*d*2},{&b->lo,t*g->lr*4},{&b->lo16,t*g->lr*2},
  {&b->gated,t*d*4},{&b->inj,t*PF_INJ_LD*4},{&b->mixed,t*g->n*4},{&b->mixed_bf,t*g->n*2},{&b->mixed_bf_lo,t*g->n*2},
  {&b->mixed_h,t*g->n*2},{&b->qkv,t*c*4},{&b->z,t*g->zv*4},{&b->ab,t*2*g->hv*4},{&b->gate,t*g->hv*4},
  {&b->beta,t*g->hv*4},{&b->hbuf,t*c*4},{&b->y,t*g->zv*4},{&b->y_h,t*g->zv*2},
  {&b->chunk,nb*g->hv*(2ULL*PF_GCH*PF_GCH+PF_GCH)*4},{&b->scratch,p->scratch_elements*2},
  {&b->logits,t*g->experts*4},{&b->w,tk*4},{&b->xq,prefill_q8_bytes(tk,g->n)},{&b->gu,max_t(u64,tk*2*g->ff*4,p->rows.device_bytes)},{&b->h,tk*g->ff*4},
  {&b->hq,prefill_q8_bytes(tk,g->ff)},{&b->dm,tk*g->n*4},{&b->sgate,t*g->ff*4},{&b->sup,t*g->ff*4},{&b->sh_h,t*g->ff*2},
  {&b->shared,t*g->n*4},{&b->sg,t*4},{&b->grp_gu,PF_MMQ_GROUP*gub+PF_MMQ_TAIL},{&b->grp_d,PF_MMQ_GROUP*db+PF_MMQ_TAIL},
  {&b->fixup,p->fixup_bytes},{&b->ring,PF_STAGE_GROUP*p->ring_stride},
#if MOS_PREFILL_PARALLEL_DISPATCH
  {&b->gemm_partials,p->gemm_partial_bytes},
#endif
  {&b->ple_key,PF_PLE_BATCH*d*4},{&b->ple_query,PF_PLE_BATCH*d*4},{&b->ple_gated,PF_PLE_BATCH*d*4},{&b->ple_value,PF_PLE_BATCH*g->n*4},
  {&b->ple_gate,PF_PLE_BATCH*g->hc*4},{&b->ple_bf,PF_PLE_BATCH*g->n*2},{&b->ple_bf_lo,PF_PLE_BATCH*g->n*2},
  {&b->qf,t*qz*2*4},{&b->kc,t*g->kv_heads*g->head_dim*4},{&b->vc,t*g->kv_heads*g->head_dim*4},{&b->q,t*qz*4},
  {&b->idx_raw,t*g->idx_dim*4},{&b->q_idx,t*g->idx_heads*g->idx_dim*4},{&b->sel_scores,PF_SEL_BATCH*max_blocks*4},
  {&b->sel_ids,t*cap*4},{&b->attn,t*qz*4},{&b->attn_h,t*qz*2}};
 for(u32 i=0;i<ARRAY_SIZE(carve);i++){*carve[i].at=end;end=ALIGN(end+carve[i].bytes,256);}
 rc=joint_object_new(&p->work,1,ALIGN(end,2ULL<<20),2ULL<<20);if(rc)return rc;
 for(u32 i=0;i<ARRAY_SIZE(carve);i++)*carve[i].at+=p->work.va;
 /* The published CPU inputs form one prefix. Routing IDs and source rows
  * are coherent RAM outputs; slot is a separate device-owned tail. */
 u64 e=g->experts,members=(u64)g->layers*e;
 if(!members||members>0xffffffffU)return -EINVAL;
 p->input_count=(u32)members;
 struct {u64 *at,bytes;} host[]={{&p->identity,tk*4},
  {&p->bounds,(e+1)*4},{&p->steps,t*4*4},
  {&p->cnt,e*4},{&p->choice_host,p->rows.host_bytes},{&p->ids,tk*4},{&p->src,tk*4},
  {&p->order,(e+3)*4},{&p->pins,members*sizeof(struct mos_input_lease)},{&p->input_keys,members*sizeof(u32)},{&p->ple,t*g->n*4}};
 end=0;for(u32 i=0;i<ARRAY_SIZE(host);i++){*host[i].at=end;end=ALIGN(end+host[i].bytes,256);}
 if(ALIGN(p->choice_host+p->rows.host_bytes,256)>0xffffffffU)return -EOVERFLOW;
 rc=joint_object_new(&p->host,0,ALIGN(end,4096),4096);if(rc)return rc;
 /* LIST publishes policy data and the fenced row-metadata shadow. Device
  * slot follows the prefix and is NEVER copied from RAM, including disk
  * epochs. The GPU produces order, bounds and placement before H/END. */
 p->table_bytes=ALIGN(p->choice_host+p->rows.host_bytes,256);p->slot=p->table_bytes;
 rc=joint_object_new(&p->group_tables,1,ALIGN(p->slot+tk*sizeof(s32),4096),4096);if(rc)return rc;
 rc=mos_flash_choice_seed(g->experts,tk,PF_CPU_ROWS_MAX,(u8 *)p->host.cpu+p->choice_host,p->choice.host_bytes);if(rc)return rc;
 rc=mos_flash_rows_seed(g->experts,tk,(u8 *)p->host.cpu+p->choice_host,p->rows.host_bytes);if(rc)return rc;
 for(u64 i=0;i<tk;i++)((s32 *)((u8 *)p->host.cpu+p->identity))[i]=i;
 for(u32 i=0;i<p->input_count;i++)((u32 *)((u8 *)p->host.cpu+p->input_keys))[i]=i;
 rc=joint_object_new(&p->push_pair[0],0,512ULL<<10,4096);if(rc)return rc;
 rc=joint_object_new(&p->push_pair[1],0,512ULL<<10,4096);if(rc)return rc;
 p->push=&p->push_pair[0];p->push_stage=0;
 rc=joint_object_new(&p->cpush,0,256ULL<<10,4096);if(rc)return rc;
 /* CPU share: the MoE input rows (<= one chunk), the CPU Experts' outputs, scratch for the policy's concurrent tasks */
 rc=joint_object_new(&p->hmix,0,ALIGN(t*g->n*4,4096),4096);if(rc)return rc;
 rc=joint_object_new(&p->hout,0,ALIGN((u64)PF_CPU_ROWS_MAX*g->n*4,4096),4096);if(rc)return rc;
 {
  u64 act=0,hid=0,ffb=0;
  for(u32 l=0;l<image->layers;l++){const struct mos_strata_expert_format *f=&image->formats[l];
   act=max_t(u64,act,ALIGN(f->act_bytes,64));hid=max_t(u64,hid,ALIGN(f->hidden_bytes,64));ffb=max_t(u64,ffb,(u64)f->n_ff*4);}
  p->cpu_ws_stride=(u32)ALIGN(8*(act+hid+ffb+(u64)g->n*4)+256,4096);
  u32 wave=p->cpu_wave?p->cpu_wave:PF_CPU_TASK_WAVE;
 rc=joint_object_new(&p->cpuws,0,(u64)wave*p->cpu_ws_stride,4096);if(rc)return rc;
 }
 rc=joint_object_new(&p->stage,0,8ULL<<20,4096);if(rc)return rc;

 return joint_object_new(&p->list,1,8ULL<<20,4096);
}

/* Load every prompt module once, at bind, with the Model's channel held and
 * the device banks in place: relocate each image into a RAM stage at its
 * VRAM address, copy the stage to VRAM on the channel, then describe every
 * kernel's entry at its loaded address. The stage is retired afterwards. */
static int prefill_load(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;
 const u8 *modules;struct mos_image_text_source source;
 struct joint_object stage={0};u64 began=role_now_ns();
 /* The CE copies use the initialization command region, idle once the
  * device banks fenced; one release word carries the last copy's value. */
 u32 *commands=(void *)((u8 *)o->frame.cpu+o->qb+o->command_bytes),words=0,value=0;
 u64 *offset,end=0,ticket,signal=o->frame.va+o->release_offset;
 int rc,retired,line=0;struct mos_native_symbol nv[3];
 rc=mos_image_directory_prompt(o->load_raw,o->load_raw_bytes,&source);if(rc)return rc;
 if(!source.bytes)return 0;
 modules=(const u8 *)o->load_raw+source.offset;
 rc=mos_model_flash_prompt_parse(modules,source.bytes,&p->source);if(rc)return rc;
 if(p->source.kernels<MOS_PREFILL_ROLE_COUNT)return -EINVAL;
 const struct mos_prefill_geometry *g=p->source.weights.geometry;
 const struct mos_checkpoint_shape *running=&o->state_layout.running;
 if(running->qsa_layers>g->layers||running->gdn_layers!=g->layers-running->qsa_layers||
    !running->gdn||!running->ple||p->source.weights.state->gdn_conv_offset>=running->gdn_layer_bytes)
  return -EINVAL;
 if(!running->qsa_layers||(u64)o->state_layout.positional_count!=(u64)running->qsa_layers+1||
    running->index_width!=g->idx_dim||running->index_block!=PF_IDX_BLOCK)return -EOPNOTSUPP;
 for(u32 qsa=0;qsa<running->qsa_layers;qsa++) {
  const struct mos_checkpoint_q8 *kv=o->state_layout.positional+qsa;
  if(kv->kv_heads!=g->kv_heads||kv->head_dim!=g->head_dim||!kv->page_table_va||
     (u64)kv->logical_pages*kv->page_size<running->qsa[qsa].max_cells||
     kv->pooled!=running->qsa[qsa].pooled||kv->index_width!=g->idx_dim||
     kv->index_block!=running->index_block)return -EINVAL;
 }
 struct mos_flash_prompt_layout layout;struct mos_flash_prompt_bound bound;
 rc=mos_model_flash_prompt_layout(&p->source,sizeof(*p->kernels),__alignof__(*p->kernels),&layout);if(rc)return rc;
 rc=joint_object_new(&p->metadata,0,layout.bytes,4096);if(rc)return rc;
 rc=mos_model_flash_prompt_bind(&p->source,sizeof(*p->kernels),__alignof__(*p->kernels),
  p->metadata.cpu,p->metadata.bytes,&bound);if(rc){line=__LINE__;goto out;}
 p->module_va=bound.module_va;offset=p->module_offset=bound.module_offset;
 p->entries=bound.entries;p->kernels=bound.kernels;p->tpl_off=bound.template_offset;
 p->ple_job.tokens=bound.tokens;p->ple_job.capacity=p->source.chunk;
 p->share_cpu_ns=bound.share_cpu_ns;p->share_gpu_ns=bound.share_gpu_ns;
 p->share_cpu_n=bound.share_cpu_n;p->share_gpu_n=bound.share_gpu_n;p->share_take=bound.share_take;
 for(u32 m=0;m<p->source.modules;m++) {
  size_t bytes;
  rc=mos_native_module_bytes(modules+p->source.module[m].offset,p->source.module[m].bytes,&bytes);if(rc){line=__LINE__;goto out;}
  offset[m]=ALIGN(end,4096);end=offset[m]+bytes;
 }
 rc=joint_object_new(&p->code,1,ALIGN(end,4096),2ULL<<20);if(rc){line=__LINE__;goto out;}
 for(u32 m=0;m<p->source.modules;m++)p->module_va[m]=p->code.va+offset[m];
 {
  /* NVIDIA's vprintf and __assertfail (libcuda's own module) and the syscall table that module calls:
   * every module binds them by name. */
  static const char *const names[ARRAY_SIZE(nv)]={"vprintf","__assertfail","__cuda_syscall_asmFuncs"};
  const u32 owner[ARRAY_SIZE(nv)]={p->source.nv_module,p->source.nv_module,p->source.nv_asm};
  for(u32 n=0;n<ARRAY_SIZE(nv);n++) {
   const struct mos_prefill_module *t=p->source.module+owner[n];size_t at;
   rc=mos_native_function_offset(modules+t->offset,t->bytes,(const u8 *)names[n],strlen(names[n]),&at);if(rc){line=__LINE__;goto out;}
   nv[n]=(struct mos_native_symbol){(const u8 *)names[n],strlen(names[n]),p->module_va[owner[n]]+at};
  }
 }
 rc=joint_object_new(&stage,0,ALIGN(end,4096),4096);if(rc){line=__LINE__;goto out;}
 for(u32 m=0;m<p->source.modules;m++) {
  rc=mos_native_load(modules+p->source.module[m].offset,p->source.module[m].bytes,p->module_va[m],
   (u8 *)stage.cpu+offset[m],stage.bytes-offset[m],nv,ARRAY_SIZE(nv));
  if(rc){line=__LINE__;goto out;}
 }
 for(u64 at=0;at<end;) {
  u32 n=min_t(u64,joint_zero_chunk_bytes(),end-at);
  if(words+17>o->init_command_bytes/sizeof(*commands)){rc=-ENOSPC;goto out;}
  struct mos_native_dma copy={stage.va+at,p->code.va+at,signal,n,++value};
  rc=mos_native_dma_pushbuffer(&copy,commands+words);if(rc){line=__LINE__;goto out;}
  words+=17;at+=n;
 }
 rc=mos_native_post(&o->channel,o->frame.va+o->qb+o->command_bytes,words,(u32 *)((u8 *)o->frame.cpu+o->release_offset),value,&ticket);
 if(rc){line=__LINE__;goto out;}
 rc=joint_native_wait(o,ticket,10000000000ULL);if(rc){line=__LINE__;goto out;}
 /* Each kernel's entry once: its descriptor at the loaded module and its
  * constant bank template, which every launch copies before its parameters
  * (mos_native_entry_template, then mos_native_rebind). */
 {
  u64 total=0;
  for(u32 k=0;k<p->source.kernels;k++) {
   const struct mos_prefill_entry *e=p->entries+k;if(!e->name)continue;
   const struct mos_prefill_module *m=p->source.module+e->module;
   rc=mos_native_requirements(modules+m->offset,m->bytes,(const u8 *)e->name,strlen(e->name),p->kernels+k);if(rc){line=__LINE__;goto out;}
   p->tpl_off[k]=total;total=ALIGN(total+p->kernels[k].constant0_bytes,64);
  }
  rc=joint_object_new(&p->tpl,0,ALIGN(total,4096),4096);if(rc){line=__LINE__;goto out;}
  struct mos_native_windows windows={o->graphs.context->shared_window,o->graphs.context->local_window};
  for(u32 k=0;k<p->source.kernels;k++) {
   const struct mos_prefill_entry *e=p->entries+k;if(!e->name)continue;
   const struct mos_prefill_module *m=p->source.module+e->module;
   struct mos_native_prepared *d=p->kernels+k;u64 bytes=d->constant0_bytes;
   rc=mos_native_entry_template(modules+m->offset,m->bytes,(const u8 *)e->name,strlen(e->name),p->module_va[e->module],64,
    (u8 *)p->tpl.cpu+p->tpl_off[k],bytes,&windows,d);if(rc){line=__LINE__;goto out;}
   p->local_bytes=max_t(u32,p->local_bytes,d->local_bytes);
   p->shared_bytes=max_t(u32,p->shared_bytes,d->shared_section_bytes);
  }
 }
 /* The weights the prompt path reads: placed in the Image, or read from the
  * model disk (mos_prefill_sources) once a layer that needs them is ported. */
 for(u32 l=0;l<o->prefill.source.weights.geometry->layers;l++)for(u32 r=0;r<MOS_PREFILL_ROLES;r++)
  p->weights+=o->prefill.source.weights.tensor[(u64)l*MOS_PREFILL_ROLES+r].data||o->prefill.source.weights.tensor[(u64)l*MOS_PREFILL_ROLES+r].native;
 {
  /* The largest per-thread frame the context's local backing holds. */
  u32 per=0;u64 need;
  for(u32 t=16;t<=0xffff0;t+=16){if(mos_native_local_requirements(t,512,&need)||need>joint_device.local.bytes)break;per=t;}
  p->local=(struct mos_native_local){joint_device.local.va,joint_device.local.bytes,per,512};
 }
 rc=prefill_workspace(o);if(rc){line=__LINE__;goto out;}
 p->ready=true;
 pr_info("ROLE_FLASH_PREFILL_MODULES modules=%u kernels=%u code_bytes=%llu copies=%u local_bytes_max=%u shared_bytes_max=%u layers=%u weights=%u from_disk=%u gdn_state=%llx qsa_layers=%u chunk=%u work_bytes=%llu elapsed_ns=%llu\n",
  (u32)p->source.modules,(u32)p->source.kernels,p->code.bytes,value,p->local_bytes,p->shared_bytes,
  (u32)o->prefill.source.weights.geometry->layers,p->weights,(u32)p->source.weights.sources,o->state_layout.running.gdn,o->state_layout.running.qsa_layers,
  (u32)p->source.chunk,p->work.bytes,role_now_ns()-began);
out:
 if(rc)pr_err("ROLE_FLASH_PREFILL_ERROR status=%d line=%d\n",rc,line);
 retired=stage.bytes?joint_object_retire(&stage):0;
 return rc?rc:retired;
}
/* Run what the chain holds: the descriptors up to the VRAM list, then the
 * run, each waited for. */
/* One CPU-share task: <= 8 tokens of one Expert (the production IQ gate/up + down on the host rows). */
static int prefill_cpu_task(void *opaque,u32 idx) {
 struct joint_owner *o=opaque;struct prefill_path *p=&o->prefill;const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;
 const struct prefill_cpu_task *t=&p->cpu_task[p->cpu_wave0+idx];
 const struct mos_strata_expert_format *f=&o->instance.binding.image->formats[t->layer];
 u8 *ws=(u8 *)p->cpuws.cpu+(u64)idx*p->cpu_ws_stride;
 u64 astride=ALIGN(f->act_bytes,64),hstride=ALIGN(f->hidden_bytes,64);
 struct mos_strata_expert_workspace w={ws,ws+8*astride,(float *)(ws+8*(astride+hstride)),astride,hstride,(u64)f->n_ff*sizeof(float)};
 float *gather=(float *)(ws+8*(astride+hstride+(u64)f->n_ff*sizeof(float)));
 const s32 *src=(const s32 *)((u8 *)p->host.cpu+p->src);const float *hm=p->hmix.cpu;
 u64 unset=0;
 __atomic_compare_exchange_n(&p->cpu_ready_ns,&unset,role_now_ns(),false,__ATOMIC_RELEASE,__ATOMIC_RELAXED);
 for(u32 i=0;i<t->nt;i++)memcpy(gather+(u64)i*g->n,hm+(u64)src[t->row0+i]*g->n,g->n*sizeof(float));
 return mos_strata_expert_iq(f,t->blob,gather,t->nt,(float *)p->hout.cpu+(u64)(t->row0-p->cpu_rows_gpu)*g->n,&w);
}
/* Run CPU Experts concurrently with GPU Experts; release X for the compute-stream output join. */
static int prefill_cpu_run(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;int rc=0;u64 t0=role_now_ns(),work_ns=0;
 /* borrow the layer's RAM Experts for the CPU: post their ids, wait ready, acquire; the views are read-only until put */
 {
  const char *operation="cache_post";int ids[PF_CPU_TASKS_MAX];u32 ni=0;u32 layer=p->cpu_task[0].layer;
  for(u32 i=0;i<p->cpu_n_tasks;i++){u32 j=0;for(;j<ni;j++)if(ids[j]==(int)p->cpu_task[i].expert)break;if(j==ni)ids[ni++]=(int)p->cpu_task[i].expert;}
  rc=mos_expert_set_post(&o->instance.experts,layer,ids,ni);
  if(!rc){operation="cache_load";u64 end=role_now_ns()+2000000000ULL;int pr;do{pr=mos_expert_set_poll(&o->instance.experts);if(!pr){if(role_now_ns()>=end){pr=-ETIMEDOUT;break;}role_pause();}}while(!pr);rc=pr==1?0:pr;}
  if(!rc){operation="cache_acquire";rc=mos_expert_set_acquire(&o->instance.experts);}
  if(!rc) {
   operation="cache_view";
   for(u32 i=0;i<p->cpu_n_tasks&&!rc;i++){struct mos_strata_expert_view v;
    rc=mos_strata_tier_expert(&o->instance.tier,p->cpu_task[i].layer,p->cpu_task[i].expert,&v);
    if(!rc&&!v.ram)rc=-ENODATA;
    if(!rc)p->cpu_task[i].blob=v.ram;}
   if(!rc)operation="compute";
   u32 wave=p->cpu_wave?p->cpu_wave:PF_CPU_TASK_WAVE;
   for(u32 at=0;at<p->cpu_n_tasks&&!rc;at+=wave) {
    __atomic_store_n(&p->cpu_ready_ns,0,__ATOMIC_RELAXED);
    p->cpu_wave0=at;rc=joint_tasks(o,o,min_t(u32,wave,p->cpu_n_tasks-at),prefill_cpu_task);
    u64 finished=role_now_ns(),ready=__atomic_load_n(&p->cpu_ready_ns,__ATOMIC_ACQUIRE);
    /* GPU input readiness is not CPU throughput. Keep it in cpu_ns wall
     * accounting, but start each pool observation at its first ready worker. */
    if(ready&&finished>=ready)work_ns+=finished-ready;
   }
   p->cpu_work_ns+=work_ns;
   {int put=mos_expert_set_put(&o->instance.experts);if(!rc){operation="cache_put";rc=put;}}
  }
  if(rc) {
   const struct mos_expert_set *set=&o->instance.experts;
   u32 found=0,entry_state=0,entry_expert=~0U;
   for(u32 n=0;n<set->capacity;n++)if(set->entries[n].layer==layer&&set->entries[n].selected==set->cursor+1) {
    found++;entry_state=set->entries[n].state;entry_expert=set->entries[n].expert;
   }
   pr_err("ROLE_FLASH_PREFILL_CPU_SHARE_ERROR status=%d layer=%u experts=%u tasks=%u operation=%s cache_state=%u cursor=%u count=%u active=%u selected_matches=%u selected_state=%u selected_expert=%u input_state=%u input_result=%d\n",
    rc,layer,ni,p->cpu_n_tasks,operation,set->state,set->cursor,set->count,set->active,found,entry_state,entry_expert,set->input.state,set->input.result);
  }
 }
 {u32 layer=p->cpu_layer;p->cpu_ns+=role_now_ns()-t0;
  if(!rc&&layer<o->prefill.source.weights.geometry->layers&&p->cpu_experts_layer&&work_ns) {
   p->share_cpu_ns[layer]+=work_ns;p->share_cpu_n[layer]+=p->cpu_experts_layer;
   p->share_c_ema=prefill_share_ema(p->share_c_ema,work_ns/p->cpu_experts_layer);
  }}
 p->cpu_n_tasks=0;
 wmb();WRITE_ONCE(*(u32 *)((u8 *)p->push->cpu+PF_SEM_X),p->cpu_seq);   /* the value the CE waits for: this layer's, monotonically */
 return rc;
}
static void prefill_share_observe_gpu(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;
 if(!p->share_gpu_pending)return;
 p->share_gpu_pending=false;
 u64 first=p->share_gpu_first_ns?p->share_gpu_first_ns:READ_ONCE(*(u64 *)((u8 *)p->push->cpu+PF_SEM_G0+8));
 u64 last=READ_ONCE(*(u64 *)((u8 *)p->push->cpu+PF_SEM_G1+8));
 if(last>first&&first&&p->share_gpu_experts&&p->share_gpu_layer<o->prefill.source.weights.geometry->layers) {
  u64 ns=last-first;u32 l=p->share_gpu_layer;
  p->gpu_last_ns=ns;
  p->share_gpu_ns[l]+=ns;p->share_gpu_n[l]+=p->share_gpu_experts;
  p->gpu_expert_ns+=ns;p->gpu_streamed+=p->share_gpu_experts;p->gpu_samples++;
  if(p->cpu_experts_layer)p->share_g_ema=prefill_share_ema(p->share_g_ema,ns/p->share_gpu_experts);

 } else {p->gpu_last_ns=0;p->gpu_invalid++;pr_err("ROLE_FLASH_CPU_GPU_TIME_INVALID first=%llu last=%llu experts=%u\n",first,last,p->share_gpu_experts);}
}
static void prefill_share_observe_wall(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;
 if(!p->share_wall_pending)return;
 p->share_wall_pending=false;
 u32 at=PF_SEM_WALL+32*p->share_wall_pending_set;
 u64 first=READ_ONCE(*(u64 *)((u8 *)p->push->cpu+at+8));
 u64 last=READ_ONCE(*(u64 *)((u8 *)p->push->cpu+at+24));
 if(first&&last>first) {
  prefill_share_wall(&p->share_gate,p->share_wall_layer,p->share_wall_pending_arm,last-first,p->share_wall_streamed);
  p->wall_ns+=last-first;
  if(p->gpu_last_ns&&p->share_gpu_layer==p->share_wall_layer) {
   p->paired_wall_ns+=last-first;p->paired_gpu_ns+=p->gpu_last_ns;p->paired_samples++;
  }
  p->wall_samples++;p->wall_shared+=p->share_wall_pending_arm==2;p->wall_gate_on+=p->share_gate.on;

 } else {p->wall_invalid++;pr_err("ROLE_FLASH_CPU_WALL_INVALID first=%llu last=%llu\n",first,last);}
}
static int prefill_submit(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;int rc;u64 begin=role_now_ns();
 if(!p->run.count&&!p->copies&&!p->d_value)return 0;   /* a closed route chain still needs posting */

 if(!p->use_cc) {
  rc=prefill_run_copy(o);if(rc)return rc;
  rc=prefill_wait(o,p->ticket,PF_WAIT_NS);if(rc)return rc;
  p->ticket=0;
 }
 p->upload_ns+=role_now_ns()-begin;u64 posted=role_now_ns();
 rc=prefill_run_post(o);if(rc)return rc;
 p->post_ns+=role_now_ns()-posted;
 if(p->cpu_n_tasks){int cr=prefill_cpu_run(o);if(cr)return cr;}   /* the CPU share runs while the GPU works on the same run */
 u64 waiting=role_now_ns();
 rc=prefill_wait(o,p->ticket,PF_WAIT_NS);
 if(!rc)p->ticket=0;
 if(!rc&&p->cticket) { /* The terminal Run fence includes the copy stream's final release. */
  int cr=mos_native_poll(mos_ce_transfer_channel(&o->copy_transfer),p->cticket);
  rc=cr==1?0:cr?cr:-EUCLEAN; /* Contradictory completion retains the lease. */
  if(cr==1)p->cticket=0;
 }
 if(!rc&&p->upload_ticket) { /* LIST is included in the terminal Run fence. */
  int cr=mos_native_poll(mos_ce_transfer_channel(&o->upload_transfer),p->upload_ticket);
  rc=cr==1?0:cr?cr:-EUCLEAN;
  if(cr==1)p->upload_ticket=0;
 }
 if(rc==-ETIMEDOUT)pr_err("ROLE_FLASH_PREFILL_HANG sem_d=%u d_value=%u sem_c=%u c_value=%u\n",READ_ONCE(*(u32 *)((u8 *)p->push->cpu+PF_SEM_D)),p->d_value,READ_ONCE(*(u32 *)((u8 *)p->push->cpu+PF_SEM_C)),p->c_value);
 p->complete_wait_ns+=role_now_ns()-waiting;
 {u64 w=role_now_ns()-begin;p->wait_ns+=w;p->runs++;
 }
 if(!rc){prefill_share_observe_gpu(o);prefill_share_observe_wall(o);}
 return rc;
}
/* PLE is not read by embedding/first-layer attention or routing. Post
 * its hash now, overlap that first GPU run, then join before Expert inputs
 * can reuse the disk/coordinator and before layer1 can consume PLE output. */
static int prefill_submit_ple(struct joint_owner *o,const int *tokens,const u32 *counts,
 int (*history)[2],u32 sequences) {
 struct prefill_path *p=&o->prefill;
 const struct mos_strata_instance_binding *b=&o->instance.binding;
 if(o->prefill.source.weights.geometry->n!=2560)return -EINVAL; /* existing PLE decoder ABI */
 u32 rows=0;for(u32 n=0;n<sequences;n++)rows+=counts[n];
 u64 began=role_now_ns();p->ple_finished_at=0;
 int rc=prefill_ple_job_start(&p->ple_job,b->ple_source,tokens,counts,
  (const int (*)[2])history,sequences,b->ple_buffer,b->ple_buffer_physical,
  (float *)((u8 *)p->host.cpu+p->ple),(u64)rows*o->prefill.source.weights.geometry->n*sizeof(float));
 if(rc)return rc;
 prefill_ple_progress(p); /* post only; never wait on the coordinator */
 rc=prefill_submit(o);
 u64 join=role_now_ns(),end=join+PF_WAIT_NS;int pr;
 while(!(pr=prefill_ple_progress(p))){
  if(role_now_ns()>=end){pr=-ETIMEDOUT;break;}role_pause();
 }
 p->ple_wait_ns+=role_now_ns()-join;
 p->ple_ns+=(p->ple_finished_at?p->ple_finished_at:role_now_ns())-began;
 /* Even an unsuccessful GPU post must fence its posted CPU/disk work.
  * A timeout/unknown ticket stays in the owned job for prefill_drain. */
 if(!rc&&pr==1)memcpy(history,p->ple_job.history,sequences*sizeof(*history));
 return rc?rc:pr==1?0:pr;
}
/* Existing state diagnostic helpers below use one fenced copy batch. */
static u64 prefill_time_copies(struct joint_owner *o,struct mos_native_dma *c,u32 n) {
 struct prefill_path *p=&o->prefill;u64 ticket=0,begin;size_t words;
 WRITE_ONCE(*(u32 *)((u8 *)p->push->cpu+PF_SEM_C),0);
 if(mos_native_dma_batch_pushbuffer(c,n,(u32 *)((u8 *)p->push->cpu+PF_PUSH),(p->push->bytes-PF_PUSH)/sizeof(u32),&words))return 0;
 begin=role_now_ns();
 if(mos_native_post(&o->channel,p->push->va+PF_PUSH,words,(u32 *)((u8 *)p->push->cpu+PF_SEM_C),1,&ticket))return 0;
 if(joint_native_wait(o,ticket,PF_WAIT_NS))return 0;
 return role_now_ns()-begin;
}
/* Slot test: copy slot 0's session state (every per-session bank family) over slots 1..SLOTS-1, so those rows
 * carry the same sequence and must produce the same tokens as slot 0 if the slot clones are right. */
static int prefill_slot_clone(struct joint_owner *o,u32 slot) {   /* slot 0: every slot bank; k>=1: slot k only */
#if defined(MOS_STRATA_SLOT_PORTS)&&MOS_STRATA_SLOT_PORTS
 struct prefill_path *p=&o->prefill;struct mos_native_dma *c=o->slot_copies;u32 n=0;
 if(slot>=o->live->slots.count)return -EINVAL;
 for(u32 r=0;r<o->live->slots.ranges;r++)for(u32 k=0;k<o->live->slots.count-1;k++)
  if(!slot||slot==k+1)c[n++]=(struct mos_native_dma){o->slot_rows[(u64)r*(o->live->slots.count+1)+1],o->slot_rows[(u64)r*(o->live->slots.count+1)+k+2],p->push->va+PF_SEM_C,(u32)o->slot_rows[(u64)r*(o->live->slots.count+1)],1};
 u64 ns=prefill_time_copies(o,c,n);
 pr_info("ROLE_FLASH_SLOT_CLONE slot=%u copies=%u ns=%llu\n",slot,n,ns);
 return ns?0:-EIO;
#else
 return -ENOSYS;
#endif
}
/* One chunk of the prompt (Prefill::run_impl for one chunk, the CPU share
 * off): tokens [0,rows) of `tokens` at positions from p0. The GPU runs
 * from one MoE half's route to its readback; the CPU groups; the walk and
 * the layers after it are the next run. */
static void prefill_stage_reset(struct prefill_path *p) {
 p->ple_wait_ns=0;p->ple_gpu_polls=0;
 p->disk_groups=0;p->disk_experts=0;p->disk_input_bytes=p->disk_wait_ns=p->share_gpu_first_ns=0;
 p->qmd_time_marks=p->ce_time_marks=0;
 p->table_dma_bytes=0;p->cache_full_roots=p->cache_reused_roots=p->resident_chain_groups=0;
 p->serial_gemms=0;p->gemm_semaphore_bytes=0;
 p->parallel_gemms=0;p->gemm_partial_output_bytes=0;p->ring_release_count=p->ring_wait_count=p->pipelined_batches=0;
 p->upload_ns=p->post_ns=p->complete_wait_ns=p->cpu_work_ns=p->draft_ns=p->gpu_expert_ns=p->gpu_streamed=0;
 p->gpu_last_ns=p->wall_ns=p->paired_wall_ns=p->paired_gpu_ns=0;p->paired_samples=0;
 p->gpu_samples=p->gpu_invalid=p->wall_samples=p->wall_invalid=p->wall_shared=p->wall_gate_on=0;
}
static void prefill_stage_report(struct prefill_path *p) {

 pr_info("ROLE_FLASH_PREFILL_DISK experts=%llu source_bytes=%llu groups=%u wait_ns=%llu\n",p->disk_experts,p->disk_input_bytes,p->disk_groups,p->disk_wait_ns);
 pr_info("ROLE_FLASH_PREFILL_PLE wait_ns=%llu gpu_polls=%u first_route_overlap=1\n",p->ple_wait_ns,p->ple_gpu_polls);
 pr_info("ROLE_FLASH_PREFILL_TIMING qmd_marks=%u ce_marks=%u\n",p->qmd_time_marks,p->ce_time_marks);
 pr_info("ROLE_FLASH_PREFILL_CACHE full_roots=%u reused_roots=%u chained_resident_groups=%u\n",p->cache_full_roots,p->cache_reused_roots,p->resident_chain_groups);
 pr_info("ROLE_FLASH_PREFILL_TABLES bytes_per_run=%u published_bytes=%llu gpu_resident=1\n",p->table_bytes,p->table_dma_bytes);
 pr_info("ROLE_FLASH_PREFILL_GEMM serial_split_launches=%u semaphore_bytes=%llu\n",p->serial_gemms,p->gemm_semaphore_bytes);
 pr_info("ROLE_FLASH_PREFILL_PARALLEL gemms=%u workspace_bytes=%llu partial_output_bytes=%llu\n",p->parallel_gemms,p->gemm_partial_bytes,p->gemm_partial_output_bytes);
 pr_info("ROLE_FLASH_PREFILL_RING gather_releases=%u reuse_waits=%u\n",p->ring_release_count,p->ring_wait_count);
 pr_info("ROLE_FLASH_PREFILL_CE pipelined_batches=%u\n",p->pipelined_batches);
 pr_info("ROLE_FLASH_PREFILL_STAGES upload_ns=%llu post_ns=%llu complete_wait_ns=%llu cpu_work_ns=%llu draft_ns=%llu gpu_expert_ns=%llu gpu_streamed=%llu\n",
  p->upload_ns,p->post_ns,p->complete_wait_ns,p->cpu_work_ns,p->draft_ns,p->gpu_expert_ns,p->gpu_streamed);
 pr_info("ROLE_FLASH_PREFILL_EXPERT_PHASE wall_ns=%llu paired_wall_ns=%llu paired_gpu_ns=%llu paired_samples=%u\n",
  p->wall_ns,p->paired_wall_ns,p->paired_gpu_ns,p->paired_samples);
 pr_info("ROLE_FLASH_PREFILL_SHARE_TIMES gpu_samples=%u gpu_invalid=%u wall_samples=%u wall_invalid=%u shared=%u gate_on=%u c_ema_ns=%llu g_ema_ns=%llu before_cpu_join=1\n",
  p->gpu_samples,p->gpu_invalid,p->wall_samples,p->wall_invalid,p->wall_shared,p->wall_gate_on,p->share_c_ema,p->share_g_ema);
}
static int prefill_chunk(struct joint_owner *o,const int *tokens,u32 rows,u64 p0,int history[2]) {
 const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;
 u32 qsa=0,gdn=0;bool normed=false;int rc;
 rc=prefill_inputs_begin(o);if(rc)return rc;
 rc=prefill_run_start(o);if(rc){pr_err("ROLE_FLASH_PREFILL_RUN_ERROR status=%d line=%d chunk_rows=%u\n",rc,__LINE__,rows);return rc;}

 rc=prefill_embed(o,tokens,rows);if(rc){pr_err("ROLE_FLASH_PREFILL_RUN_ERROR status=%d line=%d chunk_rows=%u\n",rc,__LINE__,rows);return rc;}
 for(u32 l=0;l<g->layers;l++) {
  const struct mos_prefill_weight *next_attn=l+1<g->layers&&l+1!=1?PF_WEIGHT(l+1,HC_ATTN_NORM):NULL;

  if(l==1){rc=prefill_ple(o,rows);if(rc){pr_err("ROLE_FLASH_PREFILL_RUN_ERROR status=%d line=%d chunk_rows=%u\n",rc,__LINE__,rows);return rc;}}

  rc=prefill_hc_read(o,l,0,rows,normed);if(rc){pr_err("ROLE_FLASH_PREFILL_RUN_ERROR status=%d line=%d chunk_rows=%u\n",rc,__LINE__,rows);return rc;}
  if(l%g->attention_interval==g->attention_interval-1){rc=prefill_qsa(o,l,qsa++,p0,rows);}
  else rc=prefill_gdn(o,l,gdn++,rows);
  if(rc){pr_err("ROLE_FLASH_PREFILL_RUN_ERROR status=%d line=%d chunk_rows=%u\n",rc,__LINE__,rows);return rc;}
  rc=prefill_hc_write(o,PF_WEIGHT(l,HC_FFN_NORM),rows);if(rc){pr_err("ROLE_FLASH_PREFILL_RUN_ERROR status=%d line=%d chunk_rows=%u\n",rc,__LINE__,rows);return rc;}

  rc=prefill_moe_route(o,l,rows,true);if(rc){pr_err("ROLE_FLASH_PREFILL_RUN_ERROR status=%d line=%d chunk_rows=%u\n",rc,__LINE__,rows);return rc;}
  rc=l?prefill_submit(o):prefill_submit_ple(o,tokens,&rows,(int (*)[2])history,1);
  if(rc){pr_err("ROLE_FLASH_PREFILL_RUN_ERROR status=%d line=%d chunk_rows=%u\n",rc,__LINE__,rows);return rc;}
  rc=prefill_run_start(o);if(rc){pr_err("ROLE_FLASH_PREFILL_RUN_ERROR status=%d line=%d chunk_rows=%u\n",rc,__LINE__,rows);return rc;}
  rc=prefill_moe_walk(o,l,rows,next_attn);if(rc){pr_err("ROLE_FLASH_PREFILL_RUN_ERROR status=%d line=%d chunk_rows=%u\n",rc,__LINE__,rows);return rc;}
  normed=next_attn!=NULL;
 }
 rc=prefill_submit(o);if(rc){pr_err("ROLE_FLASH_PREFILL_RUN_ERROR status=%d line=%d chunk_rows=%u\n",rc,__LINE__,rows);return rc;}
 return mos_inputs_end(&o->prefill.inputs,1);
}
/* Several prompts in one read: the chunk holds whole sequences one after another (rows [row0, row0+rows) of every per-row
 * buffer); the sequence-specific launches (PLE history, GDN conv and scan, the QSA layers) run once per sequence on its slice of
 * the buffers and on its own session bank (addresses shifted by -bank*0x10000000), the generic ones (norms, projections, the
 * Expert walk) once over all rows, so every Expert is read once for all prompts. */
struct prefill_saved {struct prefill_buffers b;u64 steps,ple;u32 state_slot;};
static void prefill_enter(struct prefill_path *p,struct prefill_saved *v,u32 row0,u32 bank) {
 const struct mos_prefill_geometry *g=p->source.weights.geometry;struct prefill_buffers *b=&p->buf;
 u64 c=g->zv+2ULL*g->hk*g->s,d=(u64)g->n*g->hc,qz=(u64)g->heads*g->head_dim,kvw=(u64)g->kv_heads*g->head_dim,iq=(u64)g->idx_heads*g->idx_dim;
 u64 cap=g->idx_top_k+PF_IDX_BLOCK-1,r=row0;
 v->b=*b;v->steps=p->steps;v->ple=p->ple;v->state_slot=p->state_slot;
 b->emb+=r*g->n*4;b->R+=r*d*4;b->mixed_bf+=r*g->n*2;b->mixed_bf_lo+=r*g->n*2;b->mixed_h+=r*g->n*2;
 b->qkv+=r*c*4;b->z+=r*g->zv*4;b->ab+=r*2*g->hv*4;b->gate+=r*g->hv*4;b->beta+=r*g->hv*4;b->hbuf+=r*c*4;b->y+=r*g->zv*4;b->y_h+=r*g->zv*2;
 b->qf+=r*qz*2*4;b->kc+=r*kvw*4;b->vc+=r*kvw*4;b->q+=r*qz*4;b->idx_raw+=r*g->idx_dim*4;b->q_idx+=r*iq*4;b->sel_ids+=r*cap*4;
 b->attn+=r*qz*4;b->attn_h+=r*qz*2;
 p->steps+=r*16;p->ple+=r*g->n*4;p->state_slot=bank;
}
static void prefill_leave(struct prefill_path *p,const struct prefill_saved *v) {p->buf=v->b;p->steps=v->steps;p->ple=v->ple;p->state_slot=v->state_slot;}
#define PF_FAIL(rc) do{pr_err("ROLE_FLASH_PREFILL_RUN_ERROR status=%d line=%d chunk_rows=%u seqs=%u\n",(rc),__LINE__,total,n);return (rc);}while(0)
static int prefill_chunk_multi(struct joint_owner *o,const int *tokens,struct prefill_seq *seq,u32 n,u32 total) {
 const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;struct prefill_path *p=&o->prefill;struct prefill_saved v;
 u32 qsa=0,gdn=0;bool normed=false;int rc;
 u32 *counts=o->slot_counts;int (*histories)[2]=o->slot_histories;
 for(u32 i=0;i<n;i++){counts[i]=seq[i].rows;memcpy(histories[i],seq[i].history,sizeof(histories[i]));}
 rc=prefill_inputs_begin(o);if(rc)return rc;
 rc=prefill_run_start(o);if(rc)PF_FAIL(rc);

 rc=prefill_embed(o,tokens,total);if(rc)PF_FAIL(rc);
 for(u32 l=0;l<g->layers;l++) {
  const struct mos_prefill_weight *next_attn=l+1<g->layers&&l+1!=1?PF_WEIGHT(l+1,HC_ATTN_NORM):NULL;

  if(l==1)for(u32 i=0;i<n;i++) {
   prefill_enter(p,&v,seq[i].row0,seq[i].bank);rc=prefill_ple(o,seq[i].rows);prefill_leave(p,&v);if(rc)PF_FAIL(rc);
  }

  rc=prefill_hc_read(o,l,0,total,normed);if(rc)PF_FAIL(rc);
  for(u32 i=0;i<n;i++) {
   prefill_enter(p,&v,seq[i].row0,seq[i].bank);
   if(l%g->attention_interval==g->attention_interval-1)rc=prefill_qsa(o,l,qsa,0,seq[i].rows);
   else rc=prefill_gdn(o,l,gdn,seq[i].rows);
   prefill_leave(p,&v);if(rc)PF_FAIL(rc);
  }
  if(l%g->attention_interval==g->attention_interval-1)qsa++;else gdn++;
  rc=prefill_hc_write(o,PF_WEIGHT(l,HC_FFN_NORM),total);if(rc)PF_FAIL(rc);

  rc=prefill_moe_route(o,l,total,true);if(rc)PF_FAIL(rc);
  rc=l?prefill_submit(o):prefill_submit_ple(o,tokens,counts,histories,n);if(rc)PF_FAIL(rc);
  if(!l)for(u32 i=0;i<n;i++)memcpy(seq[i].history,histories[i],sizeof(histories[i]));
  rc=prefill_run_start(o);if(rc)PF_FAIL(rc);
  rc=prefill_moe_walk(o,l,total,next_attn);if(rc)PF_FAIL(rc);
  normed=next_attn!=NULL;
 }
 rc=prefill_submit(o);if(rc)PF_FAIL(rc);
 return mos_inputs_end(&o->prefill.inputs,1);
}
/* Fresh prompts into banks[i]. Local PLE histories are scratch; the caller
 * publishes their version records only after this complete prompt fence. */
static int prefill_prompt_multi(struct joint_owner *o,const int *tokens,const u32 *counts,const u32 *banks,u32 n) {
 struct prefill_path *p=&o->prefill;struct prefill_seq *seq=o->slot_sequences;u32 total=0;int rc;
 if(!p->ready)return -ENODEV;
 if(p->ple_job.active||p->disk_ticket||p->disk_input.state!=MOS_EXPERT_EMPTY)return -EBUSY;
 if(!n||n>o->live->slots.count)return -EINVAL;
 for(u32 i=0;i<n;i++){if(!counts[i]||banks[i]>=o->live->slots.count)return -EINVAL;seq[i]=(struct prefill_seq){.row0=total,.rows=counts[i],.bank=banks[i]};
  memcpy(seq[i].history,o->slot_versions[banks[i]].history,sizeof(seq[i].history));total+=counts[i];}
 if(total>p->source.chunk)return -EINVAL;
 u64 begin=role_now_ns();

 p->wait_ns=p->ple_ns=p->runs=p->bind_ns=p->launches=p->copy_bytes=p->copy_count=p->resident=p->segments=p->cpu_ns=p->cpu_experts=p->cpu_rows_total=0;
 prefill_stage_reset(p);
 rc=prefill_chunk_multi(o,tokens,seq,n,total);
 p->state_slot=0;

 pr_info("ROLE_FLASH_PREFILL_MULTI status=%d seqs=%u tokens=%u total_ns=%llu ple_ns=%llu gpu_wait_ns=%llu runs=%llu launches=%llu copies=%llu copy_bytes=%llu resident_experts=%llu segments=%llu\n",
  rc,n,total,role_now_ns()-begin,p->ple_ns,p->wait_ns,p->runs,p->launches,p->copy_count,p->copy_bytes,p->resident,p->segments);
 prefill_stage_report(p);
 return rc;
}
/* The draft head's K/V for the prompt cells (MtpDrafter prefill over the prompt): the chunk's final
 * residual rows, eight at a time, go to the draft Programs' window buffer (their prompt source) and
 * the draft-prompt Program runs on them; row t of the chunk is cell position0+t and takes the token
 * at the next position. `next` holds one token past the chunk's last row. */
#if MOS_STRATA_DRAFT_HEAD
static int prefill_draft_cells(struct joint_owner *o,const int *tokens,const int *next,u32 rows,u64 position) {
 const struct mos_prefill_geometry *g=o->prefill.source.weights.geometry;struct prefill_path *p=&o->prefill;
 u64 row_bytes=(u64)g->n*g->hc*4;int rc;
 if(!o->live->draft.window||row_bytes!=(u64)o->live->draft.hc*o->live->draft.embedding*4)return -EINVAL;
 for(u32 s=0;s<rows;s+=o->live->draft.max_rows) {
  u32 m=min_t(u32,o->live->draft.max_rows,rows-s);int *nx=o->draft_tokens;
  for(u32 t=0;t<m;t++)nx[t]=s+t+1<rows?tokens[s+t+1]:next[0];
  WRITE_ONCE(*(u32 *)((u8 *)p->push->cpu+PF_SEM_LIST),0);
  struct mos_native_dma copy={p->buf.R+s*row_bytes,o->live->draft.window,p->push->va+PF_SEM_LIST,m*row_bytes,1};
  rc=mos_native_dma_pushbuffer(&copy,(u32 *)((u8 *)p->push->cpu+PF_LIST_PUSH));if(rc)return rc;
  p->ticket=0;
  rc=mos_native_post(&o->channel,p->push->va+PF_LIST_PUSH,17,(u32 *)((u8 *)p->push->cpu+PF_SEM_LIST),1,&p->ticket);if(rc)return rc;
  rc=joint_native_wait(o,p->ticket,PF_WAIT_NS);if(rc)return rc;
  p->ticket=0;
  rc=joint_draft_start(o,MOS_IMAGE_PROGRAM_DRAFT_PROMPT,nx,m,position+s);if(rc)return rc;
  u64 end=role_now_ns()+PF_WAIT_NS;
  while(!(rc=joint_draft_poll(o))){if(role_now_ns()>=end)return -ETIMEDOUT;role_pause();}
  if(rc!=1)return rc;
  o->draft_phase=0;
 }
 return 0;
}
#endif
/* Completion deltas include preceding copies, waits and host gaps. They are
 * NOT isolated kernel durations. No duration cutoff reclassifies them. */

/* The prompt tokens [0,n), at positions from `position`, in chunks of the workspace's size.
 * tokens[n] (the token after the last row) must be readable: the draft head's cell n-1 takes it. */
static int prefill_prompt(struct joint_owner *o,const int *tokens,u32 n,u32 position) {
 struct prefill_path *p=&o->prefill;int history[2],rc=0;
 if(!p->ready)return -ENODEV;
 if(p->ple_job.active||p->disk_ticket||p->disk_input.state!=MOS_EXPERT_EMPTY)return -EBUSY;
 u64 begin=role_now_ns();

 p->wait_ns=p->ple_ns=p->runs=p->bind_ns=p->launches=p->copy_bytes=p->copy_count=p->resident=p->segments=p->cpu_ns=p->cpu_experts=p->cpu_rows_total=0;
 prefill_stage_reset(p);
 memcpy(history,o->instance.version.history,sizeof(history));
 for(u32 c0=0;c0<n&&!rc;c0+=p->source.chunk) {
  u32 rows=min_t(u32,p->source.chunk,n-c0);
  rc=prefill_chunk(o,tokens+c0,rows,(u64)position+c0,history);
#if MOS_STRATA_DRAFT_HEAD
  if(!rc&&mos_strata_model_drafts(o)){u64 dt=role_now_ns();rc=prefill_draft_cells(o,tokens+c0,tokens+c0+rows,rows,(u64)position+c0);p->draft_ns+=role_now_ns()-dt;}
#endif
 }
 if(!rc){struct mos_state_commit committed={&o->instance.version,tokens,n,n,position};rc=mos_commit_batch(&committed,1);}

 pr_info("ROLE_FLASH_PREFILL_TIME status=%d tokens=%u total_ns=%llu ple_ns=%llu gpu_wait_ns=%llu runs=%llu launches=%llu bind_ns=%llu copies=%llu copy_bytes=%llu resident_experts=%llu segments=%llu\n",rc,n,role_now_ns()-begin,p->ple_ns,p->wait_ns,p->runs,p->launches,p->bind_ns,p->copy_count,p->copy_bytes,p->resident,p->segments);
 pr_info("ROLE_FLASH_PREFILL_CPU_SHARE experts=%llu rows=%llu cpu_ns=%llu permille=%u wave=%u disk_experts=%llu resident_prefix=%d\n",p->cpu_experts,p->cpu_rows_total,p->cpu_ns,o->policy.cpu_share_permille,p->cpu_wave,p->disk_experts,(int)p->resident_prefix);
 prefill_stage_report(p);

 return rc;
}
/* Poll BOTH streams before any model teardown, including a CE post whose
 * later compute post failed. Errors retain tickets and every borrowed object.
 * The compute ticket covers its terminal SYS fence, including H readback. */
static int prefill_drain(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;int rc;
 if(p->ple_job.active){rc=prefill_ple_progress(p);if(p->ple_job.active)return rc<0?rc:0;}
 if(p->disk_input.state!=MOS_EXPERT_EMPTY){
  rc=mos_expert_input_poll(&p->disk_input);if(!rc)return 0;
  int retired=mos_expert_input_retire(&p->disk_input);if(retired)return rc<0?rc:retired;
 }
 if(p->disk_ticket){rc=mos_native_poll(p->disk_cc?mos_ce_transfer_channel(&o->copy_transfer):&o->channel,p->disk_ticket);if(rc!=1)return rc;p->disk_ticket=0;}

 if(p->ticket){rc=mos_native_poll(&o->channel,p->ticket);if(rc!=1)return rc;p->ticket=0;}
 if(p->cticket){rc=mos_native_poll(mos_ce_transfer_channel(&o->copy_transfer),p->cticket);if(rc!=1)return rc;p->cticket=0;}
 if(p->upload_ticket){rc=mos_native_poll(mos_ce_transfer_channel(&o->upload_transfer),p->upload_ticket);if(rc!=1)return rc;p->upload_ticket=0;}
 rc=mos_inputs_end(&p->inputs,1);if(rc)return rc;
 return 1;
}
/* Retire after every prompt launch fenced (close runs with no Step). */
static int prefill_retire(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;int rc;
 if(p->ple_job.active||p->disk_ticket||p->disk_input.state!=MOS_EXPERT_EMPTY)return -EBUSY;
 if(p->inputs.group||p->inputs.count)return -EBUSY;
 p->ready=false;
 struct joint_object *objects[]={&p->metadata,&p->tpl,&p->list,&p->stage,&p->cpush,&p->hmix,&p->hout,&p->cpuws,&p->push_pair[0],&p->push_pair[1],&p->group_tables,&p->host,&p->work,&p->code};
 for(u32 i=0;i<ARRAY_SIZE(objects);i++)if(objects[i]->bytes&&(rc=joint_object_retire(objects[i])))return rc;
 return 0;
}
