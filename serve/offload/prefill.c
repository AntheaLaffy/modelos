/* SPDX-License-Identifier: MIT */
/* Strata's batched prompt path on the Flash owner (see prefill.h). Included
 * by model.c: it uses the owner's objects, frame and channel. */
#if defined(MOS_PREFILL_MODULES) && MOS_PREFILL_MODULES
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
 PF_GEMM_ROWS=64,PF_GEMM_COLS=128, /* serve/offload/prefill-gemm.cu tile */
};
/* The stage's head: the run and copy pushbuffers and their release words;
 * descriptors follow at the same offsets in the stage and the VRAM list. */
enum {PF_RUN_PUSH=0,PF_COPY_PUSH=2048,PF_RELEASE=3072,PF_COPY_RELEASE=3088,PF_DESCRIPTORS=4096};
#define PF_WEIGHT(l,role) (&mos_prefill_weights[l][MOS_PREFILL_W_##role])

/* GGUF block geometry of the dense formats, and Strata's dequant kernel for each. */
static int prefill_dequant(u32 type,u32 *kernel,u32 *elements,u32 *bytes) {
 switch(type) {
 case 12:*kernel=MOS_PREFILL_DEQUANT_Q4_K;*elements=256;*bytes=144;return 0;
 case 14:*kernel=MOS_PREFILL_DEQUANT_Q6_K;*elements=256;*bytes=210;return 0;
 case 20:*kernel=MOS_PREFILL_DEQUANT_IQ4_NL;*elements=32;*bytes=18;return 0;
 case 23:*kernel=MOS_PREFILL_DEQUANT_IQ4_XS;*elements=256;*bytes=136;return 0;
 default:return -EOPNOTSUPP;
 }
}

/* A launch's arguments in ordinal order, each at its C width. */
struct prefill_args {struct mos_native_argument a[16];u64 v[16];u32 n;};
static void prefill_arg(struct prefill_args *p,const void *v,size_t bytes) {
 memcpy(&p->v[p->n],v,bytes);p->a[p->n]=(struct mos_native_argument){(const u8 *)&p->v[p->n],bytes};p->n++;
}
#define PA64(p,x) do{u64 _x=(u64)(x);prefill_arg(p,&_x,8);}while(0)
#define PA32(p,x) do{u32 _x=(u32)(x);prefill_arg(p,&_x,4);}while(0)
#define PAF(p,x) do{float _x=(x);prefill_arg(p,&_x,4);}while(0)

/* Append one launch to the list: bank 0 and QMD written into the stage at
 * the offsets they keep in the VRAM list, chained after the previous QMD.
 * Only the chain's tail keeps its release. */
static int prefill_launch(struct joint_owner *o,u32 k,u32 gx,u32 gy,u32 gz,u32 bx,u32 by,u32 bz,u32 dynamic,
 const struct prefill_args *args) {
 struct prefill_path *p=&o->prefill;struct prefill_list *l=&p->run;
 const struct mos_prefill_entry *e=mos_prefill_entries+k;
 const struct mos_prefill_module *m=mos_prefill_modules+e->module;
 const u8 *cubin=(const u8 *)o->load_raw+MOS_PREFILL_OFFSET+m->offset;
 struct mos_native_windows windows={strata_graph_context.shared_window,strata_graph_context.local_window};
 struct mos_native_prepared d;
 u64 bank=ALIGN(l->used,256),qmd;
 if(bank>=p->stage.bytes)return -ENOSPC;
 int rc=mos_native_bind(cubin,m->bytes,(const u8 *)e->name,strlen(e->name),p->module_va[e->module],p->list.va+bank,
  (u8 *)p->stage.cpu+bank,p->stage.bytes-bank,args->a,args->n,&windows,&d);
 if(rc)return rc;
 qmd=ALIGN(bank+d.constant0_bytes,256);
 if(qmd+96*sizeof(u32)>p->stage.bytes)return -ENOSPC;
 struct mos_native_launch launch={.program=d.program,.code_bytes=d.code_bytes,.registers=d.registers,
  .shared_bytes=d.shared_section_bytes+dynamic,.local_bytes=d.local_bytes,.grid={gx,gy,gz},.block={bx,by,bz},
  .release_address=p->stage.va+PF_RELEASE,.release_value=p->value};
 memcpy(launch.constants,d.constants,sizeof(launch.constants));
 u32 *words=(u32 *)((u8 *)p->stage.cpu+qmd);
 rc=mos_native_qmd(&launch,words,(u8 *)p->stage.cpu+bank,d.constant0_bytes);if(rc)return rc;
 if(l->count){rc=mos_native_chain_qmd(l->last,p->list.va+qmd,words,0);if(rc)return rc;}
 else l->root=p->list.va+qmd;
 l->last=words;l->used=qmd+96*sizeof(u32);l->count++;
 return 0;
}
static void prefill_list_start(struct prefill_path *p) {
 p->run=(struct prefill_list){.used=PF_DESCRIPTORS};p->value++;if(!p->value)p->value=1;
}
/* Post the written descriptors' CE copy into the VRAM list. */
static int prefill_list_copy(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;
 struct mos_native_dma copy={p->stage.va+PF_DESCRIPTORS,p->list.va+PF_DESCRIPTORS,p->stage.va+PF_COPY_RELEASE,
  p->run.used-PF_DESCRIPTORS,1};
 int rc=mos_native_dma_pushbuffer(&copy,(u32 *)((u8 *)p->stage.cpu+PF_COPY_PUSH));if(rc)return rc;
 p->ticket=0;
 return mos_native_post(&o->channel,p->stage.va+PF_COPY_PUSH,17,(u32 *)((u8 *)p->stage.cpu+PF_COPY_RELEASE),1,&p->ticket);
}
/* Post the chain from its root; the context registers come first when
 * another producer last held the channel. */
static int prefill_list_run(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;u32 *push=(u32 *)((u8 *)p->stage.cpu+PF_RUN_PUSH);
 int words=joint_context_registers(o,push,(PF_COPY_PUSH-PF_RUN_PUSH)/sizeof(u32)-8);if(words<0)return words;
 int rc=mos_native_pushbuffer(p->run.root,push+words);if(rc)return rc;
 p->ticket=0;
 return mos_native_post(&o->channel,p->stage.va+PF_RUN_PUSH,words+8,(u32 *)((u8 *)p->stage.cpu+PF_RELEASE),p->value,&p->ticket);
}

/* Y = X . W^T on the prompt GEMM module (FP16 or BF16 operands, FP32 sums);
 * accumulate adds into Y (Strata's beta 1). */
static int prefill_gemm(struct joint_owner *o,u32 kernel,u64 x,u32 ldx,u64 w,u64 y,u32 ldy,u32 rows,u32 cols,u32 depth,u32 accumulate) {
 struct prefill_args a={0};
 PA64(&a,x);PA32(&a,ldx);PA64(&a,w);PA64(&a,y);PA32(&a,ldy);PA32(&a,rows);PA32(&a,cols);PA32(&a,depth);PA32(&a,accumulate);
 return prefill_launch(o,kernel,DIV_ROUND_UP(cols,PF_GEMM_COLS),DIV_ROUND_UP(rows,PF_GEMM_ROWS),1,PF_BLOCK,1,1,0,&a);
}
/* native_proj: the GGUF blocks dequantized to FP16 in the scratch, then the FP16 product. */
static int prefill_native(struct joint_owner *o,const struct mos_prefill_weight *w,u64 x,u32 ldx,u64 y,u32 ldy,u32 rows) {
 struct prefill_path *p=&o->prefill;struct prefill_args a={0};u32 kernel,elements,bytes;
 int rc=prefill_dequant(w->type,&kernel,&elements,&bytes);if(rc)return rc;
 if(!w->native||w->ne0%elements||(u64)w->ne0*w->ne1>p->scratch_elements)return -EINVAL;
 u64 groups=w->ne0/32;
 PA64(&a,w->native);PA64(&a,(u64)w->ne0/elements*bytes);PA64(&a,0);PA64(&a,w->ne1);PA64(&a,groups);PA64(&a,w->ne0);PA64(&a,p->buf.scratch);
 rc=prefill_launch(o,kernel,DIV_ROUND_UP((u64)w->ne1*groups,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);if(rc)return rc;
 return prefill_gemm(o,MOS_PREFILL_GEMM_F16,x,ldx,p->buf.scratch,y,ldy,rows,w->ne1,w->ne0,0);
}
/* bf16_proj: the BF16 weight on the BF16 activations, then on their low
 * halves when the stage keeps them (STRATA_PREFILL_BF16X2). */
static int prefill_bf16(struct joint_owner *o,const struct mos_prefill_weight *w,u64 x,u64 x_lo,u32 ldx,u64 y,u32 ldy,u32 rows) {
 u32 cols=w->ne1?w->ne1:1;
 if(!w->data)return -EINVAL;
 int rc=prefill_gemm(o,MOS_PREFILL_GEMM_BF16,x,ldx,w->data,y,ldy,rows,cols,w->ne0,0);
 return rc||!x_lo?rc:prefill_gemm(o,MOS_PREFILL_GEMM_BF16,x_lo,ldx,w->data,y,ldy,rows,cols,w->ne0,1);
}

/* The hyper-connection read of a half (run_impl "hc read"): the row scales
 * and BF16 image when the previous write did not leave them, the low-rank
 * down projection, SiLU, the up projection mixed into the half's input
 * (mixed, its BF16 and FP16 images) and the inject logits. */
static int prefill_hc_read(struct joint_owner *o,u32 l,u32 half,u32 rows,bool normed) {
 const struct mos_prefill_geometry *g=&mos_prefill_geometry;const struct prefill_buffers *b=&o->prefill.buf;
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
 return prefill_bf16(o,wi,b->xn16,0,d,b->inj,g->hc,rows);
}
/* The hyper-connection write of a half, fused with the next half's row
 * scales and BF16 image (gr_write_norm_rs) when a next half follows. */
static int prefill_hc_write(struct joint_owner *o,const struct mos_prefill_weight *next,u32 rows) {
 const struct mos_prefill_geometry *g=&mos_prefill_geometry;const struct prefill_buffers *b=&o->prefill.buf;
 struct prefill_args a={0};u32 d=g->n*g->hc;
 if(next) {
  PA64(&a,b->R);PA64(&a,b->emb);PA64(&a,b->inj);PA64(&a,g->hc);PA64(&a,next->data);PAF(&a,g->eps);PA64(&a,b->grs);
  PA64(&a,b->xn16);PA64(&a,0);PA64(&a,d);PA32(&a,0);
  return prefill_launch(o,MOS_PREFILL_WRITE_NORM_RS,rows*g->hc,1,1,PF_BLOCK,1,1,0,&a);
 }
 PA64(&a,b->R);PA64(&a,b->emb);PA64(&a,b->inj);PA64(&a,g->hc);PA64(&a,rows);
 return prefill_launch(o,MOS_PREFILL_WRITE,DIV_ROUND_UP((u64)rows*d,PF_BLOCK),1,1,PF_BLOCK,1,1,0,&a);
}
/* The GDN half of layer l (its gdn-th GDN layer): projections in, gates,
 * the causal convolution, the recurrence on the session's state (chunked
 * from PF_CHUNKED_MIN rows), the gated norm and the out projection into bo. */
static int prefill_gdn(struct joint_owner *o,u32 l,u32 gdn,u32 rows) {
 const struct mos_prefill_geometry *g=&mos_prefill_geometry;const struct prefill_buffers *b=&o->prefill.buf;
 u32 c=g->zv+2*g->hk*g->s,heads=g->hv/g->hk;
 u64 state=MOS_PREFILL_GDN_STATE+(u64)gdn*MOS_PREFILL_GDN_LAYER_FLOATS*sizeof(float),conv=state+MOS_PREFILL_GDN_CONV_OFFSET;
 struct prefill_args a;int rc;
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

/* One chunk's buffers (Prefill::carve, attention and GDN sets), sized from
 * the source engine's chunk and the model geometry, in one VRAM object. */
static int prefill_workspace(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;struct prefill_buffers *b=&p->buf;
 const struct mos_prefill_geometry *g=&mos_prefill_geometry;
 u64 t=MOS_PREFILL_CHUNK,d=(u64)g->n*g->hc,c=g->zv+2ULL*g->hk*g->s,end=0;
 u64 nb=DIV_ROUND_UP(min_t(u64,PF_GSB,t),PF_GCH);
 for(u32 l=0;l<MOS_PREFILL_LAYERS;l++)for(u32 r=0;r<MOS_PREFILL_ROLES;r++)
  if(mos_prefill_weights[l][r].native)p->scratch_elements=max_t(u64,p->scratch_elements,(u64)mos_prefill_weights[l][r].ne0*mos_prefill_weights[l][r].ne1);
 struct {u64 *at,bytes;} carve[]={
  {&b->emb,t*g->n*4},{&b->R,t*d*4},{&b->grs,t*g->hc*4},{&b->xn16,t*d*2},{&b->lo,t*g->lr*4},{&b->lo16,t*g->lr*2},
  {&b->gated,t*d*4},{&b->inj,t*g->hc*4},{&b->mixed,t*g->n*4},{&b->mixed_bf,t*g->n*2},{&b->mixed_bf_lo,t*g->n*2},
  {&b->mixed_h,t*g->n*2},{&b->qkv,t*c*4},{&b->z,t*g->zv*4},{&b->ab,t*2*g->hv*4},{&b->gate,t*g->hv*4},
  {&b->beta,t*g->hv*4},{&b->hbuf,t*c*4},{&b->y,t*g->zv*4},{&b->y_h,t*g->zv*2},
  {&b->chunk,nb*g->hv*(2ULL*PF_GCH*PF_GCH+PF_GCH)*4},{&b->scratch,p->scratch_elements*2}};
 for(u32 i=0;i<ARRAY_SIZE(carve);i++){*carve[i].at=end;end=ALIGN(end+carve[i].bytes,256);}
 int rc=joint_object_new(&p->work,1,ALIGN(end,2ULL<<20),2ULL<<20);if(rc)return rc;
 for(u32 i=0;i<ARRAY_SIZE(carve);i++)*carve[i].at+=p->work.va;
 rc=joint_object_new(&p->stage,0,4ULL<<20,4096);if(rc)return rc;
 return joint_object_new(&p->list,1,4ULL<<20,4096);
}

/* Load every prompt module once, at bind, with the Model's channel held and
 * the device banks in place: relocate each image into a RAM stage at its
 * VRAM address, copy the stage to VRAM on the channel, then describe every
 * kernel's entry at its loaded address. The stage is retired afterwards. */
static int prefill_load(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;
 const u8 *modules=(const u8 *)o->load_raw+MOS_PREFILL_OFFSET;
 struct joint_object stage={0};
 /* The CE copies use the initialization command region, idle once the
  * device banks fenced; one release word carries the last copy's value. */
 u32 *commands=(void *)((u8 *)o->frame.cpu+o->qb+o->command_bytes),words=0,value=0;
 u64 offset[MOS_PREFILL_MODULES],end=0,ticket,signal=o->frame.va+o->release_offset;
 int rc,retired;
 if(MOS_PREFILL_OFFSET>o->load_raw_bytes||MOS_PREFILL_BYTES>o->load_raw_bytes-MOS_PREFILL_OFFSET)return -EINVAL;
 for(u32 m=0;m<MOS_PREFILL_MODULES;m++) {
  size_t bytes;
  rc=mos_native_module_bytes(modules+mos_prefill_modules[m].offset,mos_prefill_modules[m].bytes,&bytes);if(rc)return rc;
  offset[m]=ALIGN(end,4096);end=offset[m]+bytes;
 }
 rc=joint_object_new(&p->code,1,ALIGN(end,4096),2ULL<<20);if(rc)return rc;
 rc=joint_object_new(&stage,0,ALIGN(end,4096),4096);if(rc)goto out;
 for(u32 m=0;m<MOS_PREFILL_MODULES;m++) {
  p->module_va[m]=p->code.va+offset[m];
  rc=mos_native_load(modules+mos_prefill_modules[m].offset,mos_prefill_modules[m].bytes,p->module_va[m],
   (u8 *)stage.cpu+offset[m],stage.bytes-offset[m],NULL,0);
  if(rc)goto out;
 }
 for(u64 at=0;at<end;) {
  u32 n=min_t(u64,joint_zero_chunk_bytes(),end-at);
  if(words+17>o->init_command_bytes/sizeof(*commands)){rc=-ENOSPC;goto out;}
  struct mos_native_dma copy={stage.va+at,p->code.va+at,signal,n,++value};
  rc=mos_native_dma_pushbuffer(&copy,commands+words);if(rc)goto out;
  words+=17;at+=n;
 }
 rc=mos_native_post(&o->channel,o->frame.va+o->qb+o->command_bytes,words,(u32 *)((u8 *)o->frame.cpu+o->release_offset),value,&ticket);
 if(rc)goto out;
 rc=joint_native_wait(o,ticket,10000000000ULL);if(rc)goto out;
 for(u32 k=0;k<MOS_PREFILL_KERNELS;k++) {
  const struct mos_prefill_entry *e=mos_prefill_entries+k;
  const struct mos_prefill_module *m=mos_prefill_modules+e->module;
  struct mos_native_prepared *d=p->kernels+k;
  rc=mos_native_requirements(modules+m->offset,m->bytes,(const u8 *)e->name,strlen(e->name),d);if(rc)goto out;
  /* Requirements are module-relative; place them at the loaded module. */
  d->program+=p->module_va[e->module];
  for(u32 b=1;b<ARRAY_SIZE(d->constants);b++)if(d->constants[b].bytes)d->constants[b].address+=p->module_va[e->module];
  p->local_bytes=max_t(u32,p->local_bytes,d->local_bytes);
  p->shared_bytes=max_t(u32,p->shared_bytes,d->shared_section_bytes);
 }
 /* The weights the prompt path reads: placed in the Image, or read from the
  * model disk (mos_prefill_sources) once a layer that needs them is ported. */
 for(u32 l=0;l<MOS_PREFILL_LAYERS;l++)for(u32 r=0;r<MOS_PREFILL_ROLES;r++)
  p->weights+=mos_prefill_weights[l][r].data||mos_prefill_weights[l][r].native;
 rc=prefill_workspace(o);if(rc)goto out;
 p->ready=true;
 pr_info("ROLE_FLASH_PREFILL_MODULES modules=%u kernels=%u code_bytes=%llu copies=%u local_bytes_max=%u shared_bytes_max=%u layers=%u weights=%u from_disk=%u gdn_state=%llx qsa_layers=%u chunk=%u work_bytes=%llu\n",
  (u32)MOS_PREFILL_MODULES,(u32)MOS_PREFILL_KERNELS,p->code.bytes,value,p->local_bytes,p->shared_bytes,
  (u32)MOS_PREFILL_LAYERS,p->weights,(u32)MOS_PREFILL_SOURCES,(u64)MOS_PREFILL_GDN_STATE,(u32)MOS_PREFILL_QSA_LAYERS,
  (u32)MOS_PREFILL_CHUNK,p->work.bytes);
out:
 retired=stage.bytes?joint_object_retire(&stage):0;
 return rc?rc:retired;
}
/* Retire after every prompt launch fenced (close runs with no Step). */
static int prefill_retire(struct joint_owner *o) {
 struct prefill_path *p=&o->prefill;int rc;
 p->ready=false;
 struct joint_object *objects[]={&p->list,&p->stage,&p->work,&p->code};
 for(u32 i=0;i<ARRAY_SIZE(objects);i++)if(objects[i]->bytes&&(rc=joint_object_retire(objects[i])))return rc;
 return 0;
}
#endif
