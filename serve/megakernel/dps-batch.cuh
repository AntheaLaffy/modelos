// SPDX-License-Identifier: MIT
// DPS tile arithmetic is unchanged. This adds request ownership and worklists.
#include "batch-protocol.h"
#include "l1-model-format.h"
namespace db {
using namespace qwen;
struct Meta { int active,progress,generated,inputs,budget,begin,chunk,admitted; };
struct Control { Params root; Meta m[DB_SLOTS]; int stop,decode_ids[DB_SLOTS]; };
constexpr size_t READY=0x18000, PARAMS=0x20000, PAGE_TABLE=0x180000, DECODE_WS=0x200000, PREFILL_WS=0x400000, POOL=0x10000000;
constexpr auto L=workspace_layout();
static_assert(sizeof(Control)<0x10000 && sizeof(Params)*DB_SLOTS<0x4000);
static_assert(PARAMS+sizeof(Params)*DB_SLOTS*DB_CHUNK<DECODE_WS);
static_assert(PARAMS+sizeof(Params)*DB_SLOTS*DB_CHUNK<PAGE_TABLE);
static_assert(PREFILL_WS+L.base_bytes*DB_SLOTS*DB_CHUNK<POOL);
__device__ unsigned acquire(const unsigned *p){unsigned v;asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(v):"l"(p):"memory");return v;}
__device__ void publish(unsigned *p,unsigned v){asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(p),"r"(v):"memory");}
__device__ unsigned long long clock(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));return t;}
__device__ void barrier(unsigned *state){
 __threadfence_system();__syncthreads();
 if(!threadIdx.x){
  unsigned g=atomicAdd(state+1,0);
  if(atomicAdd(state,1)==gridDim.x-1){atomicExch(state,0);__threadfence();atomicAdd(state+1,1);}
  else while(atomicAdd(state+1,0)==g){}
 }
 __syncthreads();
}
__device__ Params bind(Params p,unsigned char *ws){
 p.sync=(unsigned *)(ws+L.sync);p.hidden=(half *)(ws+L.hidden);p.h1=(half *)(ws+L.h1);
 p.q=(half *)(ws+L.q);p.k=(half *)(ws+L.k);p.v=(half *)(ws+L.v);p.attn_out=(half *)(ws+L.attn_out);
 p.act=(half *)(ws+L.act);p.attn_part=(float *)(ws+L.attn_part);p.lm_part=(LmPart *)(ws+L.lm_part);
 return p;
}
}
extern "C" __global__ __launch_bounds__(320,1)
void qwen_dps_batch(unsigned *q,const unsigned char *weights,unsigned char *scratch,float *){
 using namespace qwen;using namespace db;
 const unsigned tid=blockIdx.x*blockDim.x+threadIdx.x,width=gridDim.x*blockDim.x;
 auto &c=*(Control *)scratch;auto *bases=(Params *)(scratch+0x10000);
 auto *table=(QwenDpsLayerWeights *)(scratch+0x14000);
 auto *params=(Params *)(scratch+PARAMS);auto *ready=(unsigned *)(scratch+READY);
 auto *bar=(unsigned *)(scratch+0x17000);
 const auto *header=(const q_header *)weights;
 if(tid<NL){const auto &w=header->layer[tid];table[tid]={weights+w.ln1,weights+w.qn,weights+w.kn,weights+w.ln2,
  {weights+w.wq,nullptr,1.f,0},{weights+w.wk,nullptr,1.f,0},{weights+w.wv,nullptr,1.f,0},
  {weights+w.wo,nullptr,1.f,0},{weights+w.wg,nullptr,1.f,0},{weights+w.wu,nullptr,1.f,0},{weights+w.wd,nullptr,1.f,0}};}
 if(!tid){
  c.root={};c.root.layers=table;c.root.embed=(const half *)(weights+header->embedding);
  c.root.final_norm=(const half *)(weights+header->norm);c.root.cos_t=(const half *)(weights+header->rope_cos);c.root.sin_t=(const half *)(weights+header->rope_sin);
  c.root.lm={weights+header->embedding,nullptr,1.f,0};c.root.max_seq=DB_CONTEXT;c.root.eos_token=-1;c.root.sched_mode=dps::kSchedStatic;c.root.attn_scale=0.08838834764831844f;
  c.root.sync=(unsigned *)(scratch+0x16000);
  c.root.k_cache=(half *)(scratch+POOL);c.root.v_cache=c.root.k_cache+(size_t)NL*q[3]*NKV*HD;
  for(int i=0;i<DB_SLOTS;i++)c.m[i]={};
  c.stop=0;q[1]=0;q[5]=1;q[6]=0;*(unsigned long long *)(q+16)=db::clock();
#if DB_PROFILE
  *(unsigned long long *)(q+20)=*(unsigned long long *)(q+22)=0;
#endif
 }
 for(unsigned i=tid;i<C_NUM*CSTRIDE;i+=width)((unsigned *)(scratch+0x16000))[i]=0;
 barrier(bar);
 for(;;){
  if(!tid){
   int active=0;c.root.work_count=0;c.root.work_params=params;c.root.work_serial=0;
   for(unsigned i=0;i<q[2];i++){
    auto *d=q+DB_HEADER+i*DB_DESC;auto &m=c.m[i];
    unsigned state=acquire(d+DB_STATE);m.admitted=0;
    if(state==DB_NEW&&!m.active){
     m={1,0,0,(int)d[DB_INPUTS],(int)d[DB_BUDGET],0,0,1};
     Params b=c.root;b.tokens=(int *)(d+DB_TOKENS);b.output_log=(int *)(d+DB_IDS);
     b.prefill_params=nullptr;b.prefill_count=0;b.work_count=0;b.work_params=nullptr;
     b.prefill_ready=ready+i*NKV*CSTRIDE;
#if DB_PAGED
     b.block_table=DB_DEVICE_TABLE?(const int *)(scratch+PAGE_TABLE+i*DB_CONTEXT*4):(const int *)(d+DB_PAGES);b.pool_pages=q[3];
#else
     b.block_table=nullptr;b.k_cache+=(size_t)i*NL*DB_CONTEXT*NKV*HD;b.v_cache+=(size_t)i*NL*DB_CONTEXT*NKV*HD;
#endif
     bases[i]=bind(b,scratch+DECODE_WS+i*L.base_bytes);publish(d+DB_STATE,DB_RUNNING);
    }
    if(m.active&&(acquire(d+DB_CANCEL)||acquire(q))){m.active=0;publish(d+DB_STATE,DB_CANCELLED);}
    if(m.active){
     active++;m.chunk=min(DB_CHUNK,m.inputs-m.progress);m.begin=c.root.work_count;
     c.root.work_count+=m.chunk;
    }else m.chunk=0;
   }
   c.stop=acquire(q)||(!active&&q[4]);q[5]=2;
  }
  barrier(bar);if(c.stop)break;
#if DB_PAGED && DB_DEVICE_TABLE
  for(unsigned t=tid;t<q[2]*DB_CONTEXT;t+=width){unsigned seq=t/DB_CONTEXT,index=t%DB_CONTEXT;
   if(c.m[seq].admitted&&c.m[seq].active&&index<(unsigned)(c.m[seq].inputs+c.m[seq].budget))
    ((int *)(scratch+PAGE_TABLE))[t]=q[DB_HEADER+seq*DB_DESC+DB_PAGES+index];
  }
#endif
  for(unsigned t=tid;t<(unsigned)c.root.work_count;t+=width){
   int seq=0;for(;seq<(int)q[2];seq++)if(c.m[seq].chunk&&t>=(unsigned)c.m[seq].begin&&t<(unsigned)(c.m[seq].begin+c.m[seq].chunk))break;
   const auto &m=c.m[seq];int pos=t-m.begin;
   Params p=bind(bases[seq],scratch+PREFILL_WS+(size_t)t*L.base_bytes);
   p.tokens+=m.progress+pos;p.start_pos=m.progress+pos;p.n_pre=0;p.prefill_count=m.chunk;
   p.total_tiles=T_STEP+((pos==m.chunk-1&&m.progress+m.chunk==m.inputs)?T_LM:0);
   params[t]=p;
  }
  for(unsigned t=tid;t<(unsigned)c.root.work_count*C_NUM*CSTRIDE;t+=width){
   unsigned slot=t/(C_NUM*CSTRIDE),idx=t%(C_NUM*CSTRIDE);
   ((unsigned *)(scratch+PREFILL_WS+(size_t)slot*L.base_bytes))[idx]=0;
  }
  for(unsigned t=tid;t<DB_SLOTS*NKV*CSTRIDE;t+=width)ready[t]=0;
  barrier(bar);
#if DB_PROFILE
  if(!tid)*(unsigned long long *)(q+26)=db::clock();barrier(bar);
#endif
  if(c.root.work_count)qwen_dps_worker<QWEN_DPS_FP16,true>(c.root);
  barrier(bar);
#if DB_PROFILE
  if(!tid)*(unsigned long long *)(q+20)+=db::clock()-*(unsigned long long *)(q+26);
#endif
  if(!tid){
   for(unsigned i=0;i<q[2];i++){
    auto &m=c.m[i];if(!m.active||!m.chunk)continue;
    m.progress+=m.chunk;auto *d=q+DB_HEADER+i*DB_DESC;
    publish(d+DB_PROGRESS,m.progress);
    if(m.progress==m.inputs){m.generated=1;publish(d+DB_PRODUCED,1);}
   }
   c.root.work_count=0;c.root.work_serial=q[7];q[5]=3;
   for(unsigned i=0;i<q[2];i++){
    auto &m=c.m[i];if(!m.active||m.progress!=m.inputs)continue;
    auto *d=q+DB_HEADER+i*DB_DESC;
    if(m.generated==m.budget){m.active=0;publish(d+DB_STATE,DB_DONE);continue;}
    int j=c.root.work_count++;Params p=bases[i];p.tokens+=m.inputs+m.generated-1;p.output_log+=m.generated;
    p.start_pos=m.inputs+m.generated-1;p.n_pre=0;p.prefill_count=0;p.total_tiles=T_STEP+T_LM;
    params[j]=p;c.decode_ids[j]=i;
   }
  }
  barrier(bar);
  for(unsigned t=tid;t<(unsigned)c.root.work_count*C_NUM*CSTRIDE;t+=width){unsigned seq=t/(C_NUM*CSTRIDE),idx=t%(C_NUM*CSTRIDE);params[seq].sync[idx]=0;}
  barrier(bar);
#if DB_PROFILE
  if(!tid)*(unsigned long long *)(q+26)=db::clock();barrier(bar);
#endif
  if(c.root.work_count)qwen_dps_worker<QWEN_DPS_FP16,false>(c.root);
  barrier(bar);
#if DB_PROFILE
  if(!tid)*(unsigned long long *)(q+22)+=db::clock()-*(unsigned long long *)(q+26);
#endif
  if(!tid){
   for(int j=0;j<c.root.work_count;j++){
    int i=c.decode_ids[j];auto &m=c.m[i];m.generated++;auto *d=q+DB_HEADER+i*DB_DESC;
    publish(d+DB_PRODUCED,m.generated);
    if(m.generated==m.budget){m.active=0;publish(d+DB_STATE,DB_DONE);}
   }
   q[6]++;
  }
  barrier(bar);
 }
 barrier(bar);
 if(!tid){*(unsigned long long *)(q+18)=db::clock();publish(q+1,1);q[5]=4;}
}
