// SPDX-License-Identifier: MIT
// Typed four-pointer bridge; upstream model/head arithmetic is unchanged.
#define PARAMS unsigned *q,const unsigned char *weights,unsigned char *state,float *unused_logits
__device__ unsigned *alpin_control(unsigned char *s){return (unsigned *)(s+0x1d100000);}
__device__ float *alpin_vector(unsigned char *s,unsigned offset){return (float *)(s+0x1c000000+offset);}
extern "C" __global__ void alpin_relayout(PARAMS){
 unsigned linear=blockIdx.x*blockDim.x+threadIdx.x;auto ctrl=alpin_control(state);
 if(!linear){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(unsigned long long *)(q+12)=t;*(unsigned long long *)(q+40)=t;}
 if(!linear){q[52]=0;q[53]=0;}
 if(!ctrl[16]){
  unsigned initial=threadIdx.x==0?atomicAdd(ctrl+1,0):0;
  alpin::AtomicGridSync grid{ctrl,ctrl+1,gridDim.x,initial};
  unsigned count=q[3];float *tmp=(float *)(state+0x1c400000);float *src=(float *)(state+offsetof(q_state,kv));
  // Low-to-high planes shift the old KV prefix left; no future source plane
  // is overwritten. A temporary plane handles each in-place head transpose.
  for(unsigned plane=0;plane<56;plane++){
   for(unsigned i=linear;i<count*1024;i+=gridDim.x*blockDim.x)tmp[i]=src[(unsigned long long)plane*2048*1024+i];
   grid.sync();
   float *dst=(float *)state+(unsigned long long)plane*2048*1024;
   for(unsigned i=linear;i<count*1024;i+=gridDim.x*blockDim.x){unsigned t=i/1024,h=i%1024/128,j=i%128;dst[(h*2048+t)*128+j]=tmp[i];}
   grid.sync();
  }
  if(!linear){ctrl[16]=1;q[52]=56*q[3]*1024*4;q[53]=1;}
 }
 if(!linear){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(unsigned long long *)(q+42)=t;}
}
extern "C" __global__ __launch_bounds__(LDG_BLOCK_SIZE,1) void alpin_layers(PARAMS){
 auto header=(const q_header *)weights;auto table=(alpin::LDGLayerWeights *)(state+0x1c000000);auto ctrl=alpin_control(state);
 unsigned linear=blockIdx.x*blockDim.x+threadIdx.x,position=q[3];
 if(!linear){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(unsigned long long *)(q+44)=t;ctrl[4]=0;}
 if(linear<28){auto &w=header->layer[linear];auto at=[&](unsigned long long o){return (const __nv_bfloat16 *)(weights+o);};table[linear]={at(w.ln1),at(w.wq),at(w.wk),at(w.wv),at(w.qn),at(w.kn),at(w.wo),at(w.ln2),at(w.wg),at(w.wu),at(w.wd)};}
 float *cosine=(float *)(state+0x1c100000),*sine=(float *)(state+0x1c200000);
 if(linear<128){unsigned c=linear%64;cosine[position*128+linear]=((const float *)(weights+header->rope_cos))[position*64+c];sine[position*128+linear]=((const float *)(weights+header->rope_sin))[position*64+c];}
 // The upstream initial grid barrier publishes table/RoPE writes.
 alpin::ldg_decode_kernel_direct((const __nv_bfloat16 *)(weights+header->embedding),table,(const __nv_bfloat16 *)(weights+header->norm),cosine,sine,(float *)state,(float *)(state+0xe000000),
  alpin_vector(state,0x1000),alpin_vector(state,0x2000),alpin_vector(state,0x3000),alpin_vector(state,0x4000),alpin_vector(state,0x6000),alpin_vector(state,0x7000),alpin_vector(state,0x8000),alpin_vector(state,0xa000),alpin_vector(state,0xd000),
  ctrl,ctrl+1,ctrl+2,ctrl+3,28,position,q[2],2048,0.08838834764831844f);
 __syncthreads();if(!linear){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(unsigned long long *)(q+46)=t;}
}
extern "C" __global__ void alpin_head(PARAMS){
 auto header=(const q_header *)weights;unsigned linear=blockIdx.x*blockDim.x+threadIdx.x;
 if(!linear){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(unsigned long long *)(q+48)=t;}
 alpin::ldg_lm_head_fused(alpin_vector(state,0xd000),(const __nv_bfloat16 *)(weights+header->embedding),alpin_vector(state,0x10000),(int *)alpin_vector(state,0x14000),(int *)(q+4),alpin_control(state)+4,LDG_LM_NUM_BLOCKS);
 __syncthreads();if(!linear){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(unsigned long long *)(q+50)=t;*(unsigned long long *)(q+14)=t;q[5]=0;}
}
