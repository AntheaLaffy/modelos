// SPDX-License-Identifier: MIT
// Requests share only weights and temporary batch tiles. KV remains per arena.
D void batch_decode(PARAMS){
 struct q_model model={weights,(const q_header *)weights};unsigned n=q[7];
 __shared__ unsigned request_meta[16];
 if(threadIdx.x<16)request_meta[threadIdx.x]=q[2048+threadIdx.x];__syncthreads();
 if(!lane()){qu64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(qu64 *)(q+12)=t;}
 for(unsigned i=lane();i<n*Q_DIM;i+=gridDim.x*blockDim.x){unsigned t=i/Q_DIM,j=i%Q_DIM;pf_state(state,t)->x[j]=bf(weight(&model,model.h->embedding)[(qu64)request_meta[t*4]*Q_DIM+j]);}sync();
 for(unsigned layer=0;layer<Q_LAYERS;layer++)pf_layer(&model,state,n,layer,0,request_meta);
 pf_norm(state,n,weight(&model,model.h->norm));
 pf_matvec(state,n,0xffffffffU,weight(&model,model.h->embedding),offsetof(q_state,xn),Q_VOCAB,Q_DIM);
 __shared__ float warp_best[8];__shared__ unsigned warp_index[8];
 float *partial=(float *)((qu8 *)state+0x1d300000);unsigned *indices=(unsigned *)(partial+4*256);
 for(unsigned t=0;t<n;t++){
  float best=-3.402823466e38f;unsigned index=0xffffffffU;
  for(unsigned i=lane();i<Q_VOCAB;i+=gridDim.x*blockDim.x){float v=logits[t*Q_VOCAB+i];if(v>best){best=v;index=i;}}
  for(unsigned d=16;d;d/=2){float b=__shfl_down_sync(0xffffffff,best,d);unsigned j=__shfl_down_sync(0xffffffff,index,d);if(b>best||(b==best&&j<index)){best=b;index=j;}}
  if(!(threadIdx.x&31)){warp_best[threadIdx.x/32]=best;warp_index[threadIdx.x/32]=index;}__syncthreads();
  if(!threadIdx.x){best=warp_best[0];index=warp_index[0];for(unsigned w=1;w<8;w++)if(warp_best[w]>best||(warp_best[w]==best&&warp_index[w]<index)){best=warp_best[w];index=warp_index[w];}partial[t*256+blockIdx.x]=best;indices[t*256+blockIdx.x]=index;}__syncthreads();
 }sync();
 if(!lane()){
  for(unsigned t=0;t<n;t++){float best=partial[t*256];unsigned index=indices[t*256];for(unsigned b=1;b<gridDim.x;b++)if(partial[t*256+b]>best||(partial[t*256+b]==best&&indices[t*256+b]<index)){best=partial[t*256+b];index=indices[t*256+b];}q[64+t]=index;q[68+t]=request_meta[t*4+3];}
  q[5]=0;qu64 timer;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(timer));*(qu64 *)(q+14)=timer;
 }sync();
}
