// SPDX-License-Identifier: MIT
// Cold model transfer: pinned RM system-memory staging -> VRAM, ordinary nvcc.
extern "C" __global__ void modelos_upload(PARAMS){
 unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
 if(!tid){qu64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(qu64 *)(q+12)=t;}
 const uint4 *src=(const uint4 *)state;uint4 *dst=(uint4 *)(const_cast<qu8 *>(weights)+q[2]);
 for(unsigned i=tid;i<q[3]/16;i+=gridDim.x*blockDim.x)dst[i]=src[i];
 __syncthreads();
 if(!threadIdx.x){unsigned prior;unsigned *done=(unsigned *)(const_cast<qu8 *>(weights)+q[6]);asm volatile("atom.add.acq_rel.gpu.u32 %0,[%1],1;":"=r"(prior):"l"(done):"memory");
  if(prior==gridDim.x-1){atomicExch(done,0);qu64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(qu64 *)(q+14)=t;q[5]=0;}
 }
}
