// SPDX-License-Identifier: MIT
// SIMD 16-column GEMM. One weight load feeds sixteen FP32 activation columns;
// preserve the old lane-stride-32 FMA and sum8 reduction for every output.
D void pf_matvec(q_state *s,unsigned n,unsigned outoff,const qu16 *w,unsigned inoff,unsigned rows,unsigned cols){
 unsigned l=threadIdx.x&31;
 for(unsigned row=lane()/32;row<rows;row+=gridDim.x*blockDim.x/32){
  float a[16]={0};
  for(unsigned k=0;k<cols;k+=32){float v=bf(w[(qu64)row*cols+k+l]);
   #pragma unroll
   for(unsigned t=0;t<16;t++)if(t<n)a[t]=fma32(v,*(float *)((qu8 *)pf_state(s,t)+inoff+(k+l)*4),a[t]);
  }
  #pragma unroll
  for(unsigned t=0;t<16;t++)if(t<n){float v=(__shfl_sync(0xffffffff,a[t],l&7)+__shfl_sync(0xffffffff,a[t],(l&7)+8))+(__shfl_sync(0xffffffff,a[t],(l&7)+16)+__shfl_sync(0xffffffff,a[t],(l&7)+24));float p[8];
   #pragma unroll
   for(unsigned j=0;j<8;j++)p[j]=__shfl_sync(0xffffffff,v,j);
   if(!l)*(float *)((qu8 *)pf_state(s,t)+outoff+row*4)=sum8(p);
  }
 }
 sync();
}
