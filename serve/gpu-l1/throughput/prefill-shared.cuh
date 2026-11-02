// SPDX-License-Identifier: MIT
// Sixteen activation columns x 256 K elements, shared by eight output-row warps.
// A 64-token chunk uses four N tiles in the same layer before advancing layers.
__shared__ __align__(32) float pf_activation_tile[16][256];
D void pf_matvec(q_state *s,unsigned n,unsigned outoff,const qu16 *w,unsigned inoff,unsigned rows,unsigned cols){
 unsigned l=threadIdx.x&31,warp=threadIdx.x/32,groups=(rows+7)/8,tiles=(n+15)/16;
 for(unsigned task=blockIdx.x;task<groups*tiles;task+=gridDim.x){
  unsigned tile=task/groups*16,row=task%groups*8+warp,valid=min(16U,n-tile);float a[16]={0};
  for(unsigned k0=0;k0<cols;k0+=256){
   for(unsigned i=threadIdx.x;i<16*256;i+=blockDim.x){unsigned t=i/256,k=i%256;pf_activation_tile[t][k]=t<valid?*(float *)((qu8 *)pf_state(s,tile+t)+inoff+(k0+k)*4):0;}
   __syncthreads();
   for(unsigned k=0;k<256;k+=32){float v=row<rows?bf(w[(qu64)row*cols+k0+k+l]):0;
    #pragma unroll
    for(unsigned t=0;t<16;t++)if(t<valid)a[t]=fma32(v,pf_activation_tile[t][k+l],a[t]);
   }
   __syncthreads();
  }
  #pragma unroll
  for(unsigned t=0;t<16;t++)if(t<valid){float v=(__shfl_sync(0xffffffff,a[t],l&7)+__shfl_sync(0xffffffff,a[t],(l&7)+8))+(__shfl_sync(0xffffffff,a[t],(l&7)+16)+__shfl_sync(0xffffffff,a[t],(l&7)+24));float p[8];
   #pragma unroll
   for(unsigned j=0;j<8;j++)p[j]=__shfl_sync(0xffffffff,v,j);
   if(!l&&row<rows)*(float *)((qu8 *)pf_state(s,tile+t)+outoff+row*4)=sum8(p);
  }
 }
 sync();
}
