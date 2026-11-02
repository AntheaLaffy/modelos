// SPDX-License-Identifier: MIT
// BF16 weights are exact; three BF16 activation components approximate FP32.
// Different MMA accumulation order is accepted only after all token gates.
D void pf_matvec_tensor(q_state *s,unsigned n,unsigned outoff,const qu16 *w,unsigned inoff,unsigned rows,unsigned cols){
 namespace wm=nvcuda::wmma;
 __shared__ __align__(32) __nv_bfloat16 at[8][256],bh[8][256],bl[8][256],br[8][256];
 __shared__ __align__(32) float ct[8][256];
 unsigned warp=threadIdx.x/32,l=threadIdx.x&31,group=warp/4,part=warp%4,tiles=(n+15)/16,outputs=(rows/16)*tiles;
 for(unsigned job=blockIdx.x;job<(outputs+1)/2;job+=gridDim.x){
  unsigned output=job*2+group,row=output/tiles*16,tile=output%tiles*16;
  if(output<outputs){
   wm::fragment<wm::matrix_a,16,16,16,__nv_bfloat16,wm::row_major> af;
   wm::fragment<wm::matrix_b,16,16,16,__nv_bfloat16,wm::col_major> hf,lf,rf;
   wm::fragment<wm::accumulator,16,16,16,float> acc;wm::fill_fragment(acc,0.0f);
   for(unsigned k=part*(cols/4);k<(part+1)*(cols/4);k+=16){
    for(unsigned i=l;i<256;i+=32){
     at[warp][i]=__ushort_as_bfloat16(w[(qu64)(row+i/16)*cols+k+i%16]);
     unsigned t=tile+i/16;float x=t<n?*(float *)((qu8 *)pf_state(s,t)+inoff+4*(k+i%16)):0;
     __nv_bfloat16 hi=__float2bfloat16_rn(x);float residual=x-__bfloat162float(hi);__nv_bfloat16 lo=__float2bfloat16_rn(residual);
     bh[warp][i]=hi;bl[warp][i]=lo;br[warp][i]=__float2bfloat16_rn(residual-__bfloat162float(lo));
    }
    __syncwarp();wm::load_matrix_sync(af,at[warp],16);wm::load_matrix_sync(hf,bh[warp],16);wm::load_matrix_sync(lf,bl[warp],16);wm::load_matrix_sync(rf,br[warp],16);
    wm::mma_sync(acc,af,hf,acc);wm::mma_sync(acc,af,lf,acc);wm::mma_sync(acc,af,rf,acc);__syncwarp();
   }
   wm::store_matrix_sync(ct[warp],acc,16,wm::mem_row_major);
  }
  __syncthreads();
  for(unsigned i=threadIdx.x;i<512;i+=blockDim.x){
   unsigned g=i/256,j=i%256,o=job*2+g,r=o/tiles*16+j/16,t=o%tiles*16+j%16;
   if(o<outputs&&t<n){float x=((ct[g*4][j]+ct[g*4+1][j])+ct[g*4+2][j])+ct[g*4+3][j];*(float *)((qu8 *)pf_state(s,t)+outoff+r*4)=x;}
  }__syncthreads();
 }sync();
}
