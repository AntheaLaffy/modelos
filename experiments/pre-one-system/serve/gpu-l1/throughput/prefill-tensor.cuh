// SPDX-License-Identifier: MIT
// Four warp K slices of a 16x16 TF32 GEMM. Three activation components retain
// FP32 input precision; greedy equality gates the different accumulation order.
D void pf_matvec_tensor(q_state *s,unsigned n,unsigned outoff,const qu16 *w,unsigned inoff,unsigned rows,unsigned cols){
 namespace wm=nvcuda::wmma;
 __shared__ __align__(32) float at[8][128],bh[8][128],bl[8][128],br[8][128],ct[8][256];
 unsigned warp=threadIdx.x/32,l=threadIdx.x&31,group=warp/4,part=warp%4,tiles=(n+15)/16,outputs=(rows/16)*tiles;
 for(unsigned job=blockIdx.x;job<(outputs+1)/2;job+=gridDim.x){
  unsigned output=job*2+group,row=output/tiles*16,tile=output%tiles*16;
  if(output<outputs){
   wm::fragment<wm::matrix_a,16,16,8,wm::precision::tf32,wm::row_major> af;
   wm::fragment<wm::matrix_b,16,16,8,wm::precision::tf32,wm::col_major> hf,lf,rf;
   wm::fragment<wm::accumulator,16,16,8,float> acc;wm::fill_fragment(acc,0.0f);
   for(unsigned k=part*(cols/4);k<(part+1)*(cols/4);k+=8){
    for(unsigned i=l;i<128;i+=32){at[warp][i]=bf(w[(qu64)(row+i/8)*cols+k+i%8]);unsigned t=tile+i/8;float x=t<n?*(float *)((qu8 *)pf_state(s,t)+inoff+4*(k+i%8)):0;float hi=wm::__float_to_tf32(x),residual=x-hi,lo=wm::__float_to_tf32(residual);bh[warp][i]=hi;bl[warp][i]=lo;br[warp][i]=wm::__float_to_tf32(residual-lo);}
    __syncwarp();wm::load_matrix_sync(af,at[warp],8);wm::load_matrix_sync(hf,bh[warp],8);wm::load_matrix_sync(lf,bl[warp],8);wm::load_matrix_sync(rf,br[warp],8);wm::mma_sync(acc,af,hf,acc);wm::mma_sync(acc,af,lf,acc);wm::mma_sync(acc,af,rf,acc);__syncwarp();
   }
   wm::store_matrix_sync(ct[warp],acc,16,wm::mem_row_major);
  }
  __syncthreads();
  for(unsigned i=threadIdx.x;i<512;i+=blockDim.x){unsigned g=i/256,j=i%256,o=job*2+g,r=o/tiles*16+j/16,t=o%tiles*16+j%16;
   if(o<outputs&&t<n){float x=((ct[g*4][j]+ct[g*4+1][j])+ct[g*4+2][j])+ct[g*4+3][j];*(float *)((qu8 *)pf_state(s,t)+outoff+r*4)=x;}
  }__syncthreads();
 }sync();
}
