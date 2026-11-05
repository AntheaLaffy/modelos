// SPDX-License-Identifier: MIT
// Ordinary WMMA BF16 GEMV, activation hi/lo/remainder, explicit split-K merge.
D void matvec_rows(float *out,const qu16 *w,const float *x,int rows,int cols){
 if(rows>=16384){for(unsigned r=lane()/32;r<(unsigned)rows;r+=gridDim.x*blockDim.x/32){float v=dotbf(w+(qu64)r*cols,x,cols);if(!(threadIdx.x&31))out[r]=v;}return;}
 namespace wm=nvcuda::wmma;
 __shared__ __align__(32) __nv_bfloat16 at[8][256],bh[8][256],bl[8][256],br[8][256];
 __shared__ __align__(32) float ct[8][256];
 unsigned warp=threadIdx.x/32,l=threadIdx.x&31;const unsigned split=DECODE_SPLIT;
 float *partial=(float *)((qu8 *)grid_queue+(0x1f000000-0x1d100000));
 for(unsigned task=lane()/32;task<(unsigned)(rows/16)*split;task+=gridDim.x*blockDim.x/32){
  unsigned row=task/split*16,kbegin=task%split*(cols/split);
  wm::fragment<wm::matrix_a,16,16,16,__nv_bfloat16,wm::row_major> af;
  wm::fragment<wm::matrix_b,16,16,16,__nv_bfloat16,wm::col_major> hf,lf,rf;
  wm::fragment<wm::accumulator,16,16,16,float> acc;wm::fill_fragment(acc,0.0f);
  for(unsigned k=kbegin;k<kbegin+(unsigned)cols/split;k+=16){
   for(unsigned i=l;i<256;i+=32){at[warp][i]=__ushort_as_bfloat16(w[(qu64)(row+i/16)*cols+k+i%16]);float v=x[k+i%16];__nv_bfloat16 hi=__float2bfloat16_rn(v);float residual=v-__bfloat162float(hi);__nv_bfloat16 lo=__float2bfloat16_rn(residual);bh[warp][i]=hi;bl[warp][i]=lo;br[warp][i]=__float2bfloat16_rn(residual-__bfloat162float(lo));}
   __syncwarp();wm::load_matrix_sync(af,at[warp],16);wm::load_matrix_sync(hf,bh[warp],16);wm::load_matrix_sync(lf,bl[warp],16);wm::load_matrix_sync(rf,br[warp],16);
   wm::mma_sync(acc,af,hf,acc);wm::mma_sync(acc,af,lf,acc);wm::mma_sync(acc,af,rf,acc);__syncwarp();
  }
  wm::store_matrix_sync(ct[warp],acc,16,wm::mem_row_major);__syncwarp();
  if(l<16)partial[(row+l)*split+task%split]=ct[warp][l*16];__syncwarp();
 }
 sync();for(unsigned r=lane();r<(unsigned)rows;r+=gridDim.x*blockDim.x){float v=0;for(unsigned k=0;k<split;k++)v+=partial[r*split+k];out[r]=v;}sync();
}
