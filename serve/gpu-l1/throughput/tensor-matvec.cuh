// SPDX-License-Identifier: MIT
// BF16 checkpoint weights are exactly representable in TF32. Activations use
// TF32 high+residual products, FP32 accumulation, and an explicit split-K sum.
// This changes intermediate rounding; every proposed variant must pass tokens.
D void matvec_rows(float *out,const qu16 *w,const float *x,int rows,int cols){
 if(rows>=16384){for(unsigned r=lane()/32;r<(unsigned)rows;r+=gridDim.x*blockDim.x/32){float v=dotbf(w+(qu64)r*cols,x,cols);if(!(threadIdx.x&31))out[r]=v;}return;}
 namespace wm=nvcuda::wmma;
 __shared__ __align__(32) float a_tile[8][128],b_hi[8][128],b_lo[8][128],c_tile[8][256];
 unsigned warp=threadIdx.x/32,l=threadIdx.x%32;const unsigned split=32;
 float *partial=(float *)((qu8 *)grid_queue+(0x3d00000-0x3b10000));
 for(unsigned task=lane()/32;task<(unsigned)(rows/16)*split;task+=gridDim.x*blockDim.x/32){
  unsigned row=(task/split)*16,kbegin=(task%split)*(cols/split);
  wm::fragment<wm::matrix_a,16,16,8,wm::precision::tf32,wm::row_major> af;
  wm::fragment<wm::matrix_b,16,16,8,wm::precision::tf32,wm::col_major> bh,bl;
  wm::fragment<wm::accumulator,16,16,8,float> acc;wm::fill_fragment(acc,0.0f);
  for(unsigned k=kbegin;k<kbegin+(unsigned)cols/split;k+=8){
   for(unsigned i=l;i<128;i+=32){a_tile[warp][i]=bf(w[(qu64)(row+i/8)*cols+k+i%8]);float v=x[k+i%8],hi=wm::__float_to_tf32(v);b_hi[warp][i]=hi;b_lo[warp][i]=wm::__float_to_tf32(v-hi);}
   __syncwarp();wm::load_matrix_sync(af,a_tile[warp],8);wm::load_matrix_sync(bh,b_hi[warp],8);wm::load_matrix_sync(bl,b_lo[warp],8);
   wm::mma_sync(acc,af,bh,acc);wm::mma_sync(acc,af,bl,acc);__syncwarp();
  }
  wm::store_matrix_sync(c_tile[warp],acc,16,wm::mem_row_major);__syncwarp();
  if(l<16)partial[(row+l)*split+task%split]=c_tile[warp][l*16];__syncwarp();
 }
 sync();for(unsigned row=lane();row<(unsigned)rows;row+=gridDim.x*blockDim.x){float sum=0;for(unsigned k=0;k<split;k++)sum+=partial[row*split+k];out[row]=sum;}sync();
}
