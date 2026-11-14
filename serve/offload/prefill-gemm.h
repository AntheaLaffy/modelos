/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_PREFILL_GEMM_H
#define MODELOS_PREFILL_GEMM_H
/* The captured parallel producer/reducer ABI is functional, but its affected
 * serving scene did not establish a gain. Normal dispatch uses the original
 * direct CUTLASS path; retain the captured path for explicit diagnostics. */
#ifndef MOS_PREFILL_PARALLEL_DISPATCH
#define MOS_PREFILL_PARALLEL_DISPATCH 0
#endif
/* HOST ABI for existing captured cuBLAS modules, not GPU code. Matrix M is
 * tokens, N weight rows. Initial choices are the captured common projections;
 * other shapes keep the generic existing dispatcher. */
struct prefill_parallel_shape {u32 parts,tile_k,delta,a_steps,b_steps,shared;};
static inline bool prefill_parallel_shape(bool bf16,u32 m,u32 n,u32 k,struct prefill_parallel_shape *s)
{
 /* The retained choices cover three64-row token tiles. Larger multi-client
  * chunks retain their generic dispatch until their library choice is known. */
 if((m+63)/64!=3)return false;
 if(bf16&&n==320&&k==10240)*s=(struct prefill_parallel_shape){11,32,16,16,16,81920};
 else if(n==512&&k==2560)*s=(struct prefill_parallel_shape){7,64,8,24,24,98304};
 else if(!bf16&&n==640&&k==2560)*s=(struct prefill_parallel_shape){5,32,16,16,16,81920};
 else return false;
 return true;
}
static inline void prefill_gemm_u32(u8 *p,u32 at,u32 value){memcpy(p+at,&value,4);}
static inline void prefill_gemm_u64(u8 *p,u32 at,u64 value){memcpy(p+at,&value,8);}
static inline void prefill_gemm_i64(u8 *p,u32 at,s64 value){memcpy(p+at,&value,8);}
static inline void prefill_parallel_params(u8 *p,const struct prefill_parallel_shape *s,
 u32 m,u32 n,u32 k,u32 ldx,u32 ldy,u64 x,u64 w,u64 y,u64 partial)
{
 static const s64 epilogue[8]={4,8,-4,-4,32,128,256,64};
 u32 tm=(m+63)/64,tn=(n+63)/64,log=tn>=6?3:tn>=3?2:tn>=2?1:0;
 u32 ks=((k+s->parts-1)/s->parts+s->tile_k-1)/s->tile_k*s->tile_k;
 memset(p,0,360);
 prefill_gemm_u32(p,0,m);prefill_gemm_u32(p,4,n);prefill_gemm_u32(p,8,k);
 prefill_gemm_u32(p,12,tm);prefill_gemm_u32(p,16,tn);prefill_gemm_u32(p,20,(k+ks-1)/ks);
 prefill_gemm_u32(p,24,log);prefill_gemm_u32(p,28,1); /* kGemmSplitKParallel */
 prefill_gemm_u32(p,32,s->parts);prefill_gemm_u32(p,36,ks);prefill_gemm_u64(p,40,(u64)m*n);
 prefill_gemm_i64(p,56,ldx);prefill_gemm_i64(p,64,(s64)s->delta*ldx);
 prefill_gemm_i64(p,72,2*s->tile_k-(s64)s->a_steps*ldx);prefill_gemm_i64(p,80,2*s->tile_k);
 prefill_gemm_i64(p,88,k);prefill_gemm_i64(p,96,(s64)s->delta*k);
 prefill_gemm_i64(p,104,2*s->tile_k-(s64)s->b_steps*k);prefill_gemm_i64(p,112,2*s->tile_k);
 for(u32 i=0;i<8;i++){
  prefill_gemm_i64(p,120+8*i,epilogue[i]*ldy);
  prefill_gemm_i64(p,184+8*i,epilogue[i]*n); /* packed independent partials */
 }
 prefill_gemm_u32(p,248,0x3f800000);prefill_gemm_u32(p,256,0xffffffff); /* alpha1, beta0 */
 prefill_gemm_u64(p,280,x);prefill_gemm_u64(p,288,w);prefill_gemm_u64(p,296,y);prefill_gemm_u64(p,304,partial);
}
/* Existing cublasLt::splitKreduce_kernel<32,16,...>,224-byte argument block.
 * Scalar coefficients are both by value and at valid mapped device pointers;
 * do not copy the capture's CPU-stack pointer values into a GPU ABI. */
static inline void prefill_reduce_params(u8 *p,u32 m,u32 n,u32 ldy,u32 parts,bool accumulate,
 u64 partial,u64 y,u64 coefficients)
{
 u32 fields[15]={0x3f800000,accumulate?0x3f800000:0,n,m,n,ldy,ldy,ldy,1,m*n,parts,0,0,0,1};
 memset(p,0,224);memcpy(p,fields,sizeof(fields));
 prefill_gemm_u64(p,64,partial);
 prefill_gemm_u64(p,72,y);prefill_gemm_u64(p,80,y);prefill_gemm_u64(p,88,y);
 prefill_gemm_u64(p,96,coefficients);prefill_gemm_u64(p,104,coefficients+4);
}
#endif
