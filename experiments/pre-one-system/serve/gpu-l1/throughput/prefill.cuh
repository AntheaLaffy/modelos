// SPDX-License-Identifier: MIT
// Chunked 16-token prefill: TF32 high+residual GEMMs, FP32 accumulation.
// One q_state scratch view per token; the request's full KV stays in its arena.
D q_state *pf_state(q_state *s,unsigned t){return (q_state *)((qu8 *)s+0x1f000000+t*0x20000);}
D void pf_norm(q_state *s,unsigned n,const qu16 *gamma){
 for(unsigned t=lane()/32;t<n;t+=gridDim.x*blockDim.x/32){q_state *v=pf_state(s,t);rms_warp(v->xn,v->x,gamma,Q_DIM);}sync();
}
D void pf_matvec(q_state *s,unsigned n,unsigned outoff,const qu16 *w,unsigned inoff,unsigned rows,unsigned cols){
 namespace wm=nvcuda::wmma;
 __shared__ __align__(32) float at[8][128],bh[8][128],bl[8][128],ct[8][256];
 const unsigned splits=16;unsigned warp=threadIdx.x/32,l=threadIdx.x&31;
 float *partial=(float *)((qu8 *)s+0x1f400000);
 for(unsigned task=lane()/32;task<(rows/16)*splits;task+=gridDim.x*blockDim.x/32){
  unsigned row=task/splits*16,k0=task%splits*(cols/splits);
  wm::fragment<wm::matrix_a,16,16,8,wm::precision::tf32,wm::row_major> af;
  wm::fragment<wm::matrix_b,16,16,8,wm::precision::tf32,wm::col_major> hf,lf;
  wm::fragment<wm::accumulator,16,16,8,float> acc;wm::fill_fragment(acc,0.0f);
  for(unsigned k=k0;k<k0+cols/splits;k+=8){
   for(unsigned i=l;i<128;i+=32){at[warp][i]=bf(w[(qu64)(row+i/8)*cols+k+i%8]);unsigned token=i/8;float x=token<n?*(float *)((qu8 *)pf_state(s,token)+inoff+4*(k+i%8)):0;float hi=wm::__float_to_tf32(x);bh[warp][i]=hi;bl[warp][i]=wm::__float_to_tf32(x-hi);}
   __syncwarp();wm::load_matrix_sync(af,at[warp],8);wm::load_matrix_sync(hf,bh[warp],8);wm::load_matrix_sync(lf,bl[warp],8);wm::mma_sync(acc,af,hf,acc);wm::mma_sync(acc,af,lf,acc);__syncwarp();
  }
  wm::store_matrix_sync(ct[warp],acc,16,wm::mem_row_major);__syncwarp();
  for(unsigned i=l;i<256;i+=32)if(i%16<n)partial[((row+i/16)*16+i%16)*splits+task%splits]=ct[warp][i];__syncwarp();
 }
 sync();for(unsigned i=lane();i<rows*n;i+=gridDim.x*blockDim.x){unsigned row=i/n,t=i%n;float x=0;for(unsigned k=0;k<splits;k++)x+=partial[(row*16+t)*splits+k];*(float *)((qu8 *)pf_state(s,t)+outoff+row*4)=x;}sync();
}
#define PF_MM(out,w,in,rows,cols) pf_matvec(state,n,offsetof(q_state,out),weight(&model,w),offsetof(q_state,in),rows,cols)
D void pf_layer(const q_model *m,q_state *state,unsigned n,unsigned index,unsigned base){
 const struct q_layer *l=&m->h->layer[index];q_model model=*m;
 float *keys=state->kv+(qu64)index*Q_MAX_SEQ*Q_KVDIM,*values=state->kv+(qu64)(Q_LAYERS+index)*Q_MAX_SEQ*Q_KVDIM;
 pf_norm(state,n,weight(m,l->ln1));
 PF_MM(q,l->wq,xn,Q_QDIM,Q_DIM);PF_MM(k,l->wk,xn,Q_KVDIM,Q_DIM);PF_MM(v,l->wv,xn,Q_KVDIM,Q_DIM);
 for(unsigned g=lane()/32;g<n*(Q_HEADS+Q_KV_HEADS);g+=gridDim.x*blockDim.x/32){unsigned t=g/(Q_HEADS+Q_KV_HEADS),h=g%(Q_HEADS+Q_KV_HEADS);q_state *v=pf_state(state,t);if(h<Q_HEADS)rms_warp(v->q+h*Q_HD,v->q+h*Q_HD,weight(m,l->qn),Q_HD);else rms_warp(v->k+(h-Q_HEADS)*Q_HD,v->k+(h-Q_HEADS)*Q_HD,weight(m,l->kn),Q_HD);}sync();
 for(unsigned i=lane();i<n*(Q_HEADS+Q_KV_HEADS)*(Q_HD/2);i+=gridDim.x*blockDim.x){unsigned j=i%(Q_HD/2),h=i/(Q_HD/2)%(Q_HEADS+Q_KV_HEADS),t=i/((Q_HD/2)*(Q_HEADS+Q_KV_HEADS));q_state *v=pf_state(state,t);float *p=h<Q_HEADS?v->q+h*Q_HD:v->k+(h-Q_HEADS)*Q_HD;float co=((float *)(m->base+m->h->rope_cos))[(base+t)*(Q_HD/2)+j],si=((float *)(m->base+m->h->rope_sin))[(base+t)*(Q_HD/2)+j],a=p[j],b=p[j+Q_HD/2];p[j]=a*co-b*si;p[j+Q_HD/2]=b*co+a*si;}sync();
 for(unsigned i=lane();i<n*Q_KVDIM;i+=gridDim.x*blockDim.x){unsigned t=i/Q_KVDIM,j=i%Q_KVDIM;q_state *v=pf_state(state,t);keys[(base+t)*Q_KVDIM+j]=v->k[j];values[(base+t)*Q_KVDIM+j]=v->v[j];}sync();
 __shared__ float maximum,denominator;
 for(unsigned unit=blockIdx.x;unit<n*Q_HEADS;unit+=gridDim.x){unsigned t=unit/Q_HEADS,h=unit%Q_HEADS,pos=base+t,kh=h/(Q_HEADS/Q_KV_HEADS),tid=threadIdx.x;q_state *v=pf_state(state,t);float *scores=(float *)((qu8 *)state+0x1d200000)+unit*Q_MAX_SEQ;
  for(unsigned p=tid;p<=pos;p+=blockDim.x)scores[p]=dotf(v->q+h*Q_HD,keys+p*Q_KVDIM+kh*Q_HD,Q_HD)*0.08838834764831844f;__syncthreads();
  if(!tid){float x=-3.402823466e38f;for(unsigned p=0;p<=pos;p++)if(scores[p]>x)x=scores[p];maximum=x;}__syncthreads();
  for(unsigned p=tid;p<=pos;p+=blockDim.x)scores[p]=exp32(scores[p]-maximum);__syncthreads();
  if(!tid){float x=0;for(unsigned p=0;p<=pos;p++)x+=scores[p];denominator=x;}__syncthreads();
  for(unsigned j=tid;j<Q_HD;j+=blockDim.x){float x=0;for(unsigned p=0;p<=pos;p++)x+=(scores[p]/denominator)*values[p*Q_KVDIM+kh*Q_HD+j];v->att[h*Q_HD+j]=x;}__syncthreads();
 }sync();
 PF_MM(proj,l->wo,att,Q_DIM,Q_QDIM);
 for(unsigned i=lane();i<n*Q_DIM;i+=gridDim.x*blockDim.x){q_state *v=pf_state(state,i/Q_DIM);unsigned j=i%Q_DIM;v->x[j]+=v->proj[j];}sync();pf_norm(state,n,weight(m,l->ln2));
 PF_MM(gate,l->wg,xn,Q_FF,Q_DIM);PF_MM(up,l->wu,xn,Q_FF,Q_DIM);
 for(unsigned i=lane();i<n*Q_FF;i+=gridDim.x*blockDim.x){q_state *v=pf_state(state,i/Q_FF);unsigned j=i%Q_FF;v->gate[j]=(v->gate[j]/(1.0f+exp32(-v->gate[j])))*v->up[j];}sync();
 PF_MM(proj,l->wd,gate,Q_DIM,Q_FF);
 for(unsigned i=lane();i<n*Q_DIM;i+=gridDim.x*blockDim.x){q_state *v=pf_state(state,i/Q_DIM);unsigned j=i%Q_DIM;v->x[j]+=v->proj[j];}sync();
}
#undef PF_MM
