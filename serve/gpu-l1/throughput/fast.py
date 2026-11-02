#!/usr/bin/env python3
"""Ordinary CUDA variants; preserve the golden FP32 reduction and FMA order."""
import argparse,importlib.util,json,os,subprocess,hashlib,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('parallel',ROOT/'serve/gpu-l1/launch/parallel.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
def generate(stage):
 reduced=stage.endswith('-reduce');stage=stage.removesuffix('-reduce')
 header,src=base.generate(ROOT)
 if stage=='baseline':return header,src
 # Parallel QK scores and AV columns retain the scalar reference's eight-lane
 # dot ordering, serial time denominator, and serial-time AV accumulation.
 a=src.index('\tfor (h = lane(); h < Q_HEADS; h += gridDim.x*blockDim.x) {\n\t\tfloat *scores=')
 b=src.index('\n\tmatvec(s->proj',a)
 src=src[:a]+''' for(unsigned head=blockIdx.x;head<Q_HEADS;head+=gridDim.x){
  unsigned tid=threadIdx.x;int kh=head/(Q_HEADS/Q_KV_HEADS);
  float *scores=(float *)((qu8 *)s+0x3b20000)+head*Q_MAX_SEQ;
  for(unsigned t=tid;t<=pos;t+=blockDim.x)scores[t]=dotf(s->q+head*Q_HD,keys+t*Q_KVDIM+kh*Q_HD,Q_HD)*0.08838834764831844f;
  __syncthreads();
  __shared__ float maximum,denominator;
  if(!tid){float m=-3.402823466e38f;for(unsigned t=0;t<=pos;t++)if(scores[t]>m)m=scores[t];maximum=m;}
  __syncthreads();
  for(unsigned t=tid;t<=pos;t+=blockDim.x)scores[t]=exp32(scores[t]-maximum);
  __syncthreads();
  if(!tid){float d=0;for(unsigned t=0;t<=pos;t++)d+=scores[t];denominator=d;}
  __syncthreads();
  for(unsigned j=tid;j<Q_HD;j+=blockDim.x){float value=0;for(unsigned t=0;t<=pos;t++)value+=(scores[t]/denominator)*values[t*Q_KVDIM+kh*Q_HD+j];s->att[head*Q_HD+j]=value;}
 }
'''+src[b:]
 if stage=='attention':return header,src
 a=src.index('D void rms(');b=src.index('/* Range reduction',a)
 src=src[:a]+'''D void rms_warp(float *out,const float *x,const qu16 *gamma,int n){
 unsigned lane=threadIdx.x&31;float part=0;
 if(lane<8)for(int i=lane;i<n;i+=8)part+=x[i]*x[i];
 float p[8];
 #pragma unroll
 for(unsigned j=0;j<8;j++)p[j]=__shfl_sync(0xffffffff,part,j);
 float scale=1.0f/sqrtf(sum8(p)/n+1.0e-6f);
 for(int i=lane;i<n;i+=32)out[i]=(x[i]*scale)*bf(gamma[i]);
}
D void rms(float *out,const float *x,const qu16 *gamma,int n){if(blockIdx.x==0&&threadIdx.x<32)rms_warp(out,x,gamma,n);}

'''+src[b:]
 src=src.replace('if(!lane())rms(', 'rms(')
 src=src.replace('for (h = lane(); h < Q_HEADS; h += gridDim.x*blockDim.x)\n\t\trms(', 'for (h = lane()/32; h < Q_HEADS; h += gridDim.x*blockDim.x/32)\n\t\trms_warp(')
 src=src.replace('for (h = lane(); h < Q_KV_HEADS; h += gridDim.x*blockDim.x)\n\t\trms(', 'for (h = lane()/32; h < Q_KV_HEADS; h += gridDim.x*blockDim.x/32)\n\t\trms_warp(')
 old='''\tif(!lane()){
\tfor (j = 0; j < Q_DIM; j++)
\t\ts->x[j] += s->proj[j];
\trms(s->xn, s->x, weight(m, l->ln2), Q_DIM);
\t}'''
 new=''' for(j=lane();j<Q_DIM;j+=gridDim.x*blockDim.x)s->x[j]+=s->proj[j];
 sync();rms(s->xn,s->x,weight(m,l->ln2),Q_DIM);'''
 assert old in src;src=src.replace(old,new)
 src=src.replace('if(!lane())for (j = 0; j < Q_DIM; j++)','for (j = lane(); j < Q_DIM; j+=gridDim.x*blockDim.x)')
 # q,k,v and gate,up are disjoint outputs of the same input. One barrier pair
 # per fused group; unchanged dot ordering. Their tensors need not be contiguous.
 a=src.index('D void matvec(');b=src.index('D void rms_warp',a)
 src=src[:a]+'''D void matvec_rows(float *out,const qu16 *w,const float *x,int rows,int cols){
 for(unsigned r=lane()/32;r<(unsigned)rows;r+=gridDim.x*blockDim.x/32){float v=dotbf(w+(qu64)r*cols,x,cols);if(!(threadIdx.x&31))out[r]=v;}
}
D void matvec(float *out,const qu16 *w,const float *x,int rows,int cols){sync();matvec_rows(out,w,x,rows,cols);sync();}
'''+src[b:]
 for first,last in [('matvec(s->q,','matvec(s->v,'),('matvec(s->gate,','matvec(s->up,')]:
  a=src.index('\t'+first);b=src.index(';',src.index('\t'+last,a))+1
  group=src[a:b].replace('matvec(','matvec_rows(')
  src=src[:a]+'\tsync();\n'+group+'\n\tsync();'+src[b:]
 if stage in ('barrier','splitk','tensor','prefill','prefill-exact','cg','cg-prefill-exact','tree','tree-prefill-exact','cg64','tree64'):
  src=src.replace('unsigned phase=atomicAdd(grid_queue+81,0);','unsigned phase;asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(phase):"l"(grid_queue+81):"memory");')
  src=src.replace('atomicExch(grid_queue+81,phase+1);','asm volatile("st.release.gpu.global.u32 [%0],%1;"::"l"(grid_queue+81),"r"(phase+1):"memory");')
  src=src.replace('else while(atomicAdd(grid_queue+81,0)==phase){}','else {unsigned observed;do{asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(observed):"l"(grid_queue+81):"memory");}while(observed==phase);}')
 if stage=='splitk':
  a=src.index('D void matvec_rows(');b=src.index('D void matvec(float',a)
  src=src[:a]+'''D void matvec_rows(float *out,const qu16 *w,const float *x,int rows,int cols){
 if(rows>=16384){for(unsigned r=lane()/32;r<(unsigned)rows;r+=gridDim.x*blockDim.x/32){float v=dotbf(w+(qu64)r*cols,x,cols);if(!(threadIdx.x&31))out[r]=v;}return;}
 float *partial=(float *)((qu8 *)grid_queue+(0x3d00000-0x3b10000));
 for(unsigned group=lane()/32;group<(unsigned)rows*4;group+=gridDim.x*blockDim.x/32){unsigned row=group/4,part=group%4;float v=dotbf(w+(qu64)row*cols+part*(cols/4),x+part*(cols/4),cols/4);if(!(threadIdx.x&31))partial[group]=v;}
 sync();for(unsigned row=lane();row<(unsigned)rows;row+=gridDim.x*blockDim.x)out[row]=((partial[row*4]+partial[row*4+1])+partial[row*4+2])+partial[row*4+3];sync();
}
'''+src[b:]
 if stage=='tensor':
  src=src.replace('#include <cuda_runtime.h>','#include <cuda_runtime.h>\n#include <mma.h>')
  a=src.index('D void matvec_rows(');b=src.index('D void matvec(float',a)
  src=src[:a]+(ROOT/'serve/gpu-l1/throughput/tensor-matvec.cuh').read_text()+src[b:]
 if stage in ('prefill','prefill-exact','cg-prefill-exact','tree-prefill-exact','cg64','tree64'):
  src=src.replace('#include <cuda_runtime.h>','#include <cuda_runtime.h>\n#include <mma.h>\n#include <stddef.h>')
  start=src.index(' float best=-3.402823466e38f;unsigned result=0xffffffffU;')
  end=src.index('extern "C" __global__ void qwen_parallel(',start)
  argmax=src[start:end];argmax=argmax[:argmax.rfind(' sync();\n}')]
  body=(ROOT/'serve/gpu-l1/throughput/prefill.cuh').read_text()
  if stage in ('prefill-exact','cg-prefill-exact','tree-prefill-exact','cg64','tree64'):
   pa=body.index('D void pf_matvec(');pb=body.index('#define PF_MM',pa);body=body[:pa]+(ROOT/('serve/gpu-l1/throughput/prefill-shared.cuh' if stage in ('cg64','tree64') else 'serve/gpu-l1/throughput/prefill-exact.cuh')).read_text()+body[pb:]
  body+='\nD void batch_prefill(PARAMS){\n struct q_model model={weights,(const q_header *)weights};unsigned n=q[7],base=q[3];\n if(!lane()){state->capacity=Q_MAX_SEQ;qu64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(qu64 *)(q+12)=t;}\n sync();for(unsigned i=lane();i<n*Q_DIM;i+=gridDim.x*blockDim.x){unsigned t=i/Q_DIM,j=i%Q_DIM;pf_state(state,t)->x[j]=bf(weight(&model,model.h->embedding)[(qu64)q[2048+t]*Q_DIM+j]);}sync();\n for(unsigned layer=0;layer<Q_LAYERS;layer++)pf_layer(&model,state,n,layer,base);\n if(q[8]){q_state *last=pf_state(state,n-1);rms(last->xn,last->x,weight(&model,model.h->norm),Q_DIM);matvec(logits,weight(&model,model.h->embedding),last->xn,Q_VOCAB,Q_DIM);\n'+argmax+'\n }else if(!lane()){q[4]=0;q[5]=0;qu64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(qu64 *)(q+14)=t;unsigned sequence;asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(sequence):"l"(q):"memory");asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(q+1),"r"(sequence):"memory");}sync();\n}\n'
  src=src[:end]+body+src[end:]
  src=src.replace('__syncthreads();one_step(q,weights,state,logits);','__syncthreads();if(q[7])batch_prefill(q,weights,state,logits);else one_step(q,weights,state,logits);')
 if stage.startswith('cg'):
  src=src.replace('#include <cuda_runtime.h>','#include <cuda_runtime.h>\n#define _CG_LIMIT_INCLUDED_DEPENDENCIES\n#include <cooperative_groups.h>')
  a=src.index('D void sync(){');b=src.index('D float bf(',a)
  src=src[:a]+'''D void sync(){
 auto *bar=(volatile cooperative_groups::details::barrier_t *)(grid_queue+80);
 unsigned ticket=cooperative_groups::details::sync_grids_arrive(bar);
 cooperative_groups::details::sync_grids_wait(ticket,bar);
}
'''+src[b:]
 if stage.startswith('tree'):
  src=src.replace('#include <cuda_runtime.h>','#include <cuda_runtime.h>\n#define _CG_LIMIT_INCLUDED_DEPENDENCIES\n#include <cooperative_groups.h>')
  a=src.index('D void sync(){');b=src.index('D float bf(',a)
  src=src[:a]+(ROOT/'serve/gpu-l1/throughput/tree-barrier.cuh').read_text()+src[b:]
  src=src.replace('__syncthreads();if(q[7])','__syncthreads();sync_bootstrap();if(q[7])').replace('__syncthreads();one_step(q,weights,state,logits);','__syncthreads();sync_bootstrap();one_step(q,weights,state,logits);').replace('__syncthreads();unsigned previous=0;','__syncthreads();sync_bootstrap();unsigned previous=0;')
 if stage in ('cg64','tree64'):
  # Flat BF16 exporter stores Q/K/V and gate/up consecutively; their outputs
  # are consecutive q_state members too. The native upload validates offsets.
  a=src.index('\tmatvec_rows(s->q,');b=src.index(';',src.index('\tmatvec_rows(s->v,',a))+1
  src=src[:a]+'\tmatvec_rows(s->q,weight(m,l->wq),s->xn,Q_QDIM+2*Q_KVDIM,Q_DIM);'+src[b:]
  a=src.index('\tmatvec_rows(s->gate,');b=src.index(';',src.index('\tmatvec_rows(s->up,',a))+1
  src=src[:a]+'\tmatvec_rows(s->gate,weight(m,l->wg),s->xn,2*Q_FF,Q_DIM);'+src[b:]
  src=src.replace('PF_MM(q,l->wq,xn,Q_QDIM,Q_DIM);PF_MM(k,l->wk,xn,Q_KVDIM,Q_DIM);PF_MM(v,l->wv,xn,Q_KVDIM,Q_DIM);','PF_MM(q,l->wq,xn,Q_QDIM+2*Q_KVDIM,Q_DIM);')
  src=src.replace('PF_MM(gate,l->wg,xn,Q_FF,Q_DIM);PF_MM(up,l->wu,xn,Q_FF,Q_DIM);','PF_MM(gate,l->wg,xn,2*Q_FF,Q_DIM);')
 if reduced:
  a=src.index('D float dotbf(');b=src.index('D float dotf(',a)
  src=src[:a]+'''D float dotbf(const qu16 *w,const float *x,int n){
 unsigned l=threadIdx.x&31;float a=0;for(int i=0;i<n;i+=32)a=fma32(bf(w[i+l]),x[i+l],a);
 a+=__shfl_xor_sync(0xffffffff,a,8);a+=__shfl_xor_sync(0xffffffff,a,16);a+=__shfl_xor_sync(0xffffffff,a,1);a+=__shfl_xor_sync(0xffffffff,a,2);a+=__shfl_xor_sync(0xffffffff,a,4);return a;
}
'''+src[b:]
  old='''float v=(__shfl_sync(0xffffffff,a[t],l&7)+__shfl_sync(0xffffffff,a[t],(l&7)+8))+(__shfl_sync(0xffffffff,a[t],(l&7)+16)+__shfl_sync(0xffffffff,a[t],(l&7)+24));float p[8];
   #pragma unroll
   for(unsigned j=0;j<8;j++)p[j]=__shfl_sync(0xffffffff,v,j);
   if(!l&&row<rows)*(float *)((qu8 *)pf_state(s,tile+t)+outoff+row*4)=sum8(p);'''
  new='''float v=a[t];v+=__shfl_xor_sync(0xffffffff,v,8);v+=__shfl_xor_sync(0xffffffff,v,16);v+=__shfl_xor_sync(0xffffffff,v,1);v+=__shfl_xor_sync(0xffffffff,v,2);v+=__shfl_xor_sync(0xffffffff,v,4);
   if(!l&&row<rows)*(float *)((qu8 *)pf_state(s,tile+t)+outoff+row*4)=v;'''
  assert old in src;src=src.replace(old,new)
 return header,src

def add_batch(source):
 source=source.replace('unsigned index,unsigned base){','unsigned index,unsigned base,const unsigned *requests=nullptr){')
 source=source.replace('((base+t)*(Q_HD/2)+j)', '((requests?requests[t*4+1]:base+t)*(Q_HD/2)+j)') if False else source
 source=source.replace('[(base+t)*(Q_HD/2)+j]','[(requests?requests[t*4+1]:base+t)*(Q_HD/2)+j]')
 old='keys[(base+t)*Q_KVDIM+j]=v->k[j];values[(base+t)*Q_KVDIM+j]=v->v[j];'
 new='q_state *owner=requests?(q_state *)((qu8 *)state+(qu64)requests[t*4+2]*0x20000000ULL):state;unsigned position=requests?requests[t*4+1]:base+t;float *kt=owner->kv+(qu64)index*Q_MAX_SEQ*Q_KVDIM,*vt=owner->kv+(qu64)(Q_LAYERS+index)*Q_MAX_SEQ*Q_KVDIM;kt[position*Q_KVDIM+j]=v->k[j];vt[position*Q_KVDIM+j]=v->v[j];'
 assert old in source;source=source.replace(old,new)
 source=source.replace('pos=base+t,kh=', 'pos=requests?requests[t*4+1]:base+t,kh=')
 needle='q_state *v=pf_state(state,t);float *scores='
 replacement='q_state *v=pf_state(state,t);q_state *owner=requests?(q_state *)((qu8 *)state+(qu64)requests[t*4+2]*0x20000000ULL):state;float *keys=owner->kv+(qu64)index*Q_MAX_SEQ*Q_KVDIM,*values=owner->kv+(qu64)(Q_LAYERS+index)*Q_MAX_SEQ*Q_KVDIM;float *scores='
 assert needle in source;source=source.replace(needle,replacement)
 # Head matrix outputs can exceed the per-token scratch-view size.
 needle='*(float *)((qu8 *)pf_state(s,tile+t)+outoff+row*4)=v;'
 replacement='*(outoff==0xffffffffU?(float *)((qu8 *)s+0x1e000000)+(tile+t)*Q_VOCAB+row:(float *)((qu8 *)pf_state(s,tile+t)+outoff+row*4))=v;'
 assert needle in source;source=source.replace(needle,replacement)
 pos=source.index('extern "C" __global__ void qwen_parallel(');source=source[:pos]+(ROOT/'serve/gpu-l1/throughput/batch.cuh').read_text()+'\n'+source[pos:]
 source=source.replace('if(q[7])batch_prefill','if(q[9]==2)batch_decode(q,weights,state,logits);else if(q[7])batch_prefill')
 return source

def main():
 p=argparse.ArgumentParser();p.add_argument('--tensor-prefill',action='store_true');p.add_argument('--bf16-prefill',action='store_true');p.add_argument('--bf16-decode',action='store_true');p.add_argument('--decode-split',type=int,choices=[8,16,32],default=8);p.add_argument('--batch',action='store_true');p.add_argument('--upload',action='store_true');p.add_argument('--long',action='store_true');p.add_argument('--stage',choices=['baseline','attention','normfusion','barrier','splitk','tensor','prefill','prefill-exact','cg','cg-prefill-exact','tree','tree-prefill-exact','cg64','tree64','cg64-reduce','tree64-reduce'],default='normfusion');p.add_argument('--out',type=Path,default=Path('/workspaces/build/gpu-serve/throughput'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 header,source=generate(a.stage)
 if a.batch:
  assert a.stage in ('tree64-reduce','cg64-reduce');source=add_batch(source)
 if a.tensor_prefill or a.bf16_prefill:
  assert a.batch and not (a.tensor_prefill and a.bf16_prefill)
  if a.bf16_prefill:source=source.replace("#include <mma.h>","#include <mma.h>\n#include <cuda_bf16.h>")
  source=source.replace('pf_matvec(', 'pf_matvec_simt(')
  pos=source.index('#define PF_MM');source=source[:pos]+(ROOT/('serve/gpu-l1/throughput/prefill-bf16.cuh' if a.bf16_prefill else 'serve/gpu-l1/throughput/prefill-tensor.cuh')).read_text()+'\n'+source[pos:]
  old='#define PF_MM(out,w,in,rows,cols) pf_matvec_simt(state,n,offsetof(q_state,out),weight(&model,w),offsetof(q_state,in),rows,cols)'
  new='#define PF_MM(out,w,in,rows,cols) (requests?pf_matvec_simt(state,n,offsetof(q_state,out),weight(&model,w),offsetof(q_state,in),rows,cols):pf_matvec_tensor(state,n,offsetof(q_state,out),weight(&model,w),offsetof(q_state,in),rows,cols))'
  assert old in source;source=source.replace(old,new)
 if a.bf16_decode:
  source=source.replace('#include <cuda_runtime.h>','#include <cuda_runtime.h>\n#include <mma.h>\n#include <cuda_bf16.h>')
  first=source.index('D void matvec_rows(');last=source.index('D void matvec(float',first)
  source=source[:first]+(ROOT/'serve/gpu-l1/throughput/tensor-bf16-matvec.cuh').read_text().replace('DECODE_SPLIT',str(a.decode_split))+source[last:]
 if a.bf16_prefill:
  shared='__shared__ __align__(32) __nv_bfloat16 at[8][256],bh[8][256],bl[8][256],br[8][256];\n __shared__ __align__(32) float ct[8][256];'
  pointers='auto at=(__nv_bfloat16 (*)[256])(tensor_shared);auto bh=(__nv_bfloat16 (*)[256])(tensor_shared+4096);auto bl=(__nv_bfloat16 (*)[256])(tensor_shared+8192);auto br=(__nv_bfloat16 (*)[256])(tensor_shared+12288);auto ct=(float (*)[256])(tensor_shared+16384);'
  assert source.count(shared)==(2 if a.bf16_decode else 1)
  source=source.replace(shared,pointers);first=source.index('D void matvec_rows(');source=source[:first]+'__shared__ __align__(32) unsigned char tensor_shared[24576];\n'+source[first:]
 # Geometry is a typed launch choice, not a hidden 170-CTA allocation bound.
 source=source.replace('warp_best[8]','warp_best[32]').replace('warp_index[8]','warp_index[32]').replace('i<8;i++)if(warp_best','i<blockDim.x/32;i++)if(warp_best').replace('w<8;w++)if(warp_best','w<blockDim.x/32;w++)if(warp_best')
 source=source.replace('partial+256','partial+1024').replace('partial+4*256','partial+4*1024').replace('partial[t*256','partial[t*1024').replace('indices[t*256','indices[t*1024')
 source=source.replace('groups=(rows+7)/8','groups=(rows+blockDim.x/32-1)/(blockDim.x/32)').replace('row=task%groups*8+warp','row=task%groups*(blockDim.x/32)+warp')
 if a.upload:source+='\n'+(ROOT/'serve/gpu-l1/throughput/upload.cuh').read_text()
 if 'prefill' in a.stage or a.stage.startswith(('cg64','tree64')):a.long=True
 if a.long:
  header=header.replace('#define Q_MAX_SEQ 256','#define Q_MAX_SEQ 2048');source=source.replace('0x3b10000','0x1d100000').replace('0x3b20000','0x1d200000').replace('0x3b30000','0x1d300000').replace('0x3d00000','0x1f000000')
 (a.out/'qwen-gpu.h').write_text(header);(a.out/'parallel.cu').write_text(source)
 cuda=Path(os.environ.get('CUDA_HOME','/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13'))
 command=[str(cuda/'bin/nvcc'),'--cubin','-arch=sm_120','-O3','--fmad=false','--ptxas-options=-v',str(a.out/'parallel.cu'),'-o',str(a.out/'parallel.cubin')]
 r=subprocess.run(command,capture_output=True,text=True);print(r.stderr,flush=True);r.check_returncode()
 frames=re.findall(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',r.stderr);assert len(frames)==(3 if a.upload else 2) and all(all(int(n)==0 for n in f) for f in frames)
 (a.out/'parallel-compiler.json').write_text(json.dumps({'stage':a.stage,'upload':a.upload,'max_batch':4 if a.batch else 1,'decode_backend':'bf16x3' if a.bf16_decode else 'simt','decode_split':a.decode_split if a.bf16_decode else None,'prefill_backend':'bf16x3' if a.bf16_prefill else 'tf32x3' if a.tensor_prefill else 'simt','prefill_tile':64 if a.stage.startswith(('cg64','tree64')) else 16,'fused_qkv':a.stage.startswith(('cg64','tree64')),'command':command,'report':r.stderr,'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'cubin_sha256':hashlib.sha256((a.out/'parallel.cubin').read_bytes()).hexdigest()},indent=2)+'\n')
if __name__=='__main__':main()
