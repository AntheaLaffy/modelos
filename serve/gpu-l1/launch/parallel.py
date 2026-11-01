#!/usr/bin/env python3
"""Compile ordinary CUDA cooperative multi-CTA Qwen with unchanged FP reduction order."""
import argparse,os,importlib.util,subprocess,json,hashlib,re
from pathlib import Path

def optimize(source):
 start=source.index('\tif(!lane()){\n\tfor (h = 0; h < Q_HEADS; h++)')
 end=source.index('\n\t}\n\tmatvec(s->proj',start)
 heads=source[start:end].replace('\tif(!lane()){\n','',1)
 heads=heads.replace('for (h = 0; h < Q_HEADS; h++)','for (h = lane(); h < Q_HEADS; h += gridDim.x*blockDim.x)')
 heads=heads.replace('for (h = 0; h < Q_KV_HEADS; h++)','for (h = lane(); h < Q_KV_HEADS; h += gridDim.x*blockDim.x)')
 heads=heads.replace('for (h = 0; h < Q_HEADS + Q_KV_HEADS; h++)','sync();\n\tfor (h = lane(); h < Q_HEADS + Q_KV_HEADS; h += gridDim.x*blockDim.x)')
 a=heads.index('\tcopy_bytes(keys');b=heads.index('\tfor (h = lane(); h < Q_HEADS;',a)
 heads=heads[:a]+''' sync();
 for(j=lane();j<Q_KVDIM;j+=gridDim.x*blockDim.x){keys[pos*Q_KVDIM+j]=s->k[j];values[pos*Q_KVDIM+j]=s->v[j];}
 sync();
'''+heads[b:]
 heads=heads.replace('\t\tint kh = h /','\t\tfloat *scores=(float *)((qu8 *)s+0x3b20000)+h*Q_MAX_SEQ;\n\t\tint kh = h /').replace('s->scores','scores')
 source=source[:start]+heads+source[end+3:]
 old=''' if(!lane()){
  float best=-3.402823466e38f;unsigned result=0;
  for(unsigned i=0;i<Q_VOCAB;i++)if(logits[i]>best){best=logits[i];result=i;}
  q[4]=result;q[5]=0;qu64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(qu64 *)(q+14)=t;
  unsigned sequence;asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(sequence):"l"(q):"memory");
  asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(q+1),"r"(sequence):"memory");
 }
'''
 new=''' float best=-3.402823466e38f;unsigned result=0xffffffffU;
 for(unsigned i=lane();i<Q_VOCAB;i+=gridDim.x*blockDim.x)if(logits[i]>best){best=logits[i];result=i;}
 for(unsigned delta=16;delta;delta/=2){float other=__shfl_down_sync(0xffffffff,best,delta);unsigned index=__shfl_down_sync(0xffffffff,result,delta);if(other>best||(other==best&&index<result)){best=other;result=index;}}
 __shared__ float warp_best[8];__shared__ unsigned warp_index[8];
 if(!(threadIdx.x&31)){warp_best[threadIdx.x/32]=best;warp_index[threadIdx.x/32]=result;}__syncthreads();
 if(!threadIdx.x){best=warp_best[0];result=warp_index[0];for(unsigned i=1;i<8;i++)if(warp_best[i]>best||(warp_best[i]==best&&warp_index[i]<result)){best=warp_best[i];result=warp_index[i];}
  float *partial=(float *)((qu8 *)state+0x3b30000);unsigned *indices=(unsigned *)(partial+256);partial[blockIdx.x]=best;indices[blockIdx.x]=result;
 }
 sync();
 if(!lane()){
  float *partial=(float *)((qu8 *)state+0x3b30000);unsigned *indices=(unsigned *)(partial+256);best=partial[0];result=indices[0];
  for(unsigned i=1;i<gridDim.x;i++)if(partial[i]>best||(partial[i]==best&&indices[i]<result)){best=partial[i];result=indices[i];}
  q[4]=result;q[5]=0;qu64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(qu64 *)(q+14)=t;
  unsigned sequence;asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(sequence):"l"(q):"memory");
  asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(q+1),"r"(sequence):"memory");
 }
'''
 assert old in source;return source.replace(old,new)

def generate(repo):
 spec=importlib.util.spec_from_file_location('base',repo/'serve/gpu-l1/make-qwen.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 header,source=m.generate(repo);source=source[:source.index('\nextern "C"')]
 start=source.index('D float dotbf(');end=source.index('D float dotf(',start)
 source=source[:start]+'''D float dotbf(const qu16 *w,const float *x,int n) {
 unsigned l=threadIdx.x&31;float a=0;
 for(int i=0;i<n;i+=32)a=fma32(bf(w[i+l]),x[i+l],a);
 float v=(__shfl_sync(0xffffffff,a,l&7)+__shfl_sync(0xffffffff,a,(l&7)+8))+(__shfl_sync(0xffffffff,a,(l&7)+16)+__shfl_sync(0xffffffff,a,(l&7)+24));
 float r[8];
 #pragma unroll
 for(int j=0;j<8;j++)r[j]=__shfl_sync(0xffffffff,v,j);
 return sum8(r);
}
'''+source[end:]
 source=source.replace('#include "qwen-gpu.h"','#include <cuda_runtime.h>\n#include "qwen-gpu.h"')
 source=source.replace('#define D static __attribute__((device,always_inline)) inline','#define D static __device__ __forceinline__')
 start=source.index('D unsigned lane()');end=source.index('D float bf(',start)
 source=source[:start]+'''__shared__ unsigned *grid_queue;
D unsigned lane(){return blockIdx.x*blockDim.x+threadIdx.x;}
D void sync(){
 __threadfence();__syncthreads();
 if(!threadIdx.x){
  unsigned phase=atomicAdd(grid_queue+81,0);
  if(atomicAdd(grid_queue+80,1)==gridDim.x-1){atomicExch(grid_queue+80,0);__threadfence();atomicExch(grid_queue+81,phase+1);}
  else while(atomicAdd(grid_queue+81,0)==phase){}
 }
 __syncthreads();
}
'''+source[end:]
 source=source.replace('for (r = lane(); r < rows; r += 32)\n\t\tout[r] = dotbf(w + (qu64)r * cols, x, cols);','for (r = lane()/32; r < rows; r += gridDim.x*blockDim.x/32){float v=dotbf(w+(qu64)r*cols,x,cols);if(!(threadIdx.x&31))out[r]=v;}')
 source=source.replace('for (i = lane(); i < Q_DIM; i+=32)','for (i = lane(); i < Q_DIM; i+=gridDim.x*blockDim.x)')
 source=source.replace('if(!lane())for (j = 0; j < Q_FF; j++)','for (j = lane(); j < Q_FF; j += gridDim.x*blockDim.x)')
 source=source.replace('__builtin_sqrtf','sqrtf')
 # The original scalar RMS/attention code preserves the CPU rounding order.
 source+='''
#define PARAMS unsigned *q,const qu8 *weights,q_state *state,float *logits
D void one_step(PARAMS){
 struct q_model model={weights,(const q_header *)weights};
 if(!lane()){state->capacity=Q_MAX_SEQ;qu64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(qu64 *)(q+12)=t;}
 sync();q_begin(&model,state,q[2]);
 for(unsigned layer=0;layer<Q_LAYERS;layer++)q_layer(&model,state,layer,q[3]);
 if(!lane())rms(state->xn,state->x,weight(&model,model.h->norm),Q_DIM);
 matvec(logits,weight(&model,model.h->embedding),state->xn,Q_VOCAB,Q_DIM);
 if(!lane()){
  float best=-3.402823466e38f;unsigned result=0;
  for(unsigned i=0;i<Q_VOCAB;i++)if(logits[i]>best){best=logits[i];result=i;}
  q[4]=result;q[5]=0;qu64 t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t));*(qu64 *)(q+14)=t;
  unsigned sequence;asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(sequence):"l"(q):"memory");
  asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(q+1),"r"(sequence):"memory");
 }
 sync();
}
extern "C" __global__ void qwen_parallel(PARAMS){
 if(!threadIdx.x)grid_queue=(unsigned *)((qu8 *)state+0x3b10000);__syncthreads();one_step(q,weights,state,logits);
}
extern "C" __global__ void qwen_parallel_resident(PARAMS){
 if(!threadIdx.x)grid_queue=(unsigned *)((qu8 *)state+0x3b10000);__syncthreads();unsigned previous=0;__shared__ unsigned command;
 for(;;){if(!threadIdx.x)asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(command):"l"(q):"memory");__syncthreads();unsigned current=command;
  if(current==0xffffffffU)break;if(!current||current==previous)continue;
  one_step(q,weights,state,logits);previous=current;
 }
}
'''
 return header,optimize(source)

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path('/workspaces/repository'));p.add_argument('--out',type=Path,default=Path('/workspaces/build/gpu-serve/launch'));a=p.parse_args()
 header,source=generate(a.repo);(a.out/'qwen-gpu.h').write_text(header);(a.out/'parallel.cu').write_text(source)
 cuda=Path(os.environ.get('CUDA_HOME','/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13'))
 command=[str(cuda/'bin/nvcc'),'--cubin','-arch=sm_120','-O3','--fmad=false','--ptxas-options=-v',str(a.out/'parallel.cu'),'-o',str(a.out/'parallel.cubin')]
 r=subprocess.run(command,check=True,capture_output=True,text=True);print(r.stderr,flush=True)
 frames=re.findall(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',r.stderr)
 assert len(frames)==2 and all(all(int(n)==0 for n in frame) for frame in frames), 'native loader has no stack/spill allocation'
 (a.out/'parallel-compiler.json').write_text(json.dumps({'command':command,'report':r.stderr,'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'cubin_sha256':hashlib.sha256((a.out/'parallel.cubin').read_bytes()).hexdigest()},indent=2)+'\n')
if __name__=='__main__':main()
