#!/usr/bin/env python3
"""One arithmetic core, finite/graph/persistent wrappers; ordinary clang/PTXAS."""
import argparse,hashlib,importlib.util,json,re,subprocess
from pathlib import Path

def generate(repo):
 spec=importlib.util.spec_from_file_location('arithmetic',repo/'serve/gpu-l1/make-qwen.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 header,source=m.generate(repo);source=source[:source.index('\nextern "C"')]
 tail=r'''
D qu64 clock_now(){qu64 x;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(x));return x;}
D void stamp(unsigned *q,unsigned offset){if(!lane()){qu64 t=clock_now();q[offset]=t;q[offset+1]=t>>32;}}
D void op_embed(unsigned *q,const qu8 *weights,q_state *state,float *logits){
 stamp(q,12);stamp(q,40);if(!lane())state->capacity=Q_MAX_SEQ;sync();
 struct q_model model={weights,(const q_header *)weights};q_begin(&model,state,q[2]);stamp(q,42);sync();
}
D void op_layers(unsigned *q,const qu8 *weights,q_state *state,float *logits){
 stamp(q,44);struct q_model model={weights,(const q_header *)weights};
 #pragma unroll 1
 for(unsigned layer=0;layer<Q_LAYERS;layer++)q_layer(&model,state,layer,q[3]);
 stamp(q,46);sync();
}
D void op_head(unsigned *q,const qu8 *weights,q_state *state,float *logits){
 stamp(q,48);struct q_model model={weights,(const q_header *)weights};
 if(!lane())rms(state->xn,state->x,weight(&model,model.h->norm),Q_DIM);
 matvec(logits,weight(&model,model.h->embedding),state->xn,Q_VOCAB,Q_DIM);
 if(!lane()){
  float best=-3.402823466e38f;unsigned result=0;
  for(unsigned i=0;i<Q_VOCAB;i++)if(logits[i]>best){best=logits[i];result=i;}
  q[4]=result;q[5]=0;state->last_logit=best;
 }
 sync();stamp(q,50);stamp(q,14);
 if(!lane())asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(q+1),"r"(q[0]):"memory");
}
#define PARAMS unsigned *q,const qu8 *weights,q_state *state,float *logits
#define ARGS q,weights,state,logits
extern "C" __attribute__((global)) void qwen_embed(PARAMS){op_embed(ARGS);}
extern "C" __attribute__((global)) void qwen_layers(PARAMS){op_layers(ARGS);}
extern "C" __attribute__((global)) void qwen_head(PARAMS){op_head(ARGS);}
extern "C" __attribute__((global)) void qwen_finite(PARAMS){op_embed(ARGS);op_layers(ARGS);op_head(ARGS);}
D void resident(PARAMS,bool graph){
 __attribute__((shared)) unsigned cmd;unsigned previous=0;
 for(;;){
  if(!lane())asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(cmd):"l"(q):"memory");
  sync();unsigned current=cmd;if(current==0xffffffffU)break;if(!current||current==previous)continue;
  if(graph){
   for(unsigned i=0;i<q[32];i++)switch(q[33+i]){case 0:op_embed(ARGS);break;case 1:op_layers(ARGS);break;case 2:op_head(ARGS);break;}
  }else{op_embed(ARGS);op_layers(ARGS);op_head(ARGS);}
  sync();previous=current;
 }
}
extern "C" __attribute__((global)) void qwen_resident(PARAMS){resident(ARGS,false);}
extern "C" __attribute__((global)) void qwen_graph_resident(PARAMS){resident(ARGS,true);}
'''
 return header,source+tail

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path('/workspaces/repository'));p.add_argument('--out',type=Path,default=Path('/workspaces/build/gpu-serve/launch'));p.add_argument('--ptxas',type=Path,default=Path('/workspaces/venvs/gpu-serve/lib/python3.13/site-packages/nvidia/cuda_nvcc/bin/ptxas'));a=p.parse_args()
 a.out.mkdir(parents=True,exist_ok=True);header,source=generate(a.repo)
 (a.out/'qwen-gpu.h').write_text(header);(a.out/'launch-qwen.cu').write_text(source)
 subprocess.run(['clang++','-x','cuda','--cuda-device-only','--cuda-gpu-arch=sm_90','-nocudainc','-nocudalib','-O2','-ffp-contract=off','-fno-math-errno','-ffreestanding','-S',str(a.out/'launch-qwen.cu'),'-o',str(a.out/'launch-qwen.ptx')],check=True)
 r=subprocess.run([str(a.ptxas),'-arch=sm_120','-v',str(a.out/'launch-qwen.ptx'),'-o',str(a.out/'launch-qwen.cubin')],check=True,capture_output=True,text=True)
 print(r.stderr,flush=True);assert 'bytes spill stores, 0 bytes spill loads' in r.stderr
 assert all(x=='0' for x in re.findall(r'(\d+) bytes stack frame',r.stderr)),r.stderr
 (a.out/'launch-qwen-compiler.json').write_text(json.dumps(dict(command=[str(a.ptxas),'-arch=sm_120'],report=r.stderr,cubin_sha256=hashlib.sha256((a.out/'launch-qwen.cubin').read_bytes()).hexdigest(),source_sha256=hashlib.sha256(source.encode()).hexdigest()),indent=2)+'\n')
if __name__=='__main__':main()
