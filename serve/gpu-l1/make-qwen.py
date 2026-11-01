#!/usr/bin/env python3
"""Load-time CUDA compilation of the CPU-validated Qwen arithmetic graph.

No CUDA runtime is linked. clang emits PTX; the offline NVIDIA assembler emits
an sm_120 cubin. Persistent CTAs evaluate independent whole decode steps. Matrix
rows are distributed among lanes; scalar stages preserve the CPU operation
order. This intentionally makes no throughput claim.
"""
from pathlib import Path
import argparse,subprocess,re,json,hashlib,struct

def generate(repo):
 header=(repo/'serve/qwen.h').read_text().split('/* Pure FP/SIMD')[0]+'\n#endif\n'
 source=(repo/'serve/qwen_fp.c').read_text()
 source=source[source.index('static const qu16 *weight'):]
 prefix='''
#include "qwen-gpu.h"
#define D static __attribute__((device,always_inline)) inline
D unsigned lane() {unsigned x;asm("mov.u32 %0, %%tid.x;":"=r"(x));return x;}
D void sync() {asm volatile("bar.sync 0;":::"memory");}
D float bf(qu16 x) {union{qu32 i;float f;}v;v.i=(qu32)x<<16;return v.f;}
D float fma32(float a,float b,float c) {float x;asm("fma.rn.f32 %0,%1,%2,%3;":"=f"(x):"f"(a),"f"(b),"f"(c));return x;}
D float sum8(const float *a) {return ((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));}
'''
 prefix+='D float dotbf(const qu16 *w,const float *x,int n) {\n'
 prefix+='\n'.join(f'float a{i}=0;' for i in range(32))+'\nfor(int i=0;i<n;i+=32){\n'
 prefix+='\n'.join(f'a{j}=fma32(bf(w[i+{j}]),x[i+{j}],a{j});' for j in range(32))+'\n}\n'
 prefix+='float v[8];\n'+'\n'.join(f'v[{j}]=((a{j}+a{j+8})+(a{j+16}+a{j+24}));' for j in range(8))+'\nreturn sum8(v);}\n'
 prefix+='''D float dotf(const float *a,const float *b,int n) {
 float v[8]={0};for(int i=0;i<n;i+=8){
 #pragma unroll
 for(int j=0;j<8;j++)v[j]+=a[i+j]*b[i+j];}return sum8(v);}
D void copy_bytes(void *d,const void *s,unsigned n) {for(unsigned i=0;i<n;i++)((qu8*)d)[i]=((const qu8*)s)[i];}
'''
 source=re.sub(r'^static ', 'D ',source,flags=re.M)
 source=source.replace('void q_begin(', 'D void q_begin(').replace('void q_layer(', 'D void q_layer(')
 source=source.replace('__builtin_memcpy','copy_bytes')
 source=source.replace('for (r = 0; r < rows; r++)\n\t\tout[r] = dotbf(w + (qu64)r * cols, x, cols);', 'sync();\n\tfor (r = lane(); r < rows; r += 32)\n\t\tout[r] = dotbf(w + (qu64)r * cols, x, cols);\n\tsync();')
 source=source.replace('for (i = 0; i < Q_DIM; i++)\n\t\ts->x[i] = bf(embedding[i]);', 'for (i = lane(); i < Q_DIM; i+=32)\n\t\ts->x[i] = bf(embedding[i]);\n\tsync();')
 source=source.replace('\trms(s->xn, s->x, weight(m, l->ln1), Q_DIM);', '\tif(!lane())rms(s->xn, s->x, weight(m, l->ln1), Q_DIM);')
 source=source.replace('\tfor (h = 0; h < Q_HEADS; h++)', '\tif(!lane()){\n\tfor (h = 0; h < Q_HEADS; h++)',1)
 source=source.replace('\tmatvec(s->proj, weight(m, l->wo)', '\t}\n\tmatvec(s->proj, weight(m, l->wo)')
 source=source.replace('\tfor (j = 0; j < Q_DIM; j++)\n\t\ts->x[j] += s->proj[j];\n\trms(s->xn, s->x, weight(m, l->ln2), Q_DIM);', '\tif(!lane()){\n\tfor (j = 0; j < Q_DIM; j++)\n\t\ts->x[j] += s->proj[j];\n\trms(s->xn, s->x, weight(m, l->ln2), Q_DIM);\n\t}')
 source=source.replace('\tfor (j = 0; j < Q_FF; j++)', '\tif(!lane())for (j = 0; j < Q_FF; j++)')
 source=source.replace('\tfor (j = 0; j < Q_DIM; j++)\n\t\ts->x[j] += s->proj[j];\n}', '\tif(!lane())for (j = 0; j < Q_DIM; j++)\n\t\ts->x[j] += s->proj[j];\n\tsync();\n}')
 source=source[:source.index('qu32 q_logits(')]
 tail='''
extern "C" __attribute__((global)) void qwen_persistent(unsigned *queue,const qu8 *weights,struct q_state *arena_base,float *logits_base)
{
 unsigned block;asm("mov.u32 %0, %%ctaid.x;":"=r"(block));queue+=block*64;
 if(!lane()){unsigned sm;asm("mov.u32 %0, %%smid;":"=r"(sm));queue[6]=sm;}
 __attribute__((shared)) unsigned command;
 struct q_model model={weights,(const q_header *)weights};
 unsigned previous=0;
 for(;;) {
  if(!lane())asm volatile("ld.acquire.sys.global.u32 %0,[%1];":"=r"(command):"l"(queue):"memory");
  sync();unsigned current=command;
  if(current==0xffffffffU)break;
  if(!current||current==previous)continue;
  unsigned token=queue[2],position=queue[3],arena=queue[10];
  struct q_state *state=(struct q_state *)((qu8 *)arena_base+(qu64)arena*0x4000000);
  float *logits=(float *)((qu8 *)logits_base+(qu64)arena*0x4000000);
  if(!lane()) {
   qu64 clock;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(clock));
   queue[12]=(unsigned)clock;queue[13]=clock>>32;queue[9]=queue[8];
  }
  if(!lane()&&arena<queue[11])state->capacity=Q_MAX_SEQ;
  sync();
  if(token>=Q_VOCAB||position>=Q_MAX_SEQ||arena>=queue[11]) {if(!lane())queue[5]=1;}
  else {
   q_begin(&model,state,token);
   #pragma unroll 1
   for(unsigned layer=0;layer<Q_LAYERS;layer++)q_layer(&model,state,layer,position);
   if(!lane())rms(state->xn,state->x,weight(&model,model.h->norm),Q_DIM);
   matvec(logits,weight(&model,model.h->embedding),state->xn,Q_VOCAB,Q_DIM);
   if(!lane()) {
    float best=-3.402823466e38f;unsigned result=0;
    for(unsigned i=0;i<Q_VOCAB;i++)if(logits[i]>best){best=logits[i];result=i;}
    queue[4]=result;queue[5]=0;state->last_logit=best;
   }
  }
  sync();
  if(!lane()) {
   qu64 clock;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(clock));
   queue[14]=(unsigned)clock;queue[15]=clock>>32;
   asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(queue+1),"r"(current):"memory");
  }
  previous=current;
 }
}
'''
 return header,prefix+source+tail

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path('/workspaces/repository'));p.add_argument('--out',type=Path,default=Path('/workspaces/build/gpu-serve/qwen'));p.add_argument('--ptxas',required=True);a=p.parse_args()
 a.out.mkdir(parents=True,exist_ok=True)
 header,source=generate(a.repo);(a.out/'qwen-gpu.h').write_text(header);(a.out/'qwen-gpu.cu').write_text(source)
 subprocess.run(['clang++','-x','cuda','--cuda-device-only','--cuda-gpu-arch=sm_90','-nocudainc','-nocudalib','-O2','-ffp-contract=off','-fno-math-errno','-ffreestanding','-S',str(a.out/'qwen-gpu.cu'),'-o',str(a.out/'qwen.ptx')],check=True)
 assembly=subprocess.run([a.ptxas,'-arch=sm_120','-v',str(a.out/'qwen.ptx'),'-o',str(a.out/'qwen.cubin')],check=True,capture_output=True,text=True)
 print(assembly.stderr,flush=True)
 assert '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' in assembly.stderr
 registers=int(re.search(r'Used (\d+) registers',assembly.stderr)[1])
 blob=(a.out/'qwen.cubin').read_bytes();shoff=struct.unpack_from('<Q',blob,40)[0];ents,count,strings=struct.unpack_from('<3H',blob,58)
 sections=[struct.unpack_from('<IIQQQQIIQQ',blob,shoff+i*ents) for i in range(count)]
 names=blob[sections[strings][4]:sections[strings][4]+sections[strings][5]];payloads={}
 for i,sec in enumerate(sections):
  name=names[sec[0]:].split(b'\0',1)[0].decode()
  if name=='.text.qwen_persistent':
   assert not any(x[1] in (4,9) and x[7]==i and x[5] for x in sections),'text relocations'
   payloads['qwen_code']=blob[sec[4]:sec[4]+sec[5]].hex()
  if name=='.nv.shared.qwen_persistent':shared=sec[5]
  if name=='.nv.constant0.qwen_persistent':payloads['qwen_constant0']=blob[sec[4]:sec[4]+sec[5]].hex()
 assert len(bytes.fromhex(payloads['qwen_constant0']))==0x3a0
 manifest={'format':1,'entry':'qwen_persistent','sm':120,'registers':registers,'shared_bytes':shared,'stack_bytes':0,'cubin_sha256':hashlib.sha256(blob).hexdigest(),'payloads':payloads}
 (a.out/'image.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('QWEN_CUBIN_COMPILED',registers,flush=True)
if __name__=='__main__':main()