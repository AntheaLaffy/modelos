#!/usr/bin/env python3
"""Host-mapped progress diagnostics; never an eligible performance build."""
from pathlib import Path
import subprocess
import hashlib
import shutil
repo=Path('/workspaces/repository')
out=Path('/workspaces/megakernel/dps-debug-prefill-tma')
subprocess.run(['python3',str(repo/'serve/megakernel/prepare-dps-l1.py'),'--engine-dir',
 '/workspaces/megakernel/optimization/sources/parallel-prefill-v3','--out',str(out),'--sched','static'],check=True)
p=out/'parallel.cu';s=p.read_text()
marker='// Shared memory that does not depend on the weight format.'
helper=r'''
__device__ __forceinline__ void pref_debug(const Params &p,unsigned i,unsigned v){
    unsigned *dst=reinterpret_cast<unsigned *>(p.output_log)+512+i;
    asm volatile("st.release.sys.global.u32 [%0],%1;"::"l"(dst),"r"(v):"memory");
}
'''
assert s.count(marker)==1;s=s.replace(marker,helper+marker)
s=s.replace('    if(!p.prefill_count){qwen_dps_worker<F,false>(p);return;}',
 '''    if(!blockIdx.x&&!threadIdx.x){pref_debug(p,0,1);pref_debug(p,1,p.prefill_count);}
    if(!p.prefill_count){qwen_dps_worker<F,false>(p);return;}''')
s=s.replace('    prefill_barrier(barrier);\n    qwen_dps_worker<F,true>(p);',
 '''    if(!linear)pref_debug(p,0,2);
    prefill_barrier(barrier);
    if(!linear)pref_debug(p,0,3);
    qwen_dps_worker<F,true>(p);
    if(!linear)pref_debug(p,0,4);''')
s=s.replace('    // PREFILL_COMPLETE','    if(!linear)pref_debug(p,0,5);\n    // PREFILL_COMPLETE')
s=s.replace('    if(decode.total_tiles)qwen_dps_worker<F,false>(decode);',
 '''    if(!linear)pref_debug(p,0,6);
    if(decode.total_tiles)qwen_dps_worker<F,false>(decode);
    if(!linear)pref_debug(p,0,7);''')
# Emit each compute CTA's current ticket before waiting on its dependencies.
needle='''        const int slot=Prefill?work.tile_idx%root.prefill_count:0;'''
start=s.index('__device__ void compute_loop')
i=s.index(needle,start)
s=s[:i]+'''        if(!threadIdx.x)pref_debug(root,16+blockIdx.x,work.tile_idx);
'''+s[i:]
old='''    while (v < target) {
        dps::nanosleep_ns(32);'''
assert s.count(old)==1
s=s.replace(old,'''    if(v<target){pref_debug(p,256+blockIdx.x,c);pref_debug(p,512+blockIdx.x,target);pref_debug(p,768+blockIdx.x,v);}
    while (v < target) {
        dps::nanosleep_ns(32);''')
old='''                    while(dps::ld_acquire(p.prefill_ready+(T.idx/ATTN_SPLITS)*CSTRIDE)<target){}'''
assert s.count(old)==1
s=s.replace(old,'''                    unsigned value=dps::ld_acquire(p.prefill_ready+(T.idx/ATTN_SPLITS)*CSTRIDE);
                    if(value<target){pref_debug(p,256+blockIdx.x,256+T.idx/ATTN_SPLITS);pref_debug(p,512+blockIdx.x,target);pref_debug(p,768+blockIdx.x,value);}
                    while(dps::ld_acquire(p.prefill_ready+(T.idx/ATTN_SPLITS)*CSTRIDE)<target){}''')
old='''            if(threadIdx.x==0)atomicAdd(p.prefill_ready+h*CSTRIDE,1u);'''
assert s.count(old)==1
s=s.replace(old,'''            if(threadIdx.x==0){unsigned v=atomicAdd(p.prefill_ready+h*CSTRIDE,1u)+1;
                if(v%p.prefill_count==0)pref_debug(p,1024+h,v);}''')
p.write_text(s)
cuda=Path('/workspaces/build/perf/cuda/nvidia/cu13')
subprocess.run([str(cuda/'bin/nvcc'),'--cubin','-arch=sm_120a','-std=c++20','-O3','--expt-relaxed-constexpr',
 '-DDPS_RING_BYTES=65536','-DDPS_SSTAGES=1','-DDPS_TRACE=0',
 '-I/workspaces/megakernel/optimization/sources/parallel-prefill-v3/cuda',str(p),'-o',str(out/'parallel.cubin')],check=True)
subprocess.run(['python3',str(repo/'serve/megakernel/prepare-record.py'),'--build',str(out)],check=True)
p=out/'reference.c';s=p.read_text()
s=s.replace('#include <time.h>','#include <time.h>\n#include <pthread.h>')
marker='int main(void) {'
watch=r'''
static volatile uint32_t *debug_queue;
static volatile int debug_stop;
static void *debug_watch(void *unused){
 (void)unused;
 for(unsigned tick=0;!debug_stop;tick++){
  usleep(1000000);
  unsigned min=0xffffffff,max=0,owner=0,seen=0;
  for(unsigned b=0;b<170;b++){unsigned t=debug_queue[1040+b];if(t==0xffffffff)continue;seen++;if(t<min){min=t;owner=b;}if(t>max)max=t;}
  printf("PREF_DEBUG tick=%u stage=%u n=%u seen=%u min=%u block=%u wait=%u target=%u observed=%u max=%u ready=",
   tick,debug_queue[1024],debug_queue[1025],seen,min,owner,debug_queue[1280+owner],debug_queue[1536+owner],debug_queue[1792+owner],max);
  for(unsigned h=0;h<8;h++)printf("%u,",debug_queue[2048+h]);
  puts("");
 }
 return NULL;
}
'''
assert s.count(marker)==1;s=s.replace(marker,watch+marker)
s=s.replace('  for(unsigned repeat=0;repeat<4;repeat++)for(unsigned c=0;c<6;c++){',
 '''  for(unsigned repeat=0;repeat<2;repeat++)for(unsigned c=0;c<1;c++){''',1)
s=s.replace('   q[2]=l1_cases[c].inputs;q[3]=l1_cases[c].outputs;',
 r'''   q[2]=l1_cases[c].inputs;q[3]=repeat?64:1;
   for(unsigned i=1024;i<4096;i++)q[i]=0;
   for(unsigned i=0;i<170;i++)q[1040+i]=0xffffffff;
   debug_queue=q;debug_stop=0;pthread_t watcher;pthread_create(&watcher,NULL,debug_watch,NULL);
   printf("PREF_DEBUG_BEGIN input=%u output=%u\n",q[2],q[3]);''')
s=s.replace('   point("dps-request-complete");',r'''   point("dps-request-complete");
   debug_stop=1;pthread_join(watcher,NULL);
   printf("PREF_DEBUG_RETURN output=%u first=%u\n",q[3],q[512]);''')
# This diagnostic returns immediately after its two requests; no rate is published.
marker='  for(unsigned repeat=0;repeat<4;repeat++)for(unsigned c=0;c<6;c++){'
s=s.replace(marker,'  puts("DPS_DEBUG_DONE");return 0;\n'+marker,1)
p.write_text(s)
root=out/'root'
subprocess.run(['gcc','-O2','-pthread','-I'+str(cuda/'include'),'-I'+str(out),str(p),'-ldl','-o',str(root/'launch-reference')],check=True)
subprocess.run(['bash','-c','find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > ../init.cpio.gz'],cwd=root,check=True)
paths=[out/'parallel.cubin',root/'launch-reference',root/'recorder.so',out/'init.cpio.gz']
(out/'SHA256SUMS').write_text(''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f)+'\n' for f in paths))
print('PREFILL_MAPPED_DEBUG_READY',out)
