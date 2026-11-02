"""AOT DPS batch variants; reference checkout and accepted B1 source stay intact."""
import argparse,hashlib,json,shutil,subprocess,difflib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--name',default='paged-tma');p.add_argument('--native-copy',action='store_true');p.add_argument('--contiguous',action='store_true');p.add_argument('--device-table',action='store_true');p.add_argument('--profile',action='store_true');a=p.parse_args()
repo=Path(__file__).resolve().parents[2];base=Path('/workspaces/megakernel/batch');out=base/a.name;out.mkdir(parents=True,exist_ok=True)
up=Path('/workspaces/megakernel/optimization/sources/parallel-prefill-v3/cuda')
s=(up/'qwen_dps_megakernel.cu').read_text();original=s
parent=json.loads((repo/'docs/megakernel/optimization/parallel-prefill-v3/result.json').read_text())
assert hashlib.sha256(s.encode()).hexdigest()==parent['kernel_source_sha256']
reference='/workspaces/megakernel/qwen5090'
assert subprocess.check_output(['git','-C',reference,'rev-parse','HEAD'],text=True).strip()=='5bb05f54c1339a8d1ccc8968ca2278772f38b120'
subprocess.run(['git','-C',reference,'diff','--quiet','HEAD','--'],check=True)
s=s[:s.index('struct DeviceCaps')]+'\n} // namespace qwen\n'
s=s.replace('    Params *prefill_params;','    const int *block_table;\n    int pool_pages, work_count, work_serial;\n    Params *work_params;\n    Params *prefill_params;')
needle='// Shared memory that does not depend on the weight format.'
helper='''__device__ __forceinline__ half *kv_address(const Params &p, bool value,int layer,int h,int pos) {
    half *pool=value?p.v_cache:p.k_cache;
    if(!p.block_table)return pool+((size_t)layer*NKV+h)*p.max_seq*HD+(size_t)pos*HD;
    return pool+((size_t)layer*p.pool_pages+p.block_table[pos])*NKV*HD+h*HD;
}
'''
s=s.replace(needle,helper+'\n'+needle)
s=s.replace('p.k_cache+((size_t)T.layer*NKV+h)*p.max_seq*HD+(size_t)pos*HD','kv_address(p,false,T.layer,h,pos)')
s=s.replace('p.v_cache+((size_t)T.layer*NKV+h)*p.max_seq*HD+(size_t)pos*HD','kv_address(p,true,T.layer,h,pos)')
s=s.replace('    half *kc = p.k_cache + ((size_t)T.layer * NKV + h) * p.max_seq * HD;\n    half *vc = p.v_cache + ((size_t)T.layer * NKV + h) * p.max_seq * HD;','')
s=s.replace('kc[(size_t)pos * HD + lane + 32 * i]','kv_address(p,false,T.layer,h,pos)[lane+32*i]')
s=s.replace('vc + (size_t)pos * HD','kv_address(p,true,T.layer,h,pos)')
s=s.replace('kc + (size_t)t * HD','kv_address(p,false,T.layer,h,t)').replace('vc + (size_t)t * HD','kv_address(p,true,T.layer,h,t)')
old='''        const int slot=Prefill?work.tile_idx%root.prefill_count:0;
        const int ticket=Prefill?work.tile_idx/root.prefill_count:work.tile_idx;
        const Params &p=Prefill?root.prefill_params[slot]:root;
        if constexpr(Prefill)if(ticket>=p.total_tiles)continue;'''
new='''        const int unit=Prefill?T_STEP+T_LM:T_STEP+T_LM;
        const int slot=root.work_serial?work.tile_idx/unit:work.tile_idx%root.work_count;
        const int ticket=root.work_serial?work.tile_idx%unit:work.tile_idx/root.work_count;
        const Params &p=root.work_params[slot];
        if(ticket>=p.total_tiles)continue;'''
assert s.count(old)==2;s=s.replace(old,new)
old='''            if constexpr(Prefill){
                if(S.c.slot_tag!=slot){
                    S.c.slot_tag=slot;S.c.x_tag=-1;
                    for(int c=0;c<C_NUM;++c)S.c.dep_seen[c]=0;
                }
                if(T.phase==PH_ATTN){'''
new='''            if(S.c.slot_tag!=slot){
                S.c.slot_tag=slot;S.c.x_tag=-1;
                for(int c=0;c<C_NUM;++c)S.c.dep_seen[c]=0;
            }
            if constexpr(Prefill){
                if(T.phase==PH_ATTN){'''
assert s.count(old)==1;s=s.replace(old,new)
s=s.replace('(Prefill?p.prefill_count*(T_STEP+T_LM):p.total_tiles), p.sched_mode','p.work_count*(T_STEP+T_LM), p.sched_mode')
# The old scalar entry is not exported by this adapter; retain its checked math.
s=s[:s.index('__device__ void prefill_barrier')]+ '\n} // namespace qwen\n'
s+='\n#define DB_PAGED '+str(int(not a.contiguous))+'\n#define DB_DEVICE_TABLE '+str(int(a.device_table))+'\n#define DB_PROFILE '+str(int(a.profile))+'\n'+(repo/'serve/megakernel/dps-batch.cuh').read_text()
(out/'parallel.cu').write_text(s)
for name in ('dps_arch.cuh','dps_scheduler.cuh','qwen_dps.h'):
 text=(up/name).read_text()
 if name=='dps_arch.cuh' and a.native_copy:
  text=text.replace('(__CUDA_ARCH__ >= 900)','(__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ < 1200)').replace('(__CUDA_ARCH__ >= 1000)','(__CUDA_ARCH__ >= 1000) && (__CUDA_ARCH__ < 1200)')
 (out/name).write_text(text)
for name in ('batch-protocol.h','l1-model-format.h'):shutil.copyfile(repo/'serve/megakernel'/name,out/name)
cuda=Path('/workspaces/build/perf/cuda/nvidia/cu13')
cmd=[str(cuda/'bin/nvcc'),'--cubin','-arch=sm_120a','-std=c++20','-O3','--expt-relaxed-constexpr','--ptxas-options=-v','-DDPS_RING_BYTES=65536','-DDPS_SSTAGES=1','-DDPS_TRACE=0',str(out/'parallel.cu'),'-o',str(out/'parallel.cubin')]
run=subprocess.run(cmd,capture_output=True,text=True);(out/'build.log').write_text(run.stdout+run.stderr);run.check_returncode()
config=dict(name=a.name,native_copy=a.native_copy,paged=not a.contiguous,device_table=a.device_table,profile=a.profile,sm_count=170,threads=320,dynamic_shared_bytes=81920,weight_stages=2,stage_bytes=32768,scheduler_stages=1,clc=False,cluster=1,source_sha256=hashlib.sha256(s.encode()).hexdigest(),cubin_sha256=hashlib.file_digest((out/'parallel.cubin').open('rb'),'sha256').hexdigest(),command=cmd)
(out/'config.json').write_text(json.dumps(config,indent=2)+'\n');print('BATCH_BUILT',config,flush=True)
