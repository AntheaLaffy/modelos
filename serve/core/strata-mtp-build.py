#!/usr/bin/env python3
"""Link the pinned engine's MTP host staging and exact-match acceptance loops.

This is preparation for captured MTP graph admission, not a native MTP result.
No graph, draft, activation or arithmetic kernel is generated here.
"""
import fcntl,os,subprocess
from pathlib import Path

code=Path(__file__).resolve().parent
base=Path('/workspaces/build/core-strata');source=Path('/workspaces/modelos/baselines/strata')
out=base/'cpu-mtp';out.mkdir(exist_ok=True)
with (base/'cpu-build.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()=='586dc5e4611bee21b695098921807b71bb4785b3'
 mtp=(source/'src/core/mtp.cpp').read_text()
 start=mtp.index('    auto put =',mtp.index('bool MtpDrafter::draft('))
 end=mtp.index('    std::atomic_thread_fence',start)
 stage=mtp[start:end]
 # The original put loop refers to the drafter's NH local and max_t_ member.
 # Both are supplied from the Image's typed geometry at its admission boundary.
 start=mtp.index('        for (int t = 0; t < T; ++t) {',mtp.index('bool MtpDrafter::prefill('))
 end=mtp.index('        if (cudaMemcpyAsync(Rin_',start)
 prefill=mtp[start:end]
 helper=(source/'include/strata/core/coupled_draft.hpp').read_text()
 cell=next(line for line in helper.splitlines() if line.startswith('STRATA_COUPLED_HD inline int64_t coupled_draft_cell('))
 cell=cell.removeprefix('STRATA_COUPLED_HD ')
 generate=(source/'src/program/generate.cpp').read_text()
 start=generate.index('                int a = merged ? T - 1 : 0;')
 end=generate.index('                if (from_sfx)',start)
 accept=generate[start:end]
 bridge=out/'bridge.cpp'
 bridge.write_text('''#include "strata-mtp.h"
#include <cstdint>
#include <cstddef>
'''+cell+'''
extern "C" int mos_strata_mtp_stage(int *h_tok_,int *h_step_,int *h_pos_,int *h_row_,int *h_out_,int *h_force_,mos_u32 max_t_,mos_u32 n_head,const int *tokens,mos_u32 T,mos_u64 p,mos_u32 a,mos_u32 max_steps){
 if(!h_tok_ || !h_step_ || !h_pos_ || !h_row_ || !h_out_ || !tokens || !T || T>max_t_ || max_t_>8 || !n_head || n_head>128 || a>=T || max_steps>=max_t_ || p+max_t_*2>2147483646ULL)return -22;
 const int64_t NH=n_head;
'''+stage+'''
 return 0;
}
extern "C" int mos_strata_mtp_prefill_stage(int *h_tok_,int *h_step_,int *h_pos_,mos_u32 n_head,const int *next_tokens,mos_u32 T,mos_u64 cell0){
 if(!h_tok_ || !h_step_ || !h_pos_ || !next_tokens || !T || T>8 || !n_head || n_head>128 || cell0+T>2147483646ULL)return -22;
 struct Geometry {int64_t n_head;} geometry{n_head};const Geometry *g_=&geometry;
 const int64_t c=0;
'''+prefill+'''
 return 0;
}
extern "C" int mos_strata_mtp_accept(const int *window,const int *outv,mos_u32 T,mos_u32 merged){
 if(!window || !outv || !T || T>8 || merged>1)return -22;
'''+accept+'''
 return a;
}
''')
 flags=['-std=c++20','-O3','-DNDEBUG','-mavx2','-mfma','-mf16c','-mbmi2','-mno-red-zone','-mcmodel=kernel','-fno-pic','-fno-pie','-fno-exceptions','-fno-rtti','-fno-stack-protector','-fno-asynchronous-unwind-tables','-fno-unwind-tables','-ffunction-sections','-fdata-sections']
 obj=out/'mtp.o'
 subprocess.run(['g++',*flags,'-I'+str(code),'-c',str(bridge),'-o',str(obj)],env=dict(os.environ,TMPDIR=str(base/'tmp')),check=True)
 undefined=subprocess.check_output(['nm','-u',str(obj)],text=True)
 assert {line.split()[-1] for line in undefined.splitlines()}<={'memcpy','memset'},undefined
 sections=subprocess.check_output(['readelf','-SW',str(obj)],text=True)
 assert all(s not in sections for s in ('.init_array','.tbss','.tdata'))
 print('STRATA_PRODUCTION_MTP_HOST_BUILT',obj,'host staging only; captured graph admission and native MTP gate pending',flush=True)
