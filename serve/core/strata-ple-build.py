#!/usr/bin/env python3
"""Compile Strata's unmodified n-gram TU; retain only hash and IQ4_NL decoding."""
import fcntl,os,subprocess
from pathlib import Path
code=Path(__file__).resolve().parent;base=Path('/workspaces/build/core-strata');source=base/'source';out=base/'cpu-ple';out.mkdir(exist_ok=True)
with (base/'cpu-build.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()=='586dc5e4611bee21b695098921807b71bb4785b3'
 # Including the production TU makes its existing anonymous-namespace format
 # adapter available. No dequantizer or hash body is generated here.
 bridge=out/'bridge.cpp'
 bridge.write_text('''#include "strata-ple.h"
#include "src/kernels/ngram.cpp"
extern "C" int mos_strata_ple_rows(const int *tokens,int *prev,mos_u32 count,mos_u32 *rows){
 if(!tokens || !prev || !rows || !count || count>8)return -22;
 const auto c=strata::kernels::ple_artifact_consts();
 // Verifier::run's existing host history loop, oldest predecessor first.
 for(unsigned t=0;t<count;t++){
  strata::kernels::ngram_rows(tokens+t,prev,1,c,rows+t*16);
  prev[0]=prev[1];prev[1]=tokens[t];
 }
 return 0;
}
extern "C" void mos_strata_ple_decode_iq4(const unsigned char *row,float *out){
 strata::kernels::iq4nl_dequant_row(row,out);
}
''')
 flags=['-std=c++20','-O3','-DNDEBUG','-mavx2','-mfma','-mf16c','-mbmi2','-mno-red-zone','-mcmodel=kernel','-fno-pic','-fno-pie','-fno-rtti','-fno-stack-protector','-fno-asynchronous-unwind-tables','-fno-unwind-tables','-ffunction-sections','-fdata-sections']
 obj=out/'bridge.o';linked=out/'ple.o'
 subprocess.run(['g++',*flags,'-I'+str(code),'-I'+str(source),'-I'+str(source/'include'),'-c',str(bridge),'-o',str(obj)],env=dict(os.environ,TMPDIR=str(base/'tmp')),check=True)
 # The production TU's FP8 lookup constructor is unrelated to these roots.
 # Removing its initializer reference lets section GC discard it and all
 # process-only file/thread/table methods. IQ4_NL has no runtime initializer.
 subprocess.run(['objcopy','--remove-section=.init_array','--remove-section=.init_array.*',str(obj)],check=True)
 subprocess.run(['/workspaces/serve/toolchain/usr/lib/llvm-19/bin/ld.lld','-r','--gc-sections','-u','mos_strata_ple_rows','-u','mos_strata_ple_decode_iq4',str(obj),'-o',str(linked)],check=True)
 undefined=subprocess.check_output(['nm','-u',str(linked)],text=True)
 assert {line.split()[-1] for line in undefined.splitlines()}<={'memcpy','memset'},undefined
 sections=subprocess.check_output(['readelf','-SW',str(linked)],text=True)
 assert all(s not in sections for s in ('.init_array','.tbss','.tdata'))
 print('STRATA_PRODUCTION_PLE_BUILT',linked,flush=True)
