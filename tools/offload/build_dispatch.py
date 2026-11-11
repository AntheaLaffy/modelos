#!/usr/bin/env python3
"""Compile pinned production dispatch with Instance/thread/FPU adapters.

The routing/grouping body is copied verbatim except Instance-owned replacements
for TLS scratch and the inapplicable disk-source statistics cast. No compute
source or arithmetic is generated. This does not build a complete LLM Engine.
"""
import argparse,fcntl,os,subprocess
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.paths import paths
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--end-marker',type=Path);args=p.parse_args()
base=paths['offload_build'];source=paths['offload_source'];code=Path(__file__).resolve().parents[2]/"serve/core"
out=base/'cpu-dispatch';out.mkdir(parents=True,exist_ok=True)
repo=code.parents[1];ok=False
try:
 subprocess.run(['python3',str(Path(__file__).resolve().parents[2]/'tools/offload/build_math.py')],check=True)
 with (base/'cpu-build.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  print('STRATA_SOURCE_COMMIT', subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(), flush=True)
  text=(source/'src/core/expert_source.cpp').read_text()
  def function(text,signature):
   start=text.index(signature);begin=text.index('{',start);depth=1;at=begin+1
   # Pinned functions have balanced braces in their comments/string literals.
   while depth:depth+=(text[at]=='{')-(text[at]=='}');at+=1
   return text[start:at]
  body=function(text,'void expert_pool_dispatch_multi(')
  for old,new in (
   ('static thread_local std::string remote_error;','std::string &remote_error=mos_dispatch_scratch(d).remote_error;'),
   ('static thread_local std::vector<int64_t> miss;','std::vector<int64_t> &miss=mos_dispatch_scratch(d).miss;'),
   ('static thread_local std::vector<uint8_t> mstate;','std::vector<uint8_t> &mstate=mos_dispatch_scratch(d).mstate;'),
   ('dynamic_cast<const FileExpertSource*>(d.src)','nullptr')):
   print('DISPATCH_ADAPTATION',old,body.count(old),flush=True);body=body.replace(old,new)
  prefix=text[:text.index('namespace strata::core {')].replace('#include "strata/artifact/gguf_reader.hpp"','')
  scratch='struct MosDispatchScratch {std::string remote_error;std::vector<int64_t> miss;std::vector<uint8_t> mstate;};\nMosDispatchScratch &mos_dispatch_scratch(ExpertDispatch &);\n'
  functions=[function(text,x) for x in ('bool ExpertSource::copy_blob(','bool ExpertSource::copy_blobs(','bool ExpertDispatch::fetch_can(','int tail_skip_rank(')]
  fragment=prefix+'namespace strata::core {\n'+scratch+'\nconstexpr int64_t kMaxWindowEntries=128;\nnamespace {std::atomic<int> g_tail_skip_rank{-1};}\n'+'\n'.join(functions)+'\n'+body+'\n}\n'
  generated=out/'production-dispatch.cpp';generated.write_text(fragment)
  subprocess.run(['python3',str(Path(__file__).resolve().parents[2]/'tools/offload/row_pool.py'),'--source',str(source),'--out',str(out/'production-row-pool.hpp')],check=True)
  flags=['-std=c++20','-O3','-DNDEBUG','-mavx2','-mfma','-mf16c','-mbmi2','-mno-red-zone','-mcmodel=kernel','-fno-pic','-fno-pie','-fno-exceptions','-fno-rtti','-fno-stack-protector','-fno-asynchronous-unwind-tables','-fno-unwind-tables','-ffunction-sections','-fdata-sections']
  includes=[source/'include',paths['llama_source']/'ggml/include',paths['cuda']/'include',code,out]
  objects=[]
  for path,name in ((generated,'production-dispatch'),(code/'strata-dispatch.cpp','dispatch-runtime')):
   obj=out/(name+'.o');subprocess.run(['g++',*flags,*('-I'+str(x) for x in includes),'-c',str(path),'-o',str(obj)],check=True);objects.append(obj)
  linked=out/'dispatch.o'
  subprocess.run([str(paths['toolchain']/'usr/lib/llvm-19/bin/ld.lld'),'-r','--gc-sections','-u','mos_dispatch_publish_placement','-u','mos_strata_dispatch_phase_rows','-u','mos_strata_dispatch_create','-u','mos_strata_dispatch_cpu','-u','mos_strata_dispatch_run','-u','mos_strata_dispatch_marks','-u','mos_strata_dispatch_destroy',*(str(o) for o in objects),'-o',str(linked)],check=True)
  # Namespace process ABI adapters so this object never overrides another
  # engine's C++ runtime, either in the Linux control or in a native Image.
  symbols={line.split()[0] for line in subprocess.check_output(['nm','-P',str(linked)],text=True).splitlines() if line.split()}
  rename={}
  for name in symbols:
   if name.startswith(('_Zn','_Zd','_ZSt','_ZNSt18condition_variable','_ZNSt6chrono')) or name in ('getenv','fprintf','fflush','stderr','pthread_cond_destroy','__cxa_pure_virtual'):
    rename[name]='mos_strata_dispatch_abi_'+name
  rename.update({n:'mos_strata_'+n.lstrip('_') for n in ('__cxa_guard_acquire','__cxa_guard_release','__cxa_guard_abort')})
  rename.update({'strtol':'mos_strata_strtol','__isoc23_strtol':'mos_strata_strtol','atoi':'mos_strata_atoi'})
  subprocess.run(['objcopy',*sum((['--redefine-sym',k+'='+v] for k,v in rename.items() if k in symbols),[]),str(linked)],check=True)
  undefined=subprocess.check_output(['nm','-uC',str(linked)],text=True)
  cpu_symbols={line.split()[0] for line in subprocess.check_output(['nm','-P',str(paths['offload_build']/'cpu-production/production.o')],text=True).splitlines() if len(line.split())>1 and line.split()[1]!='U'}
  unresolved={line.split()[-1] for line in subprocess.check_output(['nm','-u',str(linked)],text=True).splitlines()}
  allowed={'memcpy','memmove','memset','mos_strata_tier_expert','mos_strata_cxa_guard_acquire','mos_strata_cxa_guard_release','mos_strata_cxa_guard_abort','mos_strata_strtol'}
  print('DISPATCH_LINK_OBSERVATION',sorted(unresolved-cpu_symbols-allowed),flush=True)
  sections=subprocess.check_output(['readelf','-SW',str(linked)],text=True)
  print('DISPATCH_TLS_OBSERVATION','.tbss' in sections or '.tdata' in sections,flush=True)
  (out/'undefined.txt').write_text(undefined)
  print('STRATA_PRODUCTION_DISPATCH_BUILT',linked,'\n'+undefined,flush=True)
  ok=True
finally:
 if args.end_marker:
  import json
  temporary=args.end_marker.with_suffix('.new');temporary.write_text(json.dumps(dict(returncode=0 if ok else 1))+'\n');temporary.replace(args.end_marker)
