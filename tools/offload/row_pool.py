#!/usr/bin/env python3
"""Copy Strata's native row-phase planner and native drain branch, not kernels.

Source: sergqwer/strata-nvfp4 586dc5e, MIT license.

The source phase boundaries, row partition and quantization order are retained.
Kernel threads replace the process pool's phase publication. The unused Q2_0
G/U and rotated formats are rejected by the existing Image admission contract.
"""
import argparse
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
s=(a.source/'src/kernels/cpu/pool.cpp').read_text();header=(a.source/'include/strata/kernels/cpu/pool.hpp').read_text()
def function(signature):
 start=s.index(signature);begin=s.index('{',start);at=begin+1;depth=1
 while depth:depth+=(s[at]=='{')-(s[at]=='}');at+=1
 return s[start:at]
planner=function('int ExpertPool::phase_tasks(').replace('ExpertPool::','MosNativePool::')
run=function('void ExpertPool::run_split_multi_native(').replace('ExpertPool::','MosNativePool::')
start=s.index('            const int per = mode_ == 5 ?');end=s.index('\n        } else {\n            // plan v0.3 P6: an equal range',start)
task=s[start:end]
# This branch handles a different, unsupported GU format. Keeping its TLS
# buffers in a kernel-only Image would be wrong even though it is unreachable.
lo=task.index('                if (mode_ == 5 && q2_native_kernels(nfmt->gu_type)) {');hi=task.index('                } else if (mode_ == 5) {',lo)
task=task[:lo]+'                if(q2_native_kernels(nfmt->gu_type))mos_dispatch_fatal("Q2_0 GU outside admitted IQ Image");\n                if (mode_ == 5) {'+task[hi+len('                } else if (mode_ == 5) {'):]
print('ROW_POOL_TLS_OBSERVATION','thread_local' in task,flush=True)
lo=header.index('    struct SplitBufMulti {');hi=header.index('\n    const NativeFmt* nfmt_',lo)
buffer=header[lo:hi]
text='''// SPDX-License-Identifier: MIT
// Strata (sergqwer/strata-nvfp4 586dc5e), production host scheduling.
// Generated from pinned production pool.cpp/pool.hpp outside Git.
namespace strata::kernels::cpu {
class MosNativePool {
public:
 int tasks_=0,n_=0;bool host_works_=false;
 int mode_=0,mtasks_=1;int64_t mrows_=0;
 ExpertJobMulti *mjobs_=nullptr;const NativeFmt *nfmt_=nullptr;
'''+buffer+'''
 std::vector<SplitBufMulti> split_multi_;
 static constexpr int kMaxSplitMulti=ExpertPool::kMaxSplitMulti;
 double ms_multi_gu=0,ms_multi_q=0,ms_multi_down=0,ms_drain_=0;int64_t multi_bytes=0;
 explicit MosNativePool(int workers):n_(workers),split_multi_(kMaxSplitMulti){}
 int phase_tasks(int64_t)const;void run_phase(int,int);
 void run_split_multi_native(const NativeFmt&,ExpertJobMulti*,int);
 int task(uint32_t i){
'''+task+'''
 return 0;
 }
 static int task_entry(void *context,mos_u32 i){return ((MosNativePool *)context)->task(i);}
};
'''+planner+'\n'+run+'\n}\n'
a.out.write_text(text)
