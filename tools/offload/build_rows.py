#!/usr/bin/env python3
"""Compile Strata's unmodified n-gram TU; retain only hash and IQ4_NL decoding."""
import fcntl,os,subprocess
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.paths import paths
code=Path(__file__).resolve().parents[2]/"serve/core";base=paths['offload_build'];source=paths['offload_source'];out=base/'cpu-ple';out.mkdir(parents=True,exist_ok=True)
(base/'tmp').mkdir(exist_ok=True)
with (base/'cpu-build.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 print('SOURCE_COMMIT',subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),flush=True)
 # Including the production TU makes its existing anonymous-namespace format
 # adapter available. No dequantizer or hash body is generated here.
 bridge=out/'bridge.cpp'
 qsa=(source/'src/kernels/cuda/qsa.cu').read_text();start=qsa.index('void qsa_step_fill(');begin=qsa.index('{',start);end=begin+1;depth=1
 while depth:depth+=(qsa[end]=='{')-(qsa[end]=='}');end+=1
 step=qsa[start:end]
 verify=(source/'src/core/verify.cpp').read_text()
 start=verify.index('    for (int t = 0; t < T; ++t) {',verify.index('void Verifier::stage_inputs('));end=verify.index('\n    *(volatile uint32_t*) h_seq_',start)
 token_loop=verify[start:end]
 start=verify.index('    h_commit_[0] = n_keep;',verify.index('bool Verifier::commit('));end=verify.index('    if (last_t_ == 1',start)
 commit_stage=verify[start:end]
 mtp=(source/'src/core/mtp.cpp').read_text()
 start=mtp.index('    auto put = ',mtp.index('bool MtpDrafter::draft('))
 end=mtp.index('    if (h_force_ != nullptr)',start)
 draft_stage=mtp[start:end]
 start=mtp.index('        for (int64_t i = 0; i < n; ++i)',mtp.index('bool MtpDrafter::prefill('))
 end=mtp.index('        if (pf_ring_.h2d',start)
 draft_prompt=mtp[start:end]
 coupled=(source/'include/strata/core/coupled_draft.hpp').read_text()
 start=coupled.index('inline int64_t coupled_draft_cell(')
 end=coupled.index('}',start)+1
 draft_cell=coupled[start:end]
 bridge.write_text('''#include "strata-ple.h"
#include "strata-mtp.h"
#include "src/kernels/ngram.cpp"
#include "strata/kernels/qsa.hpp"
namespace strata::kernels {
static void fail(const char *){__builtin_trap();}
'''+step+'''
}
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
extern "C" int mos_strata_token_stage(int *tokens,int *steps,int *positions,mos_u32 max_t,int token,mos_u64 pos,const mos_u64 *shape){
 if(!tokens || !steps || !positions || !shape || !max_t || max_t>8 || token<0 || pos>2147483646ULL || !shape[6])return -22;
 strata::kernels::QsaShapes s;
 s.n_head=shape[0];s.n_head_kv=shape[1];s.head_dim=shape[2];s.n_rot=shape[3];s.idx_n_head=shape[4];s.idx_dim=shape[5];s.idx_block=shape[6];s.idx_top_k=shape[7];s.page_size=shape[8];
 tokens[0]=token;
 strata::kernels::qsa_step_fill(steps,pos,s);
 // Verifier::stage_inputs' token-major host position arrays. Offsets use the
 // allocation's max_t, even when this graph consumes a single token.
 int *pk=positions+(size_t)max_t*s.n_head;
 int *pi=pk+(size_t)max_t*s.n_head_kv;
 for(int64_t h=0;h<s.n_head;h++)positions[h]=(int)pos;
 for(int64_t h=0;h<s.n_head_kv;h++)pk[h]=(int)pos;
 for(int64_t h=0;h<s.idx_n_head;h++)pi[h]=(int)pos;
 return 0;
}
'''+'''
extern "C" int mos_strata_tokens_stage(int *h_tok_,int *h_step_,int *h_pos_,mos_u32 max_t_,const int *tokens,mos_u32 T,mos_u64 pos0,const mos_u64 *shape){
 using namespace strata::kernels;
 if(!h_tok_ || !h_step_ || !h_pos_ || !tokens || !shape || !T || T>max_t_ || pos0+T>2147483646ULL)return -22;
 QsaShapes s;s.n_head=shape[0];s.n_head_kv=shape[1];s.head_dim=shape[2];s.n_rot=shape[3];s.idx_n_head=shape[4];s.idx_dim=shape[5];s.idx_block=shape[6];s.idx_top_k=shape[7];s.page_size=shape[8];
 struct {int64_t n_head,n_head_kv,idx_q_heads;} g{s.n_head,s.n_head_kv,s.idx_n_head};
 int *pk=h_pos_+(size_t)max_t_*g.n_head;int *pi=pk+(size_t)max_t_*g.n_head_kv;
'''+token_loop+'''
 return 0;
}
extern "C" int mos_strata_rows_stage(int *h_tok_,int *h_step_,int *h_pos_,mos_u32 max_t_,const int *tokens,mos_u32 T,const mos_u64 *rpos,const mos_u64 *shape){
 using namespace strata::kernels;
 if(!h_tok_ || !h_step_ || !h_pos_ || !tokens || !rpos || !shape || !T || T>max_t_)return -22;
 for(mos_u32 t=0;t<T;t++)if(rpos[t]>2147483646ULL)return -22;
 QsaShapes s;s.n_head=shape[0];s.n_head_kv=shape[1];s.head_dim=shape[2];s.n_rot=shape[3];s.idx_n_head=shape[4];s.idx_dim=shape[5];s.idx_block=shape[6];s.idx_top_k=shape[7];s.page_size=shape[8];
 struct {int64_t n_head,n_head_kv,idx_q_heads;} g{s.n_head,s.n_head_kv,s.idx_n_head};
 int *pk=h_pos_+(size_t)max_t_*g.n_head;int *pi=pk+(size_t)max_t_*g.n_head_kv;
'''+token_loop.replace('pos0 + t','rpos[t]')+'''
 return 0;
}
extern "C" int mos_strata_commit_stage(int *h_commit_,mos_u32 max_t_,mos_u32 n_keep,mos_u64 last_pos0_){
 if(!h_commit_ || !n_keep || n_keep>max_t_ || last_pos0_+n_keep>2147483646ULL)return -22;
'''+commit_stage+'''
 return 0;
}
'''+draft_cell+'''
extern "C" int mos_mtp_stage(const mos_mtp_inputs *b,const int *tokens,
 mos_u32 rows,mos_u32 kept,mos_u64 p,mos_u32 draft_steps){
 if(!b || !tokens || !kept || kept>rows || rows>b->max_rows ||
    !b->heads || !b->tokens || !b->steps || !b->positions || !b->row || !b->drafts ||
    draft_steps>=b->max_rows || p>=b->context || rows>b->context-p ||
    draft_steps>b->context-p-(kept-1) || p>2147483646ULL-rows ||
    draft_steps>2147483646ULL-p-(kept-1) ||
    b->token_bytes<(mos_u64)rows*4 || b->step_bytes<(mos_u64)b->max_rows*2*16 ||
    b->position_bytes<(mos_u64)b->max_rows*2*b->heads*4 || b->row_bytes<8 ||
    b->draft_bytes<(mos_u64)draft_steps*4 || (b->force_bytes&&(!b->force || b->force_bytes%4)))return -22;
 int *h_tok_=b->tokens,*h_step_=b->steps,*h_pos_=b->positions;
 int *h_row_=b->row,*h_out_=b->drafts;
 const int64_t NH=b->heads;
 // Strata's draft(T, tokens, p, a): catch-up over T window rows, chain from row a.
 const int T=rows,a=kept-1,max_t_=b->max_rows,max_steps=draft_steps;
'''+draft_stage+'''
 for(mos_u64 j=0;j<b->force_bytes/sizeof(int);j++)b->force[j]=-1;
 __atomic_thread_fence(__ATOMIC_RELEASE);return 0;
}
extern "C" int mos_mtp_prompt_stage(const mos_mtp_inputs *b,const int *next_tokens,
 mos_u32 rows,mos_u64 cell0){
 if(!b || !next_tokens || !rows || rows>b->max_rows || !b->heads ||
    !b->tokens || !b->steps || !b->positions || cell0>=b->context || rows>b->context-cell0 ||
    cell0>2147483646ULL-rows || b->token_bytes<(mos_u64)rows*4 ||
    b->step_bytes<(mos_u64)rows*16 || b->position_bytes<(mos_u64)rows*b->heads*4)return -22;
 int32_t *tk=b->tokens,*stp=b->steps,*ps=b->positions;
 const int64_t n=rows,NHp=b->heads;
'''+draft_prompt+'''
 __atomic_thread_fence(__ATOMIC_RELEASE);return 0;
}
''')
 flags=['-std=c++20','-O3','-DNDEBUG','-mavx2','-mfma','-mf16c','-mbmi2','-mno-red-zone','-mcmodel=kernel','-fno-pic','-fno-pie','-fno-rtti','-fno-stack-protector','-fno-asynchronous-unwind-tables','-fno-unwind-tables','-ffunction-sections','-fdata-sections']
 obj=out/'bridge.o';linked=out/'ple.o'
 subprocess.run(['g++',*flags,'-I'+str(code),'-I'+str(source),'-I'+str(source/'include'),'-c',str(bridge),'-o',str(obj)],env=dict(os.environ,TMPDIR=str(base/'tmp')),check=True)
 # The production TU's FP8 lookup constructor is unrelated to these roots.
 # Removing its initializer reference lets section GC discard it and all
 # process-only file/thread/table methods. IQ4_NL has no runtime initializer.
 subprocess.run(['objcopy','--remove-section=.init_array','--remove-section=.init_array.*',str(obj)],check=True)
 subprocess.run([str(paths['toolchain']/'usr/lib/llvm-19/bin/ld.lld'),'-r','--gc-sections','-u','mos_strata_ple_rows','-u','mos_strata_ple_decode_iq4','-u','mos_strata_token_stage','-u','mos_strata_tokens_stage','-u','mos_strata_rows_stage','-u','mos_strata_commit_stage','-u','mos_mtp_stage','-u','mos_mtp_prompt_stage',str(obj),'-o',str(linked)],check=True)
 undefined=subprocess.check_output(['nm','-u',str(linked)],text=True)
 print('ROW_LINK_OBSERVATION',undefined,flush=True)
 sections=subprocess.check_output(['readelf','-SW',str(linked)],text=True)
 print('ROW_SECTION_OBSERVATION',[s for s in ('.init_array','.tbss','.tdata') if s in sections],flush=True)
 print('STRATA_PRODUCTION_PLE_BUILT',linked,flush=True)
