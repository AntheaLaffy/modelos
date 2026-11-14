#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exercise actual completion observers against timestamp/pending lifetimes."""
from pathlib import Path
import subprocess,tempfile
root=Path(__file__).resolve().parents[2]
source=(root/'serve/offload/prefill.c').read_text()
def function(name):
 start=source.index('static void '+name+'(');end=source.index('\n}',start)+2
 return source[start:end]+'\n'
prefix=r'''
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/offload/prefill-share.h"
#define PF_MEASURE 0
#define PF_SEM_G0 256
#define PF_SEM_G1 272
#define PF_SEM_WALL 288
#define MOS_PREFILL_LAYERS 48
#define READ_ONCE(x) (x)
static u32 errors,verbose;
#define pr_info(...) (++verbose)
#define pr_err(...) (++errors)
struct prefill_path {
 struct {void *cpu;} push;
 bool share_gpu_pending,share_wall_pending;
 u32 share_gpu_experts,share_gpu_layer,cpu_experts_layer;
 u32 share_wall_pending_set,share_wall_pending_arm,share_wall_layer,share_wall_streamed;
 struct prefill_share_gate share_gate;
 u64 share_cpu_ns[48],share_gpu_ns[48],share_c_ema,share_g_ema;
 u32 share_gpu_n[48];
 u64 table_dma_bytes,gemm_semaphore_bytes;u32 qmd_time_marks,ce_time_marks;u64 ple_wait_ns;u32 ple_gpu_polls;
 u32 cache_full_roots,cache_reused_roots,resident_chain_groups,serial_gemms,parallel_gemms,ring_release_count,ring_wait_count,pipelined_batches;u64 gemm_partial_bytes,gemm_partial_output_bytes;
 u64 upload_ns,post_ns,complete_wait_ns,cpu_work_ns,draft_ns,gpu_expert_ns,gpu_streamed;
 u64 share_gpu_first_ns,disk_experts,disk_input_bytes,disk_wait_ns;u32 disk_groups;
 u64 gpu_last_ns,wall_ns,paired_wall_ns,paired_gpu_ns;u32 paired_samples;
 u32 gpu_samples,gpu_invalid,wall_samples,wall_invalid,wall_shared,wall_gate_on;
};
struct joint_owner {struct prefill_path prefill;};
'''
main=r'''
int main(void) {
 u64 sem[64]={0};struct joint_owner owner={0};struct prefill_path *p=&owner.prefill;
 p->push.cpu=sem;p->share_gpu_pending=1;p->share_gpu_experts=2;p->share_gpu_layer=2;p->cpu_experts_layer=1;
 sem[(PF_SEM_G0+8)/8]=100;sem[(PF_SEM_G1+8)/8]=300;
 prefill_share_observe_gpu(&owner);prefill_share_observe_gpu(&owner);
 assert(p->gpu_samples==1 && p->gpu_expert_ns==200 && p->gpu_streamed==2);
 assert(p->share_gpu_n[2]==2 && p->share_g_ema==100 && !p->share_gpu_pending && !verbose);
 p->share_gate.first_layer1=1;p->share_wall_pending=1;p->share_wall_pending_arm=2;p->share_wall_layer=2;p->share_wall_streamed=2;
 sem[(PF_SEM_WALL+8)/8]=100;sem[(PF_SEM_WALL+24)/8]=300;
 prefill_share_observe_wall(&owner);prefill_share_observe_wall(&owner);
 assert(p->wall_samples==1 && p->wall_shared==1 && !p->wall_invalid && !verbose);
 assert(p->wall_ns==200 && p->paired_wall_ns==200 && p->paired_gpu_ns==200 && p->paired_samples==1);
 p->share_gpu_pending=1;sem[(PF_SEM_G1+8)/8]=100;
 prefill_share_observe_gpu(&owner);
 assert(p->gpu_invalid==1 && p->gpu_samples==1 && p->share_g_ema==100);
 p->share_wall_pending=1;sem[(PF_SEM_WALL+24)/8]=100;
 prefill_share_observe_wall(&owner);assert(p->wall_invalid==1 && errors==2);
 /* A disk epoch retains the actual first hardware timestamp in owner
  * metadata, while its old semaphore memory is legitimately cleared. */
 p->share_gpu_pending=1;p->share_gpu_first_ns=400;sem[(PF_SEM_G0+8)/8]=0;sem[(PF_SEM_G1+8)/8]=600;
 prefill_share_observe_gpu(&owner);assert(p->gpu_samples==2&&p->gpu_expert_ns==400);
 p->disk_experts=17;
 p->qmd_time_marks=140;p->ce_time_marks=46;
 p->cache_full_roots=49;p->cache_reused_roots=500;p->resident_chain_groups=99;
 p->ring_release_count=17;p->ring_wait_count=15;p->pipelined_batches=11;
 prefill_stage_reset(p);
 assert(!p->qmd_time_marks && !p->ce_time_marks && !p->disk_experts);
 assert(!p->cache_full_roots && !p->cache_reused_roots && !p->resident_chain_groups);
 assert(!p->ring_release_count && !p->ring_wait_count && !p->pipelined_batches);
 assert(!p->gpu_samples && !p->gpu_invalid && !p->wall_samples && !p->wall_invalid && !p->gpu_expert_ns);
 assert(!p->wall_ns && !p->paired_gpu_ns && !p->paired_wall_ns && !p->paired_samples);
 assert(p->share_g_ema==100 && p->share_gate.first_layer1==1); /* policy spans prompts */
 return 0;
}
'''
code=prefix+function('prefill_share_observe_gpu')+function('prefill_share_observe_wall')+function('prefill_stage_reset')+main
with tempfile.TemporaryDirectory(prefix='modelos-prefill-metrics-') as directory:
 binary=Path(directory)/'check'
 subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-I',str(root),'-x','c','-','-o',str(binary)],input=code,text=True,check=True)
 subprocess.run([str(binary)],check=True)
print('PASS actual timestamp observers: once-only accounting, invalid samples, quiet production, per-prompt reset')
