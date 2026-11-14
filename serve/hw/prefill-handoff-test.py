#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU liveness regression for the actual Flash CPU/CE handoff function.

Model one submitted run containing previous-layer CPU Experts and next-layer
route readback. The new readback cannot finish before CPU releases X. This
executes the real host function against asynchronous API doubles; no GPU code.
"""
from pathlib import Path
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[1] / 'offload/prefill.c').read_text()
start = source.index('static int prefill_submit(struct joint_owner *o) {')
end = source.index('\n}', start) + 2
function = source[start:end]

prefix = r'''
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
typedef uint32_t u32; typedef uint64_t u64; typedef uint8_t u8;
#define PF_MEASURE 0
#define PF_WAIT_NS (20ULL*1000000000ULL)
#define PF_SEM_D 0
#define PF_SEM_C 16
#define PF_SEM_H 52
#define MOS_PREFILL_LAYERS 48
#define READ_ONCE(x) (x)
#define pr_err(...) ((void)0)
struct prefill_path {
 struct {u32 count,*last;} run;
 u32 copies,stamp_armed,stamp_n,**stamp_q;
 struct {u64 va;} stamp;
 u64 ticket,cticket,upload_ticket;u32 cpu_n_tasks,use_cc,cwords;
 struct {void *cpu;} push;
 u32 d_value,c_value;
 u64 wait_ns,runs,run_us[64],run_mb[64],copy_bytes,last_bytes,copy_count;
 u64 upload_ns,post_ns,complete_wait_ns;
 u64 share_last_copies,share_gpu_ns[48],share_gpu_n[48];u32 walk_layer;
};
struct fixture_ce {int channel;};
struct joint_owner {struct prefill_path prefill;struct fixture_ce copy_transfer,upload_transfer;};
static void *mos_ce_transfer_channel(struct fixture_ce *t){return &t->channel;}
static u32 sem[32],need_cpu,cpu_done,waits,hold_readback,posted;
static u64 ticks;
static int copy_result=1,upload_result=1;static u32 copy_polls,upload_polls,use_upload;
static u64 role_now_ns(void) {return ticks++*1000000000ULL;}
static int prefill_run_copy(struct joint_owner *o) {(void)o;return 0;}
static int prefill_run_post(struct joint_owner *o) {
 posted=1;o->prefill.ticket=11;
 /* H refers to the NEXT route. Its transfer follows the previous CPU join. */
 sem[PF_SEM_H/4]=(need_cpu||hold_readback)?0:1;
 if(o->prefill.use_cc)o->prefill.cticket=7;
 if(use_upload)o->prefill.upload_ticket=8;return 0;
}
static int prefill_cpu_run(struct joint_owner *o) {
 /* PREVIOUS hmix was fenced before these tasks were constructed. */
 cpu_done=1;o->prefill.cpu_n_tasks=0;
 /* X now permits combine/next route and its new D2H to finish. */
 if(!hold_readback)sem[PF_SEM_H/4]=1;return 0;
}
static int prefill_wait(struct joint_owner *o,u64 ticket,u64 timeout) {
 (void)o;(void)ticket;(void)timeout;waits++;
 if(posted && ((need_cpu && !cpu_done)||hold_readback))return -ETIMEDOUT;
 return 0;
}
static void prefill_share_observe_gpu(struct joint_owner *o) {(void)o;}
static void prefill_share_observe_wall(struct joint_owner *o) {(void)o;}
static int mos_native_poll(void *channel,u64 ticket) {(void)channel;if(ticket==8){upload_polls++;return upload_result;}if(ticket!=7)return -EINVAL;copy_polls++;return copy_result;}
'''
main = r'''
int main(void) {
 /* Wall-start marker closed the route chain. It still must be posted. */
 {
  struct joint_owner owner={0};struct prefill_path *p=&owner.prefill;
  p->d_value=1;p->push.cpu=sem;need_cpu=hold_readback=waits=posted=0;
  if(prefill_submit(&owner)||waits!=2)return 1;
 }
 for(need_cpu=0;need_cpu<=1;need_cpu++) {
  struct joint_owner owner={0};struct prefill_path *p=&owner.prefill;
  memset(sem,0,sizeof(sem));sem[PF_SEM_H/4]=1;
  ticks=waits=cpu_done=posted=copy_polls=0;
  p->run.count=1;p->cpu_n_tasks=need_cpu;p->push.cpu=sem;p->use_cc=1;p->cwords=1;
  int rc=prefill_submit(&owner);
  if(rc || waits!=1 || (need_cpu&&!cpu_done) || p->cticket || copy_polls!=1) {
   fprintf(stderr,"FAIL handoff: need_cpu=%u status=%d wait_calls=%u cpu_done=%u copy_pending=%u\n",
    need_cpu,rc,waits,cpu_done,p->cticket!=0);return 1;
  }
 }
 /* A real readback timeout must survive the later host return path. */
 {
  struct joint_owner owner={0};struct prefill_path *p=&owner.prefill;
  memset(sem,0,sizeof(sem));ticks=waits=cpu_done=posted=0;
  need_cpu=hold_readback=1;p->run.count=1;p->cpu_n_tasks=1;p->push.cpu=sem;
  int rc=prefill_submit(&owner);
  if(rc!=-ETIMEDOUT || !cpu_done || p->ticket!=11) {
   fprintf(stderr,"FAIL timeout preservation: status=%d cpu_done=%u\n",rc,cpu_done);return 1;
  }
 }
 /* A terminal compute receipt contradicting a pending copy retains its
  * ticket and fails immediately, with no second host wait. */
 {
  struct joint_owner owner={0};struct prefill_path *p=&owner.prefill;
  need_cpu=hold_readback=copy_polls=0;copy_result=0;
  p->run.count=1;p->push.cpu=sem;p->use_cc=1;
  int rc=prefill_submit(&owner);
  if(rc!=-EUCLEAN||p->cticket!=7||copy_polls!=1 )return 1;
  copy_result=1;
 }
 /* The second CE's credit also retires once, never via another wait. */
 {
  struct joint_owner owner={0};struct prefill_path *p=&owner.prefill;
  use_upload=1;upload_result=0;upload_polls=copy_polls=0;waits=0;
  p->run.count=1;p->push.cpu=sem;p->use_cc=1;
  int rc=prefill_submit(&owner);
  if(rc!=-EUCLEAN||p->cticket||p->upload_ticket!=8||copy_polls!=1||upload_polls!=1||waits!=1)return 1;
 }
 puts("PASS: CPU-before-next-H liveness and real readback timeout preservation");
 return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-handoff-') as directory:
    binary = Path(directory) / 'handoff'
    subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-x','c','-',
                    '-o',str(binary)], input=prefix+function+main, text=True, check=True)
    raise SystemExit(subprocess.run([str(binary)]).returncode)
