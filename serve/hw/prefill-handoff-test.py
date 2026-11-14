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
#include <assert.h>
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
 u64 upload_ns,post_ns,complete_wait_ns;int inputs;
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
 /* A Run receipt is not the complete main chunk's input lifetime. */
 {
  struct joint_owner owner={0};struct prefill_path *p=&owner.prefill;
  need_cpu=hold_readback=0;use_upload=1;copy_result=upload_result=1;
  p->run.count=1;p->push.cpu=sem;p->use_cc=1;p->inputs=1;
  assert(!prefill_submit(&owner)&&p->inputs==1);
  copy_result=0;p->run.count=1;
  assert(prefill_submit(&owner)==-EUCLEAN&&p->inputs==1);
 }
 puts("PASS: CPU-before-next-H liveness and real readback timeout preservation");
 return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='modelos-handoff-') as directory:
    binary = Path(directory) / 'handoff'
    subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-x','c','-',
                    '-o',str(binary)], input=prefix+function+main, text=True, check=True)
    subprocess.run([str(binary)],check=True)

# The actual CPU Expert task must acquire the GPU placement generation before
# reading src. Poison source rows make an early gather fail under ASan.
a=source.index('static int prefill_cpu_task(void *opaque,u32 idx) {')
b=source.index('\n}',a)+2
worker=source[a:b]
a=source.index('static int prefill_cpu_run(struct joint_owner *o) {')
b=source.index('\n}',a)+2
cpu_run=source[a:b]
worker_prefix=r"""
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <assert.h>
#include <errno.h>
#include <stdio.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;typedef int32_t s32;
#define ALIGN(x,a) (((x)+(a)-1)&~((a)-1))
#define PF_SEM_GROUP 400
#define PF_SEM_X 48
#define PF_CPU_TASKS_MAX 1024
#define PF_CPU_TASK_WAVE 64
#define min_t(t,a,b) ((t)(a)<(t)(b)?(t)(a):(t)(b))
#define WRITE_ONCE(x,v) ((x)=(v))
#define wmb() __atomic_thread_fence(__ATOMIC_RELEASE)
#define pr_err(...) ((void)0)
#define PF_WAIT_NS 3
struct mos_prefill_geometry {u32 n,layers;};
struct mos_strata_expert_format {u64 act_bytes,hidden_bytes;u32 n_ff;};
struct mos_strata_expert_workspace {void *a,*h;float *f;u64 astride,hstride,fstride;};
struct prefill_path {
 struct {struct {const struct mos_prefill_geometry *geometry;} weights;} source;
 struct {void *cpu;} cpuws,host,hmix,hout,push;
 struct prefill_cpu_task {const void *blob;u32 layer,expert,row0,nt;} cpu_task[4];
 u32 cpu_wave0,cpu_ws_stride,cpu_rows_gpu,group_seq;u64 src,cpu_ready_ns;
 u32 cpu_n_tasks,cpu_wave,cpu_layer,cpu_experts_layer,cpu_seq;
 u64 cpu_work_ns,cpu_ns,share_c_ema,share_cpu_ns[1];u32 share_cpu_n[1];
};
struct joint_owner {struct prefill_path prefill;
 struct {struct {struct {struct mos_strata_expert_format formats[1];} *image;} binding;int experts,tier;} instance;
};
static u32 sem[104],waits,mode,computed;static u64 ticks,gpu_delay;
static s32 sources[16];static float input[64],output[64];static u8 scratch[4096];
static u64 role_now_ns(void){return ticks++;}
static int mos_role_wait_word(const u32 *word,u32 expected,u32 cycles){
 assert(word==sem+100&&expected==9&&cycles==4096);waits++;
 if(mode==1)return -EINVAL;
 if(mode==2)return 0;
 if(waits==2){ticks+=gpu_delay;for(u32 i=0;i<8;i++)sources[8+i]=(i*3)%8;sem[100]=9;}
 return *word==expected;
}
static int mos_strata_expert_iq(const struct mos_strata_expert_format *f,const void *blob,
 const float *gather,u32 nt,float *out,struct mos_strata_expert_workspace *w){
 assert(sem[100]==9&&waits==2&&f->n_ff==8&&blob==(void *)1&&nt==8&&out==output&&w->a==scratch);
 for(u32 i=0;i<8;i++)for(u32 n=0;n<8;n++)assert(gather[8*i+n]==100*((i*3)%8)+n);
 ticks+=20;computed++;return 0;
}
"""
run_ports=r"""
struct mos_strata_expert_view {const void *ram;};
static u64 observed;
static void role_pause(void){assert(0);}
static int mos_expert_set_post(int *set,u32 layer,const int *ids,u32 ni){
 (void)set;assert(!layer&&ni==1&&ids[0]==3);return 0;
}
static int mos_expert_set_poll(int *set){(void)set;return 1;}
static int mos_expert_set_acquire(int *set){(void)set;return 0;}
static int mos_expert_set_put(int *set){(void)set;return 0;}
static int mos_strata_tier_expert(int *tier,u32 layer,u32 expert,struct mos_strata_expert_view *view){
 (void)tier;assert(!layer&&expert==3);view->ram=(void *)1;return 0;
}
static int joint_tasks(struct joint_owner *o,void *arg,u32 n,int (*task)(void *,u32)){
 assert(o==arg&&n==1);return task(arg,0);
}
static u64 prefill_share_ema(u64 prior,u64 sample){(void)prior;observed=sample;return sample;}
"""
worker_main=r"""
int main(void){
 struct joint_owner owner={0};struct mos_prefill_geometry geometry={8,1};
 typeof(*owner.instance.binding.image) image={.formats={{8,8,8}}};
 struct prefill_path *p=&owner.prefill;
 owner.instance.binding.image=&image;p->source.weights.geometry=&geometry;
 p->cpuws.cpu=scratch;p->host.cpu=sources;p->hmix.cpu=input;p->hout.cpu=output;p->push.cpu=sem;
 p->cpu_ws_stride=sizeof(scratch);p->cpu_rows_gpu=8;p->group_seq=9;
 p->cpu_task[0]=(struct prefill_cpu_task){(void *)1,0,3,8,8};
 for(u32 i=0;i<8;i++)for(u32 n=0;n<8;n++)input[8*i+n]=100*i+n;
 for(mode=0;mode<3;mode++){
  for(u32 i=0;i<16;i++)sources[i]=-999;
  sem[100]=8;ticks=waits=computed=0;p->cpu_ready_ns=0;
  int rc=prefill_cpu_task(&owner,0);
  if(!mode)assert(!rc&&computed==1);
  if(mode==1)assert(rc==-EINVAL&&!computed&&waits==1);
  if(mode==2)assert(rc==-ETIMEDOUT&&!computed&&waits==3);
 }
 u64 sample=0,wall=0;
 for(u32 delayed=0;delayed<2;delayed++) {
  mode=0;gpu_delay=delayed?1000:0;sem[100]=8;ticks=waits=computed=observed=0;
  for(u32 i=0;i<16;i++)sources[i]=-999;
  p->cpu_n_tasks=1;p->cpu_layer=0;p->cpu_experts_layer=1;p->cpu_seq=23;
  p->cpu_work_ns=p->cpu_ns=p->share_c_ema=p->share_cpu_ns[0]=p->share_cpu_n[0]=0;
  assert(!prefill_cpu_run(&owner)&&computed==1&&!p->cpu_n_tasks&&sem[48/4]==23);
  assert(observed&&p->cpu_work_ns==observed&&p->share_cpu_ns[0]==observed&&p->share_cpu_n[0]==1);
  if(!delayed){sample=observed;wall=p->cpu_ns;}
  else assert(observed==sample&&p->cpu_ns-wall==1000);
 }
 puts("PASS actual CPU task/pool: input generation before gather; errors preserve poisoned rows; GPU readiness delay excluded from CPU EMA and retained in wall accounting");
 return 0;
}
"""
with tempfile.TemporaryDirectory(prefix='modelos-group-worker-') as directory:
    binary=Path(directory)/'worker'
    subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-fsanitize=address,undefined',
                    '-x','c','-','-o',str(binary)],input=worker_prefix+worker+run_ports+cpu_run+worker_main,text=True,check=True)
    subprocess.run([str(binary)],check=True)

# Link the actual C walk borrow adapter to the actual Rust Engine and Memory.
def actual_function(name,kind):
    a=source.index('static '+kind+' '+name+'(');b=source.index('\n}',a)+2
    return source[a:b]+'\n'
root=Path(__file__).resolve().parents[2]
leases_prefix=r"""
#include <errno.h>
#include <stdint.h>
#include <stdbool.h>
#include <assert.h>
#include "os/engine/inputs.h"
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include <stddef.h>
#include "models/flash/weights.h"
struct prefill_path {struct mos_inputs inputs;struct {void *cpu;} host;u64 pins,input_keys;u32 input_count;struct {struct {const struct mos_prefill_geometry *geometry;} weights;} source;};
struct joint_owner {struct prefill_path prefill;struct {struct {struct mos_group group;} tier;} instance;};
"""
chunk_ports=r"""
#define PF_WEIGHT(l,role) ((const struct mos_prefill_weight *)1)
#define pr_err(...) ((void)0)
static int submitted,fail_submit;
static int hold(struct joint_owner *o){
 assert(o->prefill.inputs.count==6);
 for(unsigned i=0;i<6;i++)assert(o->instance.tier.group.table[i].readers==1);
 return 0;
}
static int prefill_submit(struct joint_owner *o){hold(o);return ++submitted==fail_submit?-5:0;}
static int prefill_submit_ple(struct joint_owner *o,const int *tokens,const u32 *counts,int (*history)[2],u32 n){
 (void)tokens;(void)counts;(void)history;(void)n;return prefill_submit(o);
}
"""
chunk_ports+='static int prefill_run_start(struct joint_owner *o){return hold(o);}\nstatic int prefill_embed(struct joint_owner *o,const int *tokens,u32 rows){(void)tokens;(void)rows;return hold(o);}\nstatic int prefill_ple(struct joint_owner *o,u32 rows){(void)rows;return hold(o);}\nstatic int prefill_hc_read(struct joint_owner *o,u32 l,u32 half,u32 rows,bool normed){(void)l;(void)half;(void)rows;(void)normed;return hold(o);}\nstatic int prefill_qsa(struct joint_owner *o,u32 l,u32 q,u64 position,u32 rows){(void)l;(void)q;(void)position;(void)rows;return hold(o);}\nstatic int prefill_gdn(struct joint_owner *o,u32 l,u32 d,u32 rows){(void)l;(void)d;(void)rows;return hold(o);}\nstatic int prefill_hc_write(struct joint_owner *o,const struct mos_prefill_weight *w,u32 rows){(void)w;(void)rows;return hold(o);}\nstatic int prefill_moe_route(struct joint_owner *o,u32 l,u32 rows,bool normed){(void)l;(void)rows;(void)normed;return hold(o);}\nstatic int prefill_moe_walk(struct joint_owner *o,u32 l,u32 rows,const struct mos_prefill_weight *next){(void)l;(void)rows;(void)next;return hold(o);}\n'
leases_main=r"""
int main(void){
 struct mos_residency rows[6]={0};rows[5].flags=MOS_MEMORY_GPU;rows[5].gpu_va=0x30000;rows[5].epoch=9;
 rows[3].flags=MOS_MEMORY_DISK;rows[3].epoch=17;
 struct {u32 keys[6];struct mos_input_lease records[6];} storage;
 for(unsigned i=0;i<6;i++)storage.keys[i]=i;
 struct joint_owner owner={0};owner.instance.tier.group=(struct mos_group){.table=rows,.count=6};
 owner.prefill.host.cpu=&storage;owner.prefill.input_keys=offsetof(typeof(storage),keys);
 owner.prefill.pins=offsetof(typeof(storage),records);owner.prefill.input_count=5;
 assert(prefill_inputs_begin(&owner)==-EINVAL&&!rows[0].readers);owner.prefill.input_count=6;
 assert(!prefill_inputs_begin(&owner));
 for(unsigned i=0;i<6;i++)assert(rows[i].readers==1&&!rows[i].observed);
 assert(storage.records[5].key==5&&storage.records[5].epoch==9&&storage.records[3].epoch==17);
 assert(mos_inputs_end(&owner.prefill.inputs,0)==-16&&rows[5].readers==1);
 struct mos_move_item item={.group=&owner.instance.tier.group,.key=5,.target=rows[5]};
 struct mos_move_op move={0};assert(mos_move_begin(&move,&item,1)==-16);
 assert(!mos_inputs_end(&owner.prefill.inputs,1));
 assert(!mos_move_begin(&move,&item,1)&&!mos_move_finish(&move,0));
 rows[5].moving=1;
 assert(prefill_inputs_begin(&owner)==-11&&!owner.prefill.inputs.group);
 for(unsigned i=0;i<6;i++)assert(!rows[i].readers);
 rows[5].moving=0;
 struct mos_prefill_geometry geometry={.layers=2,.experts=3,.attention_interval=1};
 owner.prefill.source.weights.geometry=&geometry;int tokens[2]={1,2},history[2]={0};
 submitted=fail_submit=0;
 assert(!prefill_chunk(&owner,tokens,1,0,history)&&submitted==3);
 for(unsigned i=0;i<6;i++)assert(!rows[i].readers&&!rows[i].observed);
 submitted=0;fail_submit=2;
 assert(prefill_chunk(&owner,tokens,1,0,history)==-5&&submitted==2&&owner.prefill.inputs.count==6);
 for(unsigned i=0;i<6;i++)assert(rows[i].readers==1);
 assert(!mos_inputs_end(&owner.prefill.inputs,1));
 return 0;
}
"""
with tempfile.TemporaryDirectory(prefix='modelos-input-epochs-') as directory:
    directory=Path(directory);rust=directory/'inputs.rs';obj=directory/'inputs.o';binary=directory/'inputs'
    rust.write_text('#![no_std]\nmod memory {#[path="'+str(root/'os/mem/placement/mod.rs')+'"]pub mod placement;}\n'
                    '#[path="'+str(root/'os/engine/inputs.rs')+'"]mod inputs;\n')
    subprocess.run(['rustc','--edition=2021','--crate-type=lib','--emit=obj','-Copt-level=1','-Cpanic=abort',
                    '-Awarnings',str(rust),'-o',str(obj)],check=True)
    c=directory/'inputs.c';c.write_text(leases_prefix+actual_function('prefill_inputs_begin','int')+chunk_ports+actual_function('prefill_chunk','int')+leases_main)
    subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-fsanitize=address,undefined',
                    '-I',str(root),str(c),str(obj),'-o',str(binary)],check=True)
    subprocess.run([str(binary)],check=True)
print('PASS actual C chunk -> Rust Engine -> Memory epochs: placement frozen before embedding, retained across all layer Runs/errors, and released once after final fence')
