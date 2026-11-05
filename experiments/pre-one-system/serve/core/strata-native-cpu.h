/* SPDX-License-Identifier: MIT
 * Instance integration gate: workers borrow restored RAM until their batch
 * fence. The caller still owns the RM context; no recorded GPU output is used
 * as a newly computed expert result. No graph is submitted by this component.
 */
#include <linux/crc32.h>
#include "strata-cpu-pool.h"
#include "strata-native-cpu-data.h"
static NV_STATUS strata_native_cpu(void)
{
 struct mos_strata_cpu_pool *pool=NULL;
 struct mos_strata_tier_instance instance={};
 struct mos_strata_residency *residency=NULL;
 struct mos_strata_cpu_job *jobs=NULL;
 struct mos_strata_expert_workspace *workspaces=NULL;
 const float *activation=NULL;
 unsigned int cpus[2]={1,2},count=2*ARRAY_SIZE(strata_cpu_bindings),checked=0;
 int ret=-ENOMEM;
 unsigned int i,wi;
 jobs=kcalloc(count,sizeof(*jobs),GFP_KERNEL);
 workspaces=kcalloc(count,sizeof(*workspaces),GFP_KERNEL);
 residency=kvzalloc(sizeof(strata_image_initial),GFP_KERNEL);
 if(!jobs || !workspaces || !residency)goto out;
 ret=mos_strata_tier_bind(&instance,&strata_tier_image,residency,sizeof(strata_image_initial),NULL,strata_native_ram);
 if(ret)goto out;
 if(STRATA_ACTIVATION_ALLOCATION>=ARRAY_SIZE(state_memory) ||
    state_allocations[STRATA_ACTIVATION_ALLOCATION].cls!=0x3e ||
    STRATA_ACTIVATION_OFFSET>state_memory[STRATA_ACTIVATION_ALLOCATION].bytes ||
    STRATA_ACTIVATION_BYTES>state_memory[STRATA_ACTIVATION_ALLOCATION].bytes-STRATA_ACTIVATION_OFFSET){ret=-EINVAL;goto out;}
 activation=(const float *)((const char *)state_memory[STRATA_ACTIVATION_ALLOCATION].cpu+STRATA_ACTIVATION_OFFSET);
 for(i=0;i<ARRAY_SIZE(strata_cpu_bindings);i++){
  const struct strata_cpu_binding *binding=&strata_cpu_bindings[i];
  struct mos_strata_expert_view view;
  const struct mos_strata_expert_format *f;
  ret=mos_strata_tier_expert(&instance,binding->layer,binding->expert,&view);
  if(ret)goto out;
  if(!(view.flags&MOS_STRATA_RAM) || !view.ram){ret=-ENODATA;goto out;}
  f=view.format;
  for(wi=0;wi<2;wi++){
   unsigned int n=2*i+wi,nt=wi?8:1;
   struct mos_strata_cpu_job *job=&jobs[n];
   struct mos_strata_expert_workspace *w=&workspaces[n];
   w->activation_stride=ALIGN(f->act_bytes,64);w->hidden_q8_stride=ALIGN(f->hidden_bytes,64);
   w->hidden_f32_stride=f->n_ff*sizeof(float);
   w->activation_q8=kvzalloc(nt*w->activation_stride,GFP_KERNEL);
   w->hidden_q8=kvzalloc(nt*w->hidden_q8_stride,GFP_KERNEL);
   w->hidden_f32=kvzalloc(nt*w->hidden_f32_stride,GFP_KERNEL);
   job->output=kvzalloc(nt*f->n_embd*sizeof(float),GFP_KERNEL);
   if(!w->activation_q8 || !w->hidden_q8 || !w->hidden_f32 || !job->output){ret=-ENOMEM;goto out;}
   job->format=f;job->blob=view.ram;
   job->activation=activation;job->tokens=nt;job->workspace=w;
  }
 }
 ret=mos_strata_cpu_pool_start(cpus,2,&pool);if(ret)goto out;
 ret=mos_strata_cpu_pool_run(pool,jobs,count);if(ret)goto out;
 for(i=0;i<count;i++){
  u32 crc=crc32_le(~0U,jobs[i].output,jobs[i].tokens*jobs[i].format->n_embd*sizeof(float))^~0U;
  if(jobs[i].cpl || jobs[i].user_mm || crc!=strata_cpu_bindings[i/2].expected[i%2]){ret=-EILSEQ;goto out;}
  checked++;
 }
 ret=0;
out:
 /* Drain before releasing Image bindings, scratch or the caller's RM client. */
 mos_strata_cpu_pool_stop(pool);
 mos_strata_tier_unbind(&instance);kvfree(residency);
 if(workspaces)for(i=0;i<count;i++){
  kvfree(workspaces[i].activation_q8);kvfree(workspaces[i].hidden_q8);kvfree(workspaces[i].hidden_f32);
 }
 if(jobs)for(i=0;i<count;i++)kvfree(jobs[i].output);
 kfree(workspaces);kfree(jobs);
 pr_info("STRATA_NATIVE_CPU result=%d checked_jobs=%u image_weights=1 image_activations=1 context_alive=1 instance_tier_lookup=1 no_gpu_submission=1 no_tcp=1 no_token_gate=1\n",ret,checked);
 return ret?NV_ERR_INVALID_DATA:NV_OK;
}
