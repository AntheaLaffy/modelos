/* SPDX-License-Identifier: MIT
 * One copied production graph, serviced by production CPU dispatch in ring 0.
 * The Image supplies fixed PLE inputs; no recorded activation/route/output is
 * published after launch. Instance lifetime fences precede RM client release.
 */
#include <linux/completion.h>
#include <linux/kthread.h>
#include "strata-dispatch-native.h"
#include "strata-window-data.h"
#if STATE_HAS_PLE
#include "strata-native-ple.h"
#endif
struct strata_window_instance {
 struct mos_strata_tier_instance tiers;
 struct mos_strata_residency *residency;
 struct mos_strata_dispatch_kernel *cpu;
 struct task_struct *host;
 struct completion done;
 volatile u32 *seq,*flag,*a,*b;
 const float *input;const int *ids;float *output;void *plan;
 u32 want,served;int result;
#if STATE_HAS_PLE
 struct strata_ple_instance ple;
#endif
};
static void strata_window_publish(void *opaque)
{
 struct strata_window_instance *i=opaque;wmb();WRITE_ONCE(*i->a,i->want);
}
static void strata_window_fetch(void *opaque)
{
 struct strata_window_instance *i=opaque;wmb();WRITE_ONCE(*i->b,i->want);
}
static void strata_window_release(struct strata_window_instance *i)
{
 /* Same mapped-host release as Verifier::release_gpu_waits; never synthesize
  * compute or a successful result on an error path. */
 WRITE_ONCE(*i->flag,~0U);WRITE_ONCE(*i->a,~0U);WRITE_ONCE(*i->b,~0U);wmb();
}
static int strata_window_host(void *opaque)
{
 struct strata_window_instance *i=opaque;
 for(unsigned layer=0;layer<48;layer++){
  u64 deadline=ktime_get_ns()+20ULL*NSEC_PER_SEC;
  i->want=layer+1;
  while(READ_ONCE(*i->seq)<i->want && !kthread_should_stop() && ktime_get_ns()<deadline){usleep_range(50,100);}
  if(kthread_should_stop() || READ_ONCE(*i->seq)<i->want){i->result=-ETIMEDOUT;break;}
  dma_rmb();
  struct mos_strata_dispatch_plan plan={};
  strata_window_plan_bind(&plan,i->plan,layer);plan.owner=i;
  plan.publish=strata_window_publish;plan.fetch_complete=strata_window_fetch;
  i->result=mos_strata_dispatch_kernel_plan(i->cpu,layer,i->input,i->ids,8,10,i->output,&plan);
  if(i->result)break;
  if(READ_ONCE(*i->a)!=i->want || READ_ONCE(*i->b)!=i->want){i->result=-EILSEQ;break;}
#if STATE_HAS_PLE
  /* Verifier::run gathers PLE after publishing layer-zero A/B and before
   * releasing its CPU-completion flag. Existing GPU work can overlap I/O. */
  if(!layer){i->result=strata_ple_gather(&i->ple);if(i->result)break;}
#endif
  wmb();WRITE_ONCE(*i->flag,i->want);i->served++;
 }
 if(i->result)strata_window_release(i);
 complete(&i->done);
 for(;;){set_current_state(TASK_INTERRUPTIBLE);if(kthread_should_stop())break;schedule();}
 __set_current_state(TASK_RUNNING);return i->result;
}
static void strata_window_copy_driver(void *source,const struct state_chunk *chunk)
{
 /* Queue cursors belong to the new Instance. Model-owned spans were already
  * removed by the compiler; observed GPU completion words remain live too. */
 if(state_queue_allocation(chunk->allocation))return;
 u64 begin=chunk->offset,end=begin+chunk->bytes;
 for(unsigned n=0;n<ARRAY_SIZE(strata_window_masks);n++){
  const struct strata_window_mask *m=&strata_window_masks[n];
  if(m->allocation!=chunk->allocation || m->offset>=end || m->offset+m->bytes<=begin)continue;
  u64 stop=max(begin,min(end,m->offset));
  if(stop>begin)memcpy_toio((char __iomem *)state_memory[chunk->allocation].cpu+begin,(char *)source+chunk->source+begin-chunk->offset,stop-begin);
  begin=max(begin,min(end,m->offset+m->bytes));
 }
 if(end>begin)memcpy_toio((char __iomem *)state_memory[chunk->allocation].cpu+begin,(char *)source+chunk->source+begin-chunk->offset,end-begin);
}
static bool strata_window_complete(void)
{
 for(unsigned n=0;n<ARRAY_SIZE(strata_window_counters);n++){
  const struct strata_window_counter *g=&strata_window_counters[n];
  void __iomem *p=(char __iomem *)state_memory[g->allocation].cpu+g->offset;
  u64 value=g->width==8?readq(p):readl(p);
  if(value!=g->value)return false;
 }
 dma_rmb();return true;
}
static NV_STATUS strata_native_window(struct l1_context *context)
{
 struct strata_window_instance i={};void *source=NULL;const void *p=NULL;
 unsigned puts[ARRAY_SIZE(strata_window_channels)]={},matched=0;
 u32 tokens[ARRAY_SIZE(strata_window_channels)]={};int ret=-ENOMEM;bool launched=false,drained=false;
 i.residency=kvzalloc(sizeof(strata_image_initial),GFP_KERNEL);if(!i.residency)goto out;
 ret=mos_strata_tier_bind(&i.tiers,&strata_tier_image,i.residency,sizeof(strata_image_initial),NULL,strata_native_ram);if(ret)goto out;
#define STRATA_WINDOW_CPU(field,upper,bytes) do{ret=strata_native_ram(NULL,STRATA_WINDOW_##upper##_ALLOCATION,STRATA_WINDOW_##upper##_OFFSET,bytes,&p);if(ret)goto out;i.field=(typeof(i.field))p;}while(0)
 STRATA_WINDOW_CPU(seq,SEQ,4);STRATA_WINDOW_CPU(flag,FLAG,4);
 STRATA_WINDOW_CPU(a,FLAG_A,4);STRATA_WINDOW_CPU(b,FLAG_B,4);
 STRATA_WINDOW_CPU(input,INPUT,8*2560*4);STRATA_WINDOW_CPU(ids,IDS,8*10*4);
 STRATA_WINDOW_CPU(output,OUTPUT,8*10*2560*4);STRATA_WINDOW_CPU(plan,PLAN,STRATA_WINDOW_PLAN_BYTES);
#undef STRATA_WINDOW_CPU
 if(READ_ONCE(*i.seq) || READ_ONCE(*i.flag) || READ_ONCE(*i.a) || READ_ONCE(*i.b)){ret=-EILSEQ;goto out;}
 ret=mos_strata_dispatch_kernel_start(&i.tiers,&i.cpu);if(ret)goto out;
#if STATE_HAS_PLE
 ret=strata_ple_open(&i.ple);if(ret)goto out;
#endif
 init_completion(&i.done);
 source=memremap(0x100000000ULL,STATE_IMAGE_BYTES,MEMREMAP_WB);if(!source){ret=-ENOMEM;goto out;}
 for(unsigned k=0;k<ARRAY_SIZE(strata_window_channels);k++){
  for(unsigned n=0;n<ARRAY_SIZE(state_resources);n++)if(state_resources[n].old_handle==strata_window_channels[k].handle)tokens[k]=state_tokens[n];
  if(!tokens[k]){ret=-ENODATA;goto out;}
 }
 for(unsigned n=0;n<ARRAY_SIZE(strata_window_submissions);n++){
  const struct strata_window_submission *s=&strata_window_submissions[n];
  const struct strata_window_channel *q=&strata_window_channels[s->channel];
  if(!s->setup && !i.host){
   /* Reset output only; completion is a distinct GPU-written contract. */
   memset_io((char __iomem *)state_memory[STRATA_WINDOW_TOKENS_ALLOCATION].cpu+STRATA_WINDOW_TOKENS_OFFSET,0xff,32);
   for(unsigned k=0;k<ARRAY_SIZE(strata_window_counters);k++){
    const struct strata_window_counter *g=&strata_window_counters[k];
    void __iomem *p=(char __iomem *)state_memory[g->allocation].cpu+g->offset;
    if(g->width==8)writeq(g->before,p);else writel(g->before,p);
   }
   i.host=kthread_create(strata_window_host,&i,"strata/gpu-host3");
   if(IS_ERR(i.host)){ret=PTR_ERR(i.host);i.host=NULL;goto out;}
   kthread_bind(i.host,3);wake_up_process(i.host);
  }
  for(unsigned k=0;k<s->chunks;k++){
   const struct state_chunk *chunk=&strata_window_chunks[s->first+k];
   if(chunk->allocation>=ARRAY_SIZE(state_memory) || chunk->offset>state_memory[chunk->allocation].bytes || chunk->bytes>state_memory[chunk->allocation].bytes-chunk->offset || chunk->source>STATE_IMAGE_BYTES || chunk->bytes>STATE_IMAGE_BYTES-chunk->source){ret=-EINVAL;goto out;}
   strata_window_copy_driver(source,chunk);
  }
  memcpy_toio((char __iomem *)state_memory[s->allocation].cpu+s->offset,s->push,s->bytes);
  void __iomem *completion=(char __iomem *)state_memory[s->completion_allocation].cpu+s->completion_offset;
  memcpy_toio(completion,s->before,16);
  memcpy_toio((char __iomem *)state_memory[q->fifo_allocation].cpu+q->fifo_offset+8ULL*(puts[s->channel]++%q->entries),s->entry,8);
  wmb();writel(puts[s->channel]%q->entries,(char __iomem *)state_memory[q->userd_allocation].cpu+q->userd_offset+0x8c);wmb();
  writel(tokens[s->channel],(char __iomem *)context->doorbell+0x90);if(!s->setup)launched=true;
  u64 deadline=ktime_get_ns()+(s->setup?5ULL:30ULL)*NSEC_PER_SEC;
  while((readl(completion)!=s->expected || (!s->setup && !strata_window_complete())) && ktime_get_ns()<deadline){usleep_range(100,200);}
  dma_rmb();
  if(readl(completion)!=s->expected || (!s->setup && !strata_window_complete())){
   pr_err("STRATA_WINDOW_WAIT setup=%u report=%u expected=%u seq=%u served=%u A=%u B=%u CPU=%u\n",s->setup,readl(completion),s->expected,READ_ONCE(*i.seq),i.served,READ_ONCE(*i.a),READ_ONCE(*i.b),READ_ONCE(*i.flag));ret=-ETIMEDOUT;goto out;
  }
 }
 drained=strata_window_complete();
 if(!wait_for_completion_timeout(&i.done,msecs_to_jiffies(1000)) || i.result || i.served!=48){ret=i.result?i.result:-EILSEQ;goto out;}
 for(unsigned n=0;n<8;n++){
  u32 expected=get_unaligned_le32(strata_window_expected+4*n);
  u32 got=readl((char __iomem *)state_memory[STRATA_WINDOW_TOKENS_ALLOCATION].cpu+STRATA_WINDOW_TOKENS_OFFSET+4*n);
  matched+=got==expected;
  if(got!=expected)pr_err("STRATA_WINDOW_TOKEN row=%u got=%u expected=%u\n",n,got,expected);
 }
 ret=matched==8?0:-EILSEQ;
out:
 if(launched && !drained){
  strata_window_release(&i);u64 deadline=ktime_get_ns()+5ULL*NSEC_PER_SEC;
  while(!strata_window_complete() && ktime_get_ns()<deadline){usleep_range(100,200);}
  drained=strata_window_complete();
  if(!drained)panic("STRATA_WINDOW_UNDRAINED: retain context; stop GPU work");
 }
 if(i.host)kthread_stop(i.host);
#if STATE_HAS_PLE
 strata_ple_close(&i.ple);
#endif
 mos_strata_dispatch_kernel_stop(i.cpu);mos_strata_tier_unbind(&i.tiers);kvfree(i.residency);
 if(source)memunmap(source);
 pr_info("STRATA_NATIVE_WINDOW result=%d layers=%u verify_ids=%u/8 graph_drained=%u cpl=0 mm=none fixed_PLE=%u ple_disk=%u no_prefill=1 no_TCP=1 no_request_token_gate=1\n",ret,i.served,matched,drained,!STATE_HAS_PLE,STATE_HAS_PLE);
 return ret?NV_ERR_INVALID_DATA:NV_OK;
}
