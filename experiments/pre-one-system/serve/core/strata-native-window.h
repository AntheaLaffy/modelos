/* SPDX-License-Identifier: MIT
 * Copied production verify/commit templates and production CPU dispatch in ring 0.
 * PLE may be regenerated from disk; no recorded activation/route/output is
 * published after launch. Instance lifetime fences precede RM client release.
 */
#include <linux/completion.h>
#include <linux/kthread.h>
#include "strata-dispatch-native.h"
#include "strata-window-data.h"
#if STATE_HAS_PREFILL
#include "strata-prefill-data.h"
#include "strata-mask-union.h"
#else
#define strata_mask_union strata_window_masks
#endif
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
 u32 want,served,rows;int result;
 const struct strata_window_template *graph;
 u64 cpu_wait_ns,cpu_dispatch_ns,ple_ns,ple_bytes,ple_requests;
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
  u64 waiting=ktime_get_ns(),deadline=waiting+20ULL*NSEC_PER_SEC;
  i->want=layer+1;
  while(READ_ONCE(*i->seq)<i->want && !kthread_should_stop() && ktime_get_ns()<deadline){usleep_range(50,100);}
  if(kthread_should_stop() || READ_ONCE(*i->seq)<i->want){i->result=-ETIMEDOUT;break;}
  i->cpu_wait_ns+=ktime_get_ns()-waiting;dma_rmb();
  struct mos_strata_dispatch_plan plan={};
  i->graph->plan_bind(&plan,i->plan,layer);plan.owner=i;
  plan.publish=strata_window_publish;plan.fetch_complete=strata_window_fetch;
  u64 computing=ktime_get_ns();
  i->result=mos_strata_dispatch_kernel_plan(i->cpu,layer,i->input,i->ids,i->rows,10,i->output,&plan);
  i->cpu_dispatch_ns+=ktime_get_ns()-computing;
  if(i->result)break;
  if(READ_ONCE(*i->a)!=i->want || READ_ONCE(*i->b)!=i->want){i->result=-EILSEQ;break;}
#if STATE_HAS_PLE
  /* Verifier::run gathers PLE after publishing layer-zero A/B and before
   * releasing its CPU-completion flag. Existing GPU work can overlap I/O. */
  if(!layer){u64 begin=ktime_get_ns();i->result=strata_ple_gather(&i->ple);i->ple_ns+=ktime_get_ns()-begin;i->ple_bytes+=i->ple.read_bytes;i->ple_requests+=i->ple.read_requests;if(i->result)break;}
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
 for(unsigned n=0;n<ARRAY_SIZE(strata_mask_union);n++){
  const struct strata_window_mask *m=&strata_mask_union[n];
  if(m->allocation!=chunk->allocation || m->offset>=end || m->offset+m->bytes<=begin)continue;
  u64 stop=max(begin,min(end,m->offset));
  if(stop>begin)memcpy_toio((char __iomem *)state_memory[chunk->allocation].cpu+begin,(char *)source+chunk->source+begin-chunk->offset,stop-begin);
  begin=max(begin,min(end,m->offset+m->bytes));
 }
 if(end>begin)memcpy_toio((char __iomem *)state_memory[chunk->allocation].cpu+begin,(char *)source+chunk->source+begin-chunk->offset,end-begin);
}
static bool strata_window_complete(const struct strata_window_template *graph)
{
 for(unsigned n=0;n<graph->counter_count;n++){
  const struct strata_window_counter *g=&graph->counters[n];
  void __iomem *p=(char __iomem *)state_memory[g->allocation].cpu+g->offset;
  u64 value=g->width==8?readq(p):readl(p);
  if(value!=g->value)return false;
 }
 dma_rmb();return true;
}
static NV_STATUS strata_native_request(struct l1_context *context,const u32 *prompt,unsigned prompt_count,unsigned output_count,int (*emit)(void *,u32),void *opaque)
{
 u64 request_begin=ktime_get_ns(),graph_ns=0;
 struct strata_window_instance i={.graph=&strata_window_graph,.rows=STRATA_WINDOW_ROWS};void *source=NULL;const void *p=NULL;
 static unsigned puts[ARRAY_SIZE(strata_window_channels)];unsigned matched=0;
 unsigned rounds=1;
#if STATE_HAS_DECODE
 int *stage_tokens=NULL,*stage_steps=NULL,*stage_positions=NULL;
#if STATE_HAS_PREFILL
 int *stage_commit=NULL;
#endif
 int generated[128]={},next_token=-1;
 unsigned generated_count=0,decode_matches=0;
 if(!prompt_count || !output_count || output_count>128 || prompt_count>2048 || prompt_count+output_count>8192)return NV_ERR_INVALID_ARGUMENT;
 rounds=0;unsigned position=STRATA_DECODE_IMPORTED_PREFIX;
#endif
 u32 tokens[ARRAY_SIZE(strata_window_channels)]={};int ret=-ENOMEM;bool launched=false,drained=false;
 i.residency=kvzalloc(sizeof(strata_image_initial),GFP_KERNEL);if(!i.residency)goto out;
 ret=mos_strata_tier_bind(&i.tiers,&strata_tier_image,i.residency,sizeof(strata_image_initial),NULL,strata_native_ram);if(ret)goto out;
#define STRATA_WINDOW_CPU(field,upper,bytes) do{ret=strata_native_ram(NULL,STRATA_WINDOW_##upper##_ALLOCATION,STRATA_WINDOW_##upper##_OFFSET,bytes,&p);if(ret)goto out;i.field=(typeof(i.field))p;}while(0)
 STRATA_WINDOW_CPU(seq,SEQ,4);STRATA_WINDOW_CPU(flag,FLAG,4);
 STRATA_WINDOW_CPU(a,FLAG_A,4);STRATA_WINDOW_CPU(b,FLAG_B,4);
 STRATA_WINDOW_CPU(input,INPUT,8*2560*4);STRATA_WINDOW_CPU(ids,IDS,8*10*4);
 STRATA_WINDOW_CPU(output,OUTPUT,8*10*2560*4);STRATA_WINDOW_CPU(plan,PLAN,STRATA_WINDOW_PLAN_BYTES);
#undef STRATA_WINDOW_CPU
 /* The serial transport calls only after the prior graph drained and its
  * CPU threads joined. The production per-window handshake starts at zero;
  * these counters may equal the initial snapshot yet change during a request. */
 if(STATE_HAS_TCP){WRITE_ONCE(*i.seq,0);WRITE_ONCE(*i.flag,0);WRITE_ONCE(*i.a,0);WRITE_ONCE(*i.b,0);wmb();}
 if(READ_ONCE(*i.seq) || READ_ONCE(*i.flag) || READ_ONCE(*i.a) || READ_ONCE(*i.b)){ret=-EILSEQ;goto out;}
 ret=mos_strata_dispatch_kernel_start(&i.tiers,&i.cpu);if(ret)goto out;
#if STATE_HAS_PLE
 ret=strata_ple_open(&i.ple);if(ret)goto out;
#endif
#if STATE_HAS_DECODE
#define STRATA_DECODE_BIND(field,upper,bytes) do{ret=strata_native_ram(NULL,STRATA_##upper##_ALLOCATION,STRATA_##upper##_OFFSET,bytes,&p);if(ret)goto out;field=(int *)p;}while(0)
#if STATE_HAS_PREFILL
 ret=strata_native_ram(NULL,STRATA_PREFILL_COMMIT_ALLOCATION,STRATA_PREFILL_COMMIT_OFFSET,(2+STRATA_DECODE_MAX_T)*4,&p);if(ret)goto out;stage_commit=(int *)p;
#endif
 STRATA_DECODE_BIND(stage_tokens,STAGE_TOKENS,STRATA_DECODE_MAX_T*4);
 STRATA_DECODE_BIND(stage_steps,STAGE_STEPS,STRATA_DECODE_MAX_T*16);
 STRATA_DECODE_BIND(stage_positions,STAGE_POSITIONS,STRATA_DECODE_MAX_T*(strata_decode_shape[0]+strata_decode_shape[1]+strata_decode_shape[4])*4);
#undef STRATA_DECODE_BIND
#endif
 init_completion(&i.done);
 source=memremap(0x100000000ULL,STATE_IMAGE_BYTES,MEMREMAP_WB);if(!source){ret=-ENOMEM;goto out;}
 for(unsigned k=0;k<ARRAY_SIZE(strata_window_channels);k++){
  for(unsigned n=0;n<ARRAY_SIZE(state_resources);n++)if(state_resources[n].old_handle==strata_window_channels[k].handle)tokens[k]=state_tokens[n];
  if(!tokens[k]){ret=-ENODATA;goto out;}
 }
 for(unsigned round=0;;round++){
  if(i.host){kthread_stop(i.host);i.host=NULL;}
  reinit_completion(&i.done);i.served=0;i.result=0;i.want=0;
  WRITE_ONCE(*i.seq,0);WRITE_ONCE(*i.flag,0);WRITE_ONCE(*i.a,0);WRITE_ONCE(*i.b,0);wmb();
  launched=false;drained=false;
#if STATE_HAS_DECODE
  i.graph=&strata_window_graph;
#if STATE_HAS_PREFILL
  /* Preserve the source worker's final eight prompt rows on its T1 path. */
  if(prompt_count>=16 && position+8<=prompt_count-8)i.graph=&strata_prefill_graph;
#endif
  i.rows=i.graph->rows;bool commit_staged=false;
  int input_token=position<prompt_count?prompt[position]:next_token;
  const int *input_ids=i.rows==8?(const int *)(prompt+position):&input_token;
  kernel_fpu_begin();ret=mos_strata_tokens_stage(stage_tokens,stage_steps,stage_positions,STRATA_DECODE_MAX_T,input_ids,i.rows,position,strata_decode_shape);kernel_fpu_end();
  if(ret)goto out;
  if(round || STATE_HAS_FULL_PROMPT){ret=strata_ple_prepare(&i.ple,i.rows);if(ret)goto out;}
  rounds++;

#endif
 u64 graph_begin=ktime_get_ns();
 const struct strata_window_template *graph=i.graph;
 for(unsigned n=0;n<graph->submission_count;n++){
  const struct strata_window_submission *s=&graph->submissions[n];
#if STATE_HAS_PREFILL
  if(s->commit && !commit_staged){kernel_fpu_begin();ret=mos_strata_commit_stage(stage_commit,STRATA_DECODE_MAX_T,i.rows,position);kernel_fpu_end();if(ret)goto out;commit_staged=true;}
#endif
  if(round && s->setup)continue;
  const struct strata_window_channel *q=&graph->channels[s->channel];
  if(!s->setup && !i.host){
   /* Reset output only; completion is a distinct GPU-written contract. */
   memset_io((char __iomem *)state_memory[STRATA_WINDOW_TOKENS_ALLOCATION].cpu+STRATA_WINDOW_TOKENS_OFFSET,0xff,i.rows*4);
   for(unsigned k=0;k<graph->counter_count;k++){
    const struct strata_window_counter *g=&graph->counters[k];
    void __iomem *p=(char __iomem *)state_memory[g->allocation].cpu+g->offset;
    if(g->width==8)writeq(g->before,p);else writel(g->before,p);
   }
   i.host=kthread_create(strata_window_host,&i,"strata/gpu-host3");
   if(IS_ERR(i.host)){ret=PTR_ERR(i.host);i.host=NULL;goto out;}
   unsigned actor=cpumask_last(cpu_online_mask);kthread_bind(i.host,actor);wake_up_process(i.host);
  }
  for(unsigned k=0;k<s->chunks;k++){
   const struct state_chunk *chunk=&graph->chunks[s->first+k];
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
  while((readl(completion)!=s->expected || (s->final && !strata_window_complete(graph))) && ktime_get_ns()<deadline){usleep_range(100,200);}
  dma_rmb();
  if(readl(completion)!=s->expected || (s->final && !strata_window_complete(graph))){
   pr_err("STRATA_WINDOW_WAIT setup=%u report=%u expected=%u seq=%u served=%u A=%u B=%u CPU=%u\n",s->setup,readl(completion),s->expected,READ_ONCE(*i.seq),i.served,READ_ONCE(*i.a),READ_ONCE(*i.b),READ_ONCE(*i.flag));ret=-ETIMEDOUT;goto out;
  }
 }
 graph_ns+=ktime_get_ns()-graph_begin;
 drained=strata_window_complete(i.graph);
 if(!wait_for_completion_timeout(&i.done,msecs_to_jiffies(1000)) || i.result || i.served!=48){ret=i.result?i.result:-EILSEQ;goto out;}
 for(unsigned n=0;n<STRATA_WINDOW_ROWS && !round && !STATE_HAS_FULL_PROMPT;n++){
  u32 expected=get_unaligned_le32(strata_window_expected+4*n);
  u32 got=readl((char __iomem *)state_memory[STRATA_WINDOW_TOKENS_ALLOCATION].cpu+STRATA_WINDOW_TOKENS_OFFSET+4*n);
  matched+=got==expected;
  if(got!=expected)pr_err("STRATA_WINDOW_TOKEN row=%u got=%u expected=%u\n",n,got,expected);
 }
 if(!round && !STATE_HAS_FULL_PROMPT && matched!=STRATA_WINDOW_ROWS){ret=-EILSEQ;goto out;}
#if STATE_HAS_DECODE
 next_token=readl((char __iomem *)state_memory[STRATA_WINDOW_TOKENS_ALLOCATION].cpu+STRATA_WINDOW_TOKENS_OFFSET+(i.rows-1)*4);
 if(position+i.rows>=prompt_count){
  if(generated_count>=output_count){ret=-EOVERFLOW;goto out;}
  generated[generated_count++]=next_token;
  if(emit && (ret=emit(opaque,next_token)))goto out;
 }
 position+=i.rows;if(generated_count==output_count)break;
#else
 break;
#endif
 }
#if STATE_HAS_DECODE
 for(unsigned n=0;n<generated_count;n++){
  if(!STATE_HAS_TCP && n<STRATA_DECODE_OUTPUTS)decode_matches+=generated[n]==strata_decode_reference[n];
  if(!STATE_HAS_TCP)pr_info("STRATA_NATIVE_DECODE_TOKEN index=%u id=%d expected=%d\n",n,generated[n],strata_decode_reference[n]);
 }
 ret=(STATE_HAS_FULL_PROMPT || matched==STRATA_WINDOW_ROWS) && generated_count==output_count && (STATE_HAS_TCP || decode_matches==STRATA_DECODE_OUTPUTS)?0:-EILSEQ;
 pr_info("STRATA_NATIVE_DECODE result=%d imported_prefix=%u prompt_suffix=%u windows=%u output_ids=%u/%u precision=IQ3_S/IQ4_NL mtp=off placement=frozen chunked_prefill=%u cpl=0 mm=none no_TCP=%u no_full_prefill=%u\n",ret,STRATA_DECODE_IMPORTED_PREFIX,prompt_count-STRATA_DECODE_IMPORTED_PREFIX,rounds,decode_matches,STATE_HAS_TCP?0:STRATA_DECODE_OUTPUTS,STATE_HAS_PREFILL,!STATE_HAS_TCP,!STATE_HAS_FULL_PROMPT);
#else
 ret=matched==STRATA_WINDOW_ROWS?0:-EILSEQ;
#endif
out:
 if(launched && !drained){
  strata_window_release(&i);u64 deadline=ktime_get_ns()+5ULL*NSEC_PER_SEC;
  while(!strata_window_complete(i.graph) && ktime_get_ns()<deadline){usleep_range(100,200);}
  drained=strata_window_complete(i.graph);
  if(!drained)panic("STRATA_WINDOW_UNDRAINED: retain context; stop GPU work");
 }
 if(i.host)kthread_stop(i.host);
#if STATE_HAS_PLE
 strata_ple_close(&i.ple);
#endif
 mos_strata_dispatch_kernel_stop(i.cpu);mos_strata_tier_unbind(&i.tiers);kvfree(i.residency);
 if(source)memunmap(source);
 pr_info("STRATA_REQUEST_COST total_ns=%llu graph_wall_ns=%llu cpu_wait_ns=%llu cpu_dispatch_wall_ns=%llu ple_wall_ns=%llu disk_bytes=%llu disk_requests=%llu GPU_active_ns=unmeasured overlap=1\n",ktime_get_ns()-request_begin,graph_ns,i.cpu_wait_ns,i.cpu_dispatch_ns,i.ple_ns,i.ple_bytes,i.ple_requests);
 pr_info("STRATA_NATIVE_WINDOW result=%d layers=%u verify_ids=%u/%u graph_drained=%u cpl=0 mm=none fixed_PLE=%u ple_disk=%u no_full_prefill=%u no_TCP=%u no_full_request_gate=%u\n",ret,i.served,matched,STATE_HAS_FULL_PROMPT?0:STRATA_WINDOW_ROWS,drained,!STATE_HAS_PLE,STATE_HAS_PLE,!STATE_HAS_FULL_PROMPT,!STATE_HAS_TCP,!STATE_HAS_FULL_PROMPT);
 return ret?NV_ERR_INVALID_DATA:NV_OK;
}

static NV_STATUS strata_native_window(struct l1_context *context) __maybe_unused;
static NV_STATUS strata_native_window(struct l1_context *context)
{
#if STATE_HAS_DECODE
 return strata_native_request(context,(const u32 *)strata_decode_prompt,STRATA_DECODE_PROMPT_TOKENS,STRATA_DECODE_OUTPUTS,NULL,NULL);
#else
 return strata_native_request(context,NULL,0,0,NULL,NULL);
#endif
}
