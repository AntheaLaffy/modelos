/* SPDX-License-Identifier: MIT */
/* Generic memory half of state-image restore. All GPU contents stay opaque. */
#include "ctrl/ctrl2080/ctrl2080gr.h"
struct state_allocation {NvU32 cls,client,device,old_memory;unsigned char params[128];};
struct state_mapping {NvU32 allocation;NvU64 va,bytes,offset;};
struct state_chunk {NvU32 allocation;NvU64 offset,source,bytes;};
struct state_channel {NvU32 old_handle,fifo_allocation,userd_allocation;NvU64 fifo_offset,userd_offset;NvU32 entries;};
struct state_submission {NvU32 channel,first,chunks;NvU64 entries_source;NvU32 entries,completion_allocation;NvU64 completion_offset,completion_source;NvU32 completion_value,setup,gpu_first,gpu_count;};
struct state_input {NvU32 allocation;NvU64 offset;};
struct state_gpu_completion {NvU32 allocation;NvU64 offset,source,value;NvU32 reset;};
/* Optional service accounting. Submission bytes and ordering are unchanged. */
static struct {
 bool enabled,valid,backend_clock;u64 launch_ns,first_gpu,last_gpu;
 void *timer;
} state_profile;
static u64 state_gpu_time(struct l1_context *c)
{
 if(!state_profile.timer)return 0;
 u32 high,low,again;
 do {high=readl((char __iomem *)state_profile.timer+0x84);low=readl((char __iomem *)state_profile.timer+0x80);again=readl((char __iomem *)state_profile.timer+0x84);}while(high!=again);
 return ((u64)(high&0x1fffffff)<<32)|(low&0xffffffe0);
}
struct state_resource {NvU32 old_handle,parent,cls,size;unsigned char params[376];};
struct state_control {NvU32 object,command,size;unsigned char params[8];};
#include "state-data.h"
#ifndef STATE_INPUT_RECORDS
#define STATE_INPUT_RECORDS 0
#endif
#ifndef STATE_IMAGE_BYTES
#define STATE_IMAGE_BYTES STATE_PAYLOAD_BYTES
#endif
static struct {NvHandle handle;void *cpu;NvU64 bytes;} state_memory[ARRAY_SIZE(state_allocations)];
/* Controlled RM experiments; default restores the captured policy exactly. */
enum {STATE_POLICY_ORIGINAL,STATE_POLICY_PAGES,STATE_POLICY_REVERSE,STATE_POLICY_PITCH,STATE_POLICY_COMPRESS,STATE_POLICY_TENANT};
static unsigned state_policy;
static NvU64 state_policy_page[ARRAY_SIZE(state_allocations)];
static int __init state_policy_arg(char *s)
{
 const char *names[]={"original","largest-pages","reverse","pitch","compress","single-tenant"};
 for(unsigned i=0;i<ARRAY_SIZE(names);i++)if(!strcmp(s,names[i])){state_policy=i;return 1;}
 return 0;
}
__setup("modelos_image_policy=",state_policy_arg);
static bool state_page_eligible(unsigned allocation,NvU64 size,NvU64 page)
{
 if(size<page||size%page)return false;
 bool mapped=false;
 for(unsigned i=0;i<ARRAY_SIZE(state_mappings);i++){
  const struct state_mapping *m=&state_mappings[i];if(m->allocation!=allocation)continue;
  if((m->va|m->bytes|m->offset)&(page-1))return false;
  mapped=true;
 }
 return mapped;
}
static bool state_queue_allocation(unsigned allocation)
{
#if STATE_HAS_CHANNELS
 NvHandle h=state_allocations[allocation].old_memory;
 for(unsigned i=0;i<ARRAY_SIZE(state_resources);i++)if(state_resources[i].cls==0xc96f){
  const NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS *p=(const void *)state_resources[i].params;
  if(h && p->hObjectBuffer==h)return true;
  for(unsigned n=0;n<ARRAY_SIZE(p->hUserdMemory);n++)if(h && p->hUserdMemory[n]==h)return true;
 }
#endif
 return false;
}
static NV_STATUS state_copy_snapshot(void *source,bool keep_queues)
{
 for(unsigned i=0;i<ARRAY_SIZE(state_allocations);i++){
  if(keep_queues && state_queue_allocation(i))continue;
  for(NvU64 off=0;off<state_memory[i].bytes;off+=0x10000){
   memset_io((char __iomem *)state_memory[i].cpu+off,0,min_t(NvU64,0x10000,state_memory[i].bytes-off));cond_resched();
  }
  pr_info("IMAGE_ZERO_DONE allocation=%u\n",i);
 }
 for(unsigned i=0;i<ARRAY_SIZE(state_chunks);i++){
  const struct state_chunk *p=&state_chunks[i];
  if(keep_queues && state_queue_allocation(p->allocation))continue;
  if(p->offset+p->bytes>state_memory[p->allocation].bytes)return NV_ERR_INVALID_ARGUMENT;
  for(NvU64 n=0;n<p->bytes;n+=0x10000){
   memcpy_toio((char __iomem *)state_memory[p->allocation].cpu+p->offset+n,(char *)source+p->source+n,min_t(NvU64,0x10000,p->bytes-n));cond_resched();
  }
 }
 wmb();return NV_OK;
}
#if STATE_HAS_CHANNELS
static NvHandle state_handles[ARRAY_SIZE(state_resources)];
static NvU32 state_tokens[ARRAY_SIZE(state_resources)];
static NvHandle state_binding(struct l1_context *c,NvHandle old)
{
 if(!old)return 0;
 if(old==STATE_OLD_CLIENT)return c->client;
 if(old==STATE_OLD_DEVICE)return c->device;
 if(old==STATE_OLD_SUB)return c->sub;
 if(old==STATE_OLD_VA)return c->resources[L1_VA].value;
 for(unsigned i=0;i<ARRAY_SIZE(state_allocations);i++)if(state_allocations[i].old_memory==old)return state_memory[i].handle;
 for(unsigned i=0;i<ARRAY_SIZE(state_resources);i++)if(state_resources[i].old_handle==old && state_handles[i])return state_handles[i];
 pr_err("IMAGE_HANDLE_UNBOUND old=%x\n",old);return 0;
}
static NV_STATUS state_bind(struct l1_context *c,NvHandle *field)
{
 NvHandle old=*field;if(!old)return NV_OK;
 *field=state_binding(c,old);return *field?NV_OK:NV_ERR_INVALID_OBJECT_HANDLE;
}
static NV_STATUS state_restore_channels(struct l1_context *c)
{
 /* Fresh hardware queue cursors are typed GPU-written fields, not captured work. */
 for(unsigned i=0;i<ARRAY_SIZE(state_allocations);i++)if(state_queue_allocation(i))memset_io((void __iomem *)state_memory[i].cpu,0,state_memory[i].bytes);
 wmb();
 for(unsigned i=0;i<ARRAY_SIZE(state_resources);i++){
  const struct state_resource *r=&state_resources[i];unsigned char data[376] __aligned(8);
  NV_STATUS status;NvHandle parent=state_binding(c,r->parent);
  if(!parent)return NV_ERR_INVALID_OBJECT_HANDLE;
  memcpy(data,r->params,r->size);
#define BIND(field) do {status=state_bind(c,&(field));if(status!=NV_OK)return status;} while(0)
  switch(r->cls){
  case 0xa06c:{NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS *p=(void *)data;
   if(r->size!=sizeof(*p))return NV_ERR_INVALID_ARGUMENT;
   BIND(p->hObjectError);BIND(p->hObjectEccError);BIND(p->hVASpace);break;}
  case 0x9067:{NV_CTXSHARE_ALLOCATION_PARAMETERS *p=(void *)data;
   if(r->size!=sizeof(*p))return NV_ERR_INVALID_ARGUMENT;BIND(p->hVASpace);break;}
  case 0xc96f:{NV_CHANNELGPFIFO_ALLOCATION_PARAMETERS *p=(void *)data;
   if(r->size!=sizeof(*p))return NV_ERR_INVALID_ARGUMENT;
   BIND(p->hObjectError);BIND(p->hObjectBuffer);BIND(p->hContextShare);
   BIND(p->hVASpace);BIND(p->hHandleVASpace);
   for(unsigned n=0;n<ARRAY_SIZE(p->hUserdMemory);n++)BIND(p->hUserdMemory[n]);break;}
  case 0xc661:case 0xcec0:case 0xcab5:break;
  default:return NV_ERR_NOT_SUPPORTED;
  }
#undef BIND
  status=l1_alloc(c,parent,&state_handles[i],r->cls,r->size?data:NULL,r->size);
  pr_info("IMAGE_RESOURCE old=%x new=%x class=%x status=%x\n",r->old_handle,state_handles[i],r->cls,status);
  if(status!=NV_OK)return status;
  if(r->cls==0xc96f){
   NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS token={0};
   status=modelos_rm_control(c->stack,c->client,state_handles[i],NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,&token,sizeof(token));
   if(status!=NV_OK)return status;state_tokens[i]=token.workSubmitToken;
  }
 }
 for(unsigned i=0;i<ARRAY_SIZE(state_controls);i++){
  const struct state_control *p=&state_controls[i];unsigned char data[8];memcpy(data,p->params,p->size);
  NV_STATUS status=modelos_rm_control(c->stack,c->client,state_binding(c,p->object),p->command,data,p->size);
  if(status!=NV_OK)return status;
 }
 if(state_policy==STATE_POLICY_TENANT){
  for(unsigned i=0;i<ARRAY_SIZE(state_resources);i++){
   const struct state_resource *r=&state_resources[i];NV_STATUS changed=NV_OK;
   if(r->cls==0xa06c){
    NVA06C_CTRL_SET_TIMESLICE_PARAMS p={.timesliceUs=100000};
    changed=modelos_rm_control(c->stack,c->client,state_handles[i],NVA06C_CTRL_CMD_SET_TIMESLICE,&p,sizeof(p));
   }else if(r->cls==0xcec0){
    NV2080_CTRL_GR_SET_CTXSW_PREEMPTION_MODE_PARAMS p={.flags=1,.hChannel=state_binding(c,r->parent),.cilpPreemptMode=NV2080_CTRL_SET_CTXSW_PREEMPTION_MODE_COMPUTE_WFI};
    changed=modelos_rm_control(c->stack,c->client,c->sub,NV2080_CTRL_CMD_GR_SET_CTXSW_PREEMPTION_MODE,&p,sizeof(p));
   }else continue;
   pr_info("IMAGE_POLICY_TENANT class=%x status=%x\n",r->cls,changed);
   if(changed!=NV_OK)return changed;
  }
 }
 NV_STATUS status=modelos_rm_map_cpu(c->stack,c->client,c->sub,state_binding(c,STATE_DOORBELL_HANDLE),0,0x10000,&c->doorbell,NVOS33_FLAGS_ACCESS_WRITE_ONLY);
 /* CUDA's BAR1 doorbell alias does not expose the timer. Its retained BAR0
  * USERMODE object supplies the ordinary read-only hardware timer mapping. */
 for(unsigned i=0;i<ARRAY_SIZE(state_resources);i++)if(state_resources[i].cls==0xc661&&(!state_resources[i].size||!state_resources[i].params[0])){
  NV_STATUS timer=modelos_rm_map_cpu(c->stack,c->client,c->sub,state_handles[i],0,0x10000,&state_profile.timer,NVOS33_FLAGS_ACCESS_READ_ONLY);
  if(timer!=NV_OK)state_profile.timer=NULL;
  pr_info("IMAGE_PROFILE_TIMER bar0=1 status=%x available=%u\n",timer,!!state_profile.timer);break;
 }
 pr_info("IMAGE_CHANNELS_RESTORED objects=%zu doorbell_status=%x no_submission=1\n",ARRAY_SIZE(state_resources),status);
 return status;
}
#endif
#if STATE_HAS_SUBMISSIONS
static NvU64 state_output_token(unsigned batch)
{
 void __iomem *p=(char __iomem *)state_memory[STATE_OUTPUT_ALLOCATION].cpu+STATE_OUTPUT_OFFSET+(NvU64)STATE_OUTPUT_BYTES*batch;
 return STATE_OUTPUT_BYTES==4?readl(p):readq(p);
}

static NvU32 state_put[ARRAY_SIZE(state_channels)];
static void state_prepare_counters(void *source)
{
 for(unsigned i=0;i<ARRAY_SIZE(state_counter_resets);i++){
  const struct state_chunk *p=&state_counter_resets[i];
  memcpy_toio((char __iomem *)state_memory[p->allocation].cpu+p->offset,(char *)source+p->source,p->bytes);
 }
 wmb();
}
/* Recorded CPU-visible pages also contain GPU-written progress fields.
 * Those fields keep live ownership until the next program boundary. */
static void state_copy_host_chunk(void *source,const struct state_chunk *p)
{
 NvU64 begin=p->offset,end=p->offset+p->bytes;
 for(unsigned i=0;i<ARRAY_SIZE(state_counter_resets);i++){
  const struct state_chunk *counter=&state_counter_resets[i];
  if(counter->allocation!=p->allocation || counter->offset>=end || counter->offset+counter->bytes<=begin)continue;
  NvU64 stop=max(begin,min(end,counter->offset));
  if(stop>begin)memcpy_toio((char __iomem *)state_memory[p->allocation].cpu+begin,(char *)source+p->source+begin-p->offset,stop-begin);
  begin=max(begin,min(end,counter->offset+counter->bytes));
 }
 if(end>begin)memcpy_toio((char __iomem *)state_memory[p->allocation].cpu+begin,(char *)source+p->source+begin-p->offset,end-begin);
}
struct state_pending {
 const struct state_submission *submission;
 void __iomem *completion;
 NvU64 deadline,gpu_start;
};
static NV_STATUS state_submit_prepared(struct l1_context *c,void *source,const struct state_submission *s,bool copy_payload,struct state_pending *pending)
{
 u64 profile_start=state_profile.enabled?ktime_get_ns():0,gpu_start=0;
 unsigned channel;NvU32 token=0;
 for(channel=0;channel<ARRAY_SIZE(state_channels);channel++)if(state_channels[channel].old_handle==s->channel)break;
 if(channel==ARRAY_SIZE(state_channels))return NV_ERR_INVALID_OBJECT_HANDLE;
 const struct state_channel *q=&state_channels[channel];
 for(unsigned i=0;i<ARRAY_SIZE(state_resources);i++)if(state_resources[i].old_handle==s->channel)token=state_tokens[i];
 if(!token)return NV_ERR_INVALID_DATA;
 for(unsigned i=0;copy_payload&&i<s->chunks;i++){
  const struct state_chunk *p=&state_stream_chunks[s->first+i];
  if(state_queue_allocation(p->allocation))continue;
  if(p->offset+p->bytes>state_memory[p->allocation].bytes)return NV_ERR_INVALID_ARGUMENT;
  state_copy_host_chunk(source,p);
 }
 void __iomem *completion=(char __iomem *)state_memory[s->completion_allocation].cpu+s->completion_offset;
 for(unsigned i=0;i<s->gpu_count;i++){
  const struct state_gpu_completion *g=&state_gpu_completions[s->gpu_first+i];
  if(g->reset)memcpy_toio((char __iomem *)state_memory[g->allocation].cpu+g->offset,(char *)source+g->source,8);
 }
 /* Restore the observed pre-publication GPU-written counter bytes. */
 memcpy_toio(completion,(char *)source+s->completion_source,16);
 for(unsigned i=0;i<s->entries;i++){
  NvU32 slot=state_put[channel]++%q->entries;
  memcpy_toio((char __iomem *)state_memory[q->fifo_allocation].cpu+q->fifo_offset+8ULL*slot,(char *)source+s->entries_source+8ULL*i,8);
 }
 if(state_profile.enabled&&!state_profile.backend_clock){gpu_start=state_gpu_time(c);if(!state_profile.first_gpu)state_profile.first_gpu=gpu_start;}
 wmb();writel(state_put[channel]%q->entries,(char __iomem *)state_memory[q->userd_allocation].cpu+q->userd_offset+0x8c);wmb();
 writel(token,(char __iomem *)c->doorbell+0x90);
 if(state_profile.enabled)state_profile.launch_ns+=ktime_get_ns()-profile_start;
 pending->submission=s;pending->completion=completion;pending->gpu_start=gpu_start;
 pending->deadline=ktime_get_ns()+5ULL*NSEC_PER_SEC;
 return NV_OK;
}
/* A single observation, with the same recorded completion fence as replay.
 * A root completion alone is insufficient when the graph has other channels. */
static NV_STATUS state_fence_timeout(const struct state_pending *pending)
{
 const struct state_submission *s=pending->submission;
 pr_err("IMAGE_FENCE_TIMEOUT channel=%u root=%08x expected=%08x gpu_counters=%u\n",s->channel,readl(pending->completion),s->completion_value,s->gpu_count);
 for(unsigned i=0;i<s->gpu_count;i++){
  const struct state_gpu_completion *g=&state_gpu_completions[s->gpu_first+i];
  pr_err("IMAGE_FENCE_COUNTER allocation=%u offset=%llu value=%llu expected=%llu\n",g->allocation,g->offset,readq((char __iomem *)state_memory[g->allocation].cpu+g->offset),g->value);
 }
 return NV_ERR_TIMEOUT;
}
static NV_STATUS state_poll_prepared(struct state_pending *pending,bool *done)
{
 const struct state_submission *s=pending->submission;*done=false;
 if(readl(pending->completion)!=s->completion_value){
  return ktime_get_ns()<pending->deadline?NV_OK:state_fence_timeout(pending);
 }
 dma_rmb();
 for(unsigned i=0;i<s->gpu_count;i++){
  const struct state_gpu_completion *g=&state_gpu_completions[s->gpu_first+i];
  void __iomem *counter=(char __iomem *)state_memory[g->allocation].cpu+g->offset;
  if(readq(counter)!=g->value)return ktime_get_ns()<pending->deadline?NV_OK:state_fence_timeout(pending);
 }
 dma_rmb();
 if(state_profile.enabled&&!state_profile.backend_clock){
  u64 timestamp=readq((char __iomem *)pending->completion+8);state_profile.last_gpu=timestamp;
  if(timestamp<pending->gpu_start||timestamp-pending->gpu_start>5ULL*NSEC_PER_SEC)state_profile.valid=false;
 }
 *done=true;return NV_OK;
}
static NV_STATUS state_replay_prepared(struct l1_context *c,void *source,const struct state_submission *s,bool copy_payload)
{
 struct state_pending pending;bool done=false;
 NV_STATUS status=state_submit_prepared(c,source,s,copy_payload,&pending);
 if(status!=NV_OK)return status;
 while(!done){status=state_poll_prepared(&pending,&done);if(status!=NV_OK)return status;if(!done){cpu_relax();cond_resched();}}
 return NV_OK;
}
/* CUDA's recorded, same-channel entries, with compatible resident command
 * versions. Only GP_PUT publication is grouped; every GPU packet is unchanged. */
static NV_STATUS state_replay_group(struct l1_context *c,void *source,const struct state_submission *s,unsigned count)
{
 if(!count)return NV_ERR_INVALID_ARGUMENT;
 u64 start=state_profile.enabled?ktime_get_ns():0;unsigned channel;NvU32 token=0,total=0;
 for(channel=0;channel<ARRAY_SIZE(state_channels);channel++)if(state_channels[channel].old_handle==s[0].channel)break;
 if(channel==ARRAY_SIZE(state_channels))return NV_ERR_INVALID_OBJECT_HANDLE;
 const struct state_channel *q=&state_channels[channel];
 for(unsigned i=0;i<ARRAY_SIZE(state_resources);i++)if(state_resources[i].old_handle==s[0].channel)token=state_tokens[i];
 if(!token)return NV_ERR_INVALID_DATA;
 for(unsigned i=0;i<count;i++){if(s[i].channel!=s[0].channel)return NV_ERR_INVALID_ARGUMENT;total+=s[i].entries;}
 if(total>=q->entries)return NV_ERR_INVALID_ARGUMENT;
 for(unsigned n=0;n<count;n++){
  const struct state_submission *part=&s[n];
  for(unsigned i=0;i<part->gpu_count;i++){
   const struct state_gpu_completion *g=&state_gpu_completions[part->gpu_first+i];
   if(g->reset)memcpy_toio((char __iomem *)state_memory[g->allocation].cpu+g->offset,(char *)source+g->source,8);
  }
  memcpy_toio((char __iomem *)state_memory[part->completion_allocation].cpu+part->completion_offset,(char *)source+part->completion_source,16);
  for(unsigned i=0;i<part->entries;i++){
   NvU32 slot=state_put[channel]++%q->entries;
   memcpy_toio((char __iomem *)state_memory[q->fifo_allocation].cpu+q->fifo_offset+8ULL*slot,(char *)source+part->entries_source+8ULL*i,8);
  }
 }
 wmb();writel(state_put[channel]%q->entries,(char __iomem *)state_memory[q->userd_allocation].cpu+q->userd_offset+0x8c);wmb();writel(token,(char __iomem *)c->doorbell+0x90);
 if(start)state_profile.launch_ns+=ktime_get_ns()-start;
 for(unsigned n=0;n<count;n++){
  const struct state_submission *part=&s[n];bool later=false;
  for(unsigned j=n+1;j<count;j++)if(s[j].completion_allocation==part->completion_allocation&&s[j].completion_offset==part->completion_offset)later=true;
  if(!later){
   void __iomem *address=(char __iomem *)state_memory[part->completion_allocation].cpu+part->completion_offset;u64 deadline=ktime_get_ns()+5ULL*NSEC_PER_SEC;
   while(readl(address)!=part->completion_value&&ktime_get_ns()<deadline){cpu_relax();cond_resched();}
   dma_rmb();if(readl(address)!=part->completion_value)return NV_ERR_TIMEOUT;
  }
  for(unsigned i=0;i<part->gpu_count;i++){
   const struct state_gpu_completion *g=&state_gpu_completions[part->gpu_first+i];later=false;
   for(unsigned j=n;j<count;j++)for(unsigned k=j==n?i+1:0;k<s[j].gpu_count;k++){
    const struct state_gpu_completion *next=&state_gpu_completions[s[j].gpu_first+k];if(next->allocation==g->allocation&&next->offset==g->offset)later=true;
   }
   if(later)continue;
   void __iomem *address=(char __iomem *)state_memory[g->allocation].cpu+g->offset;u64 deadline=ktime_get_ns()+5ULL*NSEC_PER_SEC;
   while(readq(address)!=g->value&&ktime_get_ns()<deadline){cpu_relax();cond_resched();}
   dma_rmb();if(readq(address)!=g->value)return NV_ERR_TIMEOUT;
  }
 }
 return NV_OK;
}
static NV_STATUS state_replay_submission(struct l1_context *c,void *source,const struct state_submission *s)
{return state_replay_prepared(c,source,s,true);}
#if STATE_HAS_REQUEST
/* The engine adapter supplies only tensor/KV layout, never per-kernel data. */
static void __iomem *state_input(unsigned i){return (char __iomem *)state_memory[state_inputs[i].allocation].cpu+state_inputs[i].offset;}
#if !STATE_INPUT_RECORDS
static NvU64 state_request_kv[STATE_REQUEST_BATCH][STATE_INITIAL_POSITION+STATE_REQUEST_OUTPUTS];
#endif
static void state_request_inputs(void *source,unsigned step,const NvU64 *tokens)
{
#if STATE_INPUT_RECORDS
 for(unsigned n=0;n<state_input_steps[step][1];n++){
  const struct state_chunk *p=&state_input_chunks[state_input_steps[step][0]+n];
  memcpy_toio((char __iomem *)state_memory[p->allocation].cpu+p->offset,(char *)source+p->source,p->bytes);
 }
 for(unsigned b=0;b<STATE_REQUEST_BATCH;b++){
  void __iomem *p=(char __iomem *)state_input(0)+(NvU64)STATE_INPUT_TOKEN_BYTES*b;
  if(STATE_INPUT_TOKEN_BYTES==4)writel(tokens[b],p);else writeq(tokens[b],p);
 }
#else
 NvU64 position=STATE_INITIAL_POSITION+step,length=position+1;
#if !STATE_METADATA_IN_IMAGE
 writel(0,state_input(4));
#endif
 for(unsigned batch=0;batch<STATE_REQUEST_BATCH;batch++){
  NvU64 cache=step?state_free_slots[(step-1)*STATE_REQUEST_BATCH+batch]:state_initial_caches[batch];
  state_request_kv[batch][position]=cache;
  writeq(tokens[batch],(char __iomem *)state_input(0)+8ULL*batch);
  writeq(position,(char __iomem *)state_input(1)+8ULL*batch);
  writeq(length,(char __iomem *)state_input(2)+8ULL*batch);
  writeq(cache,(char __iomem *)state_input(3)+8ULL*batch);
#if !STATE_METADATA_IN_IMAGE
  writel((batch+1)*length,(char __iomem *)state_input(4)+4ULL*(batch+1));
  memcpy_toio((char __iomem *)state_input(5)+8ULL*batch*length,state_request_kv[batch],8*length);
  writel(state_splits[step*STATE_REQUEST_BATCH+batch],(char __iomem *)state_input(8)+4ULL*batch);
#endif
  writel(cache,(char __iomem *)state_input(6)+4*(state_request_rows[batch]*STATE_REQUEST_STRIDE+position));
 }
#endif
 wmb();
}
static NV_STATUS state_replay_request(struct l1_context *c,void *source,unsigned repeat)
{
 NvU64 tokens[STATE_REQUEST_BATCH],start=ktime_get_ns();
 bool candidates[STATE_REQUEST_BATCH][STATE_REQUEST_BATCH];
 memcpy(tokens,state_initial_tokens,sizeof(tokens));
 for(unsigned b=0;b<STATE_REQUEST_BATCH;b++)for(unsigned r=0;r<STATE_REQUEST_BATCH;r++)candidates[b][r]=tokens[b]==state_reference[r];
#if !STATE_INPUT_RECORDS
 for(unsigned batch=0;batch<STATE_REQUEST_BATCH;batch++)memcpy(state_request_kv[batch],state_initial_kv+batch*(STATE_INITIAL_POSITION+1),8*(STATE_INITIAL_POSITION+1));
#endif
 for(unsigned step=0;step+1<STATE_REQUEST_OUTPUTS;step++){
  state_prepare_counters(source);
  state_request_inputs(source,step,tokens);
  for(unsigned i=0;i<ARRAY_SIZE(state_submissions);i++)if(!state_submissions[i].setup){
   NV_STATUS status=state_replay_submission(c,source,&state_submissions[i]);if(status!=NV_OK)return status;
  }
  for(unsigned batch=0;batch<STATE_REQUEST_BATCH;batch++){
   tokens[batch]=state_output_token(batch);
   bool any=false;
   for(unsigned r=0;r<STATE_REQUEST_BATCH;r++){
    candidates[batch][r] &= tokens[batch]==state_reference[(step+1)*STATE_REQUEST_BATCH+r];
    any |= candidates[batch][r];
   }
   if(!any){
    pr_err("IMAGE_REQUEST_MISMATCH repeat=%u step=%u batch=%u position=%llu token=%llu\n",repeat,step,batch,STATE_INITIAL_POSITION+step,tokens[batch]);return NV_ERR_INVALID_DATA;
   }
  }
 }
 NvU64 elapsed=ktime_get_ns()-start;
 /* Preserve reference multiplicities even when different requests share a prefix.
  * References are only a gate; every next GPU input came from native output. */
 for(unsigned r=0;r<STATE_REQUEST_BATCH;r++){
  unsigned observed=0,expected=0;
  for(unsigned b=0;b<STATE_REQUEST_BATCH;b++){
   bool same=true;
   observed+=candidates[b][r];
   for(unsigned t=0;t<STATE_REQUEST_OUTPUTS;t++)if(state_reference[t*STATE_REQUEST_BATCH+b]!=state_reference[t*STATE_REQUEST_BATCH+r]){same=false;break;}
   expected+=same;
  }
  if(observed!=expected){pr_err("IMAGE_REQUEST_MULTIPLICITY reference=%u observed=%u expected=%u\n",r,observed,expected);return NV_ERR_INVALID_DATA;}
 }
 pr_info("IMAGE_REQUEST_REPLAY repeat=%u native_tokens=%u stock_prefill_tokens=%u exact=1 elapsed_ns=%llu cpl=0 mm=none\n",repeat,STATE_REQUEST_BATCH*(STATE_REQUEST_OUTPUTS-1),STATE_REQUEST_BATCH,elapsed);
 return NV_OK;
}
#endif
static NV_STATUS state_replay_streams(struct l1_context *c,void *source)
{
 unsigned first=0;
 while(first<ARRAY_SIZE(state_submissions) && state_submissions[first].setup){
  NV_STATUS status=state_replay_submission(c,source,&state_submissions[first++]);if(status!=NV_OK)return status;
 }
 NV_STATUS status=state_copy_snapshot(source,true);if(status!=NV_OK)return status;
#if STATE_HAS_REQUEST
 for(unsigned repeat=0;repeat<4;repeat++){
  status=state_replay_request(c,source,repeat);if(status!=NV_OK)return status;
 }
 pr_info("IMAGE_REQUEST_PASS native_tokens=%u references=%u warm_repeats=3 cpl=0 mm=none\n",4*STATE_REQUEST_BATCH*(STATE_REQUEST_OUTPUTS-1),STATE_REQUEST_BATCH*STATE_REQUEST_OUTPUTS);
#else
 for(unsigned repeat=0;repeat<STATE_PLAN_REPEATS;repeat++){
  NvU64 start=ktime_get_ns(),graph_ns=0;
  state_prepare_counters(source);
  for(unsigned i=first;i<ARRAY_SIZE(state_submissions);i++){
   status=state_replay_submission(c,source,&state_submissions[i]);if(status!=NV_OK)return status;
   if(!graph_ns)graph_ns=ktime_get_ns()-start;
  }
  NvU64 elapsed=ktime_get_ns()-start;
  for(unsigned b=0;b<ARRAY_SIZE(state_plan_reference);b++){
   NvU64 token=state_output_token(b);
   if(token!=state_plan_reference[b]){
    pr_err("IMAGE_PLAN_MISMATCH repeat=%u batch=%u token=%llu expected=%llu\n",repeat,b,token,state_plan_reference[b]);return NV_ERR_INVALID_DATA;
   }
  }
  pr_info("IMAGE_PLAN_REPLAY repeat=%u native_tokens=%zu exact=1 graph_ns=%llu elapsed_ns=%llu cpl=0 mm=none\n",repeat,ARRAY_SIZE(state_plan_reference),graph_ns,elapsed);
 }
#endif
 return NV_OK;
}
#endif
static NV_STATUS state_restore_allocations(struct l1_context *c)
{
 static_assert(sizeof(NV_MEMORY_ALLOCATION_PARAMS)==128);
 for(unsigned order=0;order<ARRAY_SIZE(state_allocations);order++){
  unsigned i=state_policy==STATE_POLICY_REVERSE?ARRAY_SIZE(state_allocations)-1-order:order;
  const struct state_allocation *a=&state_allocations[i];NV_MEMORY_ALLOCATION_PARAMS p;
  memcpy(&p,a->params,sizeof(p));
  /* Reuse L1's CPU mapping policy: RM allocation and WC alias must agree.
   * GPU contents, virtual addresses, page kind and shader parameters are opaque. */
  if(a->cls==0x40)p.attr=(p.attr&~(7U<<29))|(NVOS32_ATTR_COHERENCY_WRITE_COMBINE<<29);
  if(a->cls==0x40&&state_policy==STATE_POLICY_PAGES){
   NvU64 page=state_page_eligible(i,p.size,512ULL<<20)?512ULL<<20:state_page_eligible(i,p.size,2ULL<<20)?2ULL<<20:0;
   if(page){p.attr=(p.attr&~(3U<<23))|(NVOS32_ATTR_PAGE_SIZE_HUGE<<23);p.attr2=(p.attr2&~(3U<<20))|((page==(512ULL<<20)?NVOS32_ATTR2_PAGE_SIZE_HUGE_512MB:NVOS32_ATTR2_PAGE_SIZE_HUGE_2MB)<<20);state_policy_page[i]=page;}
  }
  /* Limit compression to large tensor/workspace backings, not small command
   * or queue objects. RM owns compression metadata and may reject the request. */
  if(a->cls==0x40&&p.size>=(64ULL<<20)&&state_policy==STATE_POLICY_COMPRESS)p.attr=(p.attr&~(3U<<12))|(NVOS32_ATTR_COMPR_REQUIRED<<12);
  if(p.owner==a->client)p.owner=c->client;
  else if(p.owner==a->device)p.owner=c->device;
  else if(p.owner){pr_err("IMAGE_OWNER_UNBOUND allocation=%u owner=%x\n",i,p.owner);return NV_ERR_NOT_SUPPORTED;}
  if(p.hVASpace){pr_err("IMAGE_VAS_UNBOUND allocation=%u vas=%x\n",i,p.hVASpace);return NV_ERR_NOT_SUPPORTED;}
  NV_STATUS status=l1_alloc(c,c->device,&state_memory[i].handle,a->cls,&p,sizeof(p));
  pr_info("IMAGE_ALLOC allocation=%u class=%x bytes=%llu status=%x\n",i,a->cls,p.size,status);
  if(state_policy&&a->cls==0x40)pr_info("IMAGE_POLICY_ALLOC policy=%u allocation=%u attr=%x attr2=%x kind=%u physical=%llx page=%llu status=%x\n",state_policy,i,p.attr,p.attr2,p.format,p.offset,state_policy_page[i],status);
  if(status!=NV_OK)return status;state_memory[i].bytes=p.size;
 }
 for(unsigned i=0;i<ARRAY_SIZE(state_mappings);i++){
  const struct state_mapping *m=&state_mappings[i];NVOS46_PARAMETERS p={0};
  p.hClient=c->client;p.hDevice=c->device;p.hDma=c->virt;p.hMemory=state_memory[m->allocation].handle;
  p.offset=m->offset;p.length=m->bytes;p.dmaOffset=m->va;p.flags=1U<<15;
  if(state_policy_page[m->allocation])p.flags|=(state_policy_page[m->allocation]==(512ULL<<20)?NVOS46_FLAGS_PAGE_SIZE_512M:NVOS46_FLAGS_PAGE_SIZE_HUGE)<<8;
  if(state_policy==STATE_POLICY_PITCH&&state_allocations[m->allocation].cls==0x40){p.flags|=NVOS46_FLAGS_PAGE_KIND_OVERRIDE_YES<<19;p.kindOverride=0;}
  NV_STATUS status=modelos_rm_map_dma(c->stack,&p);
  pr_info("IMAGE_FIXED_VA allocation=%u requested=%llx returned=%llx bytes=%llu offset=%llu status=%x\n",m->allocation,m->va,p.dmaOffset,m->bytes,m->offset,status);
  if(status!=NV_OK)return status;if(p.dmaOffset!=m->va)return NV_ERR_INVALID_ADDRESS;
 }
 for(unsigned i=0;i<ARRAY_SIZE(state_allocations);i++){
  NvU32 cache=state_allocations[i].cls==0x40?NVOS33_FLAGS_CACHING_TYPE_WRITECOMBINED:NVOS33_FLAGS_CACHING_TYPE_DEFAULT;
  NV_STATUS status=modelos_rm_map_cpu(c->stack,c->client,c->sub,state_memory[i].handle,0,state_memory[i].bytes,&state_memory[i].cpu,cache<<23);
  pr_info("IMAGE_CPU_MAP allocation=%u bytes=%llu cache=%u status=%x\n",i,state_memory[i].bytes,cache,status);
  if(status!=NV_OK){pr_err("IMAGE_CPU_MAP allocation=%u status=%x\n",i,status);return status;}
 }
 return NV_OK;
}
static NV_STATUS state_image_restore(struct l1_context *c)
{
 NV_STATUS status=state_restore_allocations(c);
 if(status!=NV_OK)return status;
 void *source=memremap(0x100000000ULL,STATE_IMAGE_BYTES,MEMREMAP_WB);
 if(!source)return NV_ERR_NO_MEMORY;
 status=state_copy_snapshot(source,false);
#if STATE_HAS_CHANNELS
 if(status==NV_OK)status=state_restore_channels(c);
#endif
#if STATE_HAS_SUBMISSIONS
 if(status==NV_OK)status=state_replay_streams(c,source);
#endif
 memunmap(source);if(status!=NV_OK)return status;
 pr_info("IMAGE_STATE_RESTORED allocations=%zu mappings=%zu bytes=%llu submitted=%u cpl=0 mm=none\n",ARRAY_SIZE(state_allocations),ARRAY_SIZE(state_mappings),(NvU64)STATE_IMAGE_BYTES,STATE_HAS_SUBMISSIONS);
 return NV_OK;
}
