/* SPDX-License-Identifier: MIT */
/* Opaque production programs; Rust owns admission, lifetime and scheduling. */
#include "core.h"
#include "backend.h"
#include "family-data.h"
static struct l1_context generic_context;
static void *generic_payload;
static bool generic_ready;
static bool generic_bar_output;
static int __init generic_bar_arg(char *s){generic_bar_output=!strcmp(s,"1");return 1;}
__setup("modelos_generic_bar_output=",generic_bar_arg);
static bool generic_binding_probe,generic_binding_probed;
static int __init generic_binding_probe_arg(char *s){generic_binding_probe=!strcmp(s,"1");return 1;}
__setup("modelos_generic_binding_probe=",generic_binding_probe_arg);
static unsigned long long generic_logits_probe;
static int __init generic_logits_probe_arg(char *s){if(kstrtoull(s,0,&generic_logits_probe))generic_logits_probe=0;return 1;}
__setup("modelos_generic_probe_logits=",generic_logits_probe_arg);
static unsigned long long generic_probe_words[16];
static unsigned generic_probe_word_count;
static int __init generic_probe_words_arg(char *s)
{
 char *word;
 while((word=strsep(&s,","))&&generic_probe_word_count<ARRAY_SIZE(generic_probe_words))
  if(!kstrtoull(word,0,&generic_probe_words[generic_probe_word_count]))generic_probe_word_count++;
 return 1;
}
__setup("modelos_generic_probe_words=",generic_probe_words_arg);
static unsigned generic_prefill_gap_us;
static bool generic_prefill_gap_logged;
static int __init generic_prefill_gap_arg(char *s)
{if(kstrtouint(s,0,&generic_prefill_gap_us)||generic_prefill_gap_us>10000)generic_prefill_gap_us=0;return 1;}
__setup("modelos_generic_prefill_gap_us=",generic_prefill_gap_arg);
/* Unqualified grouping is opt-in; the original packet sequence is the control. */
static unsigned generic_launch_mode=1;
static bool generic_async=true;
static int __init generic_async_arg(char *s){generic_async=strcmp(s,"0")!=0;return 1;}
__setup("modelos_generic_async=",generic_async_arg);
int mos_engine_async(void){return generic_async;}
static int __init generic_launch_arg(char *s)
{if(!strcmp(s,"original"))generic_launch_mode=0;else if(!strcmp(s,"resident"))generic_launch_mode=1;else if(!strcmp(s,"grouped"))generic_launch_mode=2;else return 0;return 1;}
__setup("modelos_generic_launch=",generic_launch_arg);
static bool generic_use_resident(const struct generic_program *p){return p->resident&&generic_launch_mode;}
static unsigned generic_first;
static const struct generic_program *generic_resident_program;
/* One recorded CUDA whole-graph publication. Its immutable bytes stay at the
 * captured VAs; only bytes observed changing after execution are reset. */
static u64 generic_prepare(const struct generic_program *p)
{
 if(!generic_use_resident(p))return 0;
 u64 start=state_profile.enabled?ktime_get_ns():0;
 if(generic_resident_program!=p){
  for(unsigned n=0;n<p->count;n++){
   const struct state_submission *submission=&state_submissions[generic_first+p->first+n];
   for(unsigned i=0;i<submission->chunks;i++){
    const struct state_chunk *chunk=&state_stream_chunks[submission->first+i];
    if(!state_queue_allocation(chunk->allocation))state_copy_host_chunk(generic_payload,chunk);
   }
  }
  generic_resident_program=p;
 }
 if(!start)return 0;
 u64 elapsed=ktime_get_ns()-start;state_profile.launch_ns+=elapsed;return elapsed;
}
static void generic_update(const struct generic_program *p,unsigned n)
{
 if(!generic_use_resident(p))return;
 u64 start=state_profile.enabled?ktime_get_ns():0;
 const struct state_submission *submission=&state_submissions[generic_first+p->first+n];
 for(unsigned i=0;i<p->patches;i++){
  const struct generic_patch *patch=&generic_patches[p->patch_first+i];if(patch->submission!=n)continue;
  const struct state_chunk *original=&state_stream_chunks[submission->first+patch->write];
  if(state_queue_allocation(original->allocation))continue;
  struct state_chunk chunk=*original;chunk.offset+=patch->offset;chunk.source+=patch->offset;chunk.bytes=patch->bytes;
  state_copy_host_chunk(generic_payload,&chunk);
 }
 if(start)state_profile.launch_ns+=ktime_get_ns()-start;
}

static u32 generic_owner[GENERIC_SLOTS],generic_prompts[GENERIC_SLOTS][GENERIC_MAX_PROMPT];
/* One exact-key immutable extent, drawn from the Image's existing KV pool.
 * The cache owns one bank; each Request owns a disjoint mutable suffix bank.
 * Publication transfers ownership at a fence, without GPU copies or kernels.
 * Never replace the cache while any Request still reads its current bank. */
static unsigned generic_banks[GENERIC_SLOTS],generic_cache_bank,generic_cache_tokens,generic_cache_slot,generic_cache_users;
static bool generic_cache_reserved,generic_cache_valid,generic_borrowed[GENERIC_SLOTS];
static unsigned generic_prefix_tokens;
static bool generic_prefix_enabled=true;
static int __init generic_prefix_arg(char *s)
{if(kstrtouint(s,0,&generic_prefix_tokens))generic_prefix_tokens=0;return 1;}
__setup("modelos_generic_prefix=",generic_prefix_arg);
static int __init generic_prefix_enabled_arg(char *s)
{generic_prefix_enabled=strcmp(s,"0");return 1;}
__setup("modelos_generic_prefix_enabled=",generic_prefix_enabled_arg);
static unsigned generic_kv(unsigned owner,unsigned position)
{
 unsigned bank=generic_borrowed[owner]&&position<generic_cache_tokens?generic_cache_bank:generic_banks[owner];
 return bank*GENERIC_SEQUENCE+position+1;
}
static unsigned generic_quantum=GENERIC_DEFAULT_QUANTUM;
static NvU64 generic_values[GENERIC_MAX_TOKENS],generic_positions[GENERIC_MAX_TOKENS],generic_caches[GENERIC_MAX_TOKENS];
static NvU64 generic_lengths[GENERIC_SLOTS],generic_rows[GENERIC_SLOTS],generic_offsets[GENERIC_SLOTS+1],generic_indices[GENERIC_SLOTS*GENERIC_SEQUENCE];
static NvU64 generic_extends[GENERIC_SLOTS],generic_prefixes[GENERIC_SLOTS],generic_kv_offsets[GENERIC_SLOTS+1];
static NvU32 generic_i32[GENERIC_SLOTS*GENERIC_SEQUENCE];
static unsigned char generic_u8[GENERIC_SLOTS];
static u64 generic_prefill_ns,generic_decode_ns,generic_calls[2][GENERIC_SLOTS+1];
static bool generic_accounting;
static u64 generic_account[16];

bool modelos_l1_serving(void){return smp_load_acquire(&generic_ready);}
bool mos_engine_ready(void){return modelos_l1_serving();}
static void __iomem *generic_pointer(const struct generic_slot *s)
{return (char __iomem *)state_memory[s->allocation].cpu+s->offset;}
static bool generic_read_probe_word(u64 address,u32 *out)
{
 for(unsigned m=0;m<ARRAY_SIZE(state_mappings);m++){
  const struct state_mapping *mapping=&state_mappings[m];
  if(mapping->va<=address&&address+4<=mapping->va+mapping->bytes){
   *out=readl((char __iomem *)state_memory[mapping->allocation].cpu+mapping->offset+address-mapping->va);
   return true;
  }
 }
 return false;
}
/* Diagnostic only: observe the first prefill's actual input bytes before
 * publication and after all fences, without correcting data or GPU packets.
 * Normal serving does no extra reads. */
static void generic_probe_inputs(const struct generic_program *p,unsigned count,const char *stage)
{
 const struct {unsigned role,count;const NvU64 *values;} inputs[]={
  {GENERIC_IDS,p->tokens,generic_values},{GENERIC_POSITIONS,p->tokens,generic_positions},
  {GENERIC_CACHES,p->tokens,generic_caches},{GENERIC_LENGTHS,p->batch,generic_lengths},
  {GENERIC_REQUESTS,p->batch,generic_rows}};
 unsigned mismatches=0,first_role=0,first_index=0;u64 first_actual=0,first_expected=0,ids_hash=14695981039346656037ULL;
 for(unsigned r=0;r<ARRAY_SIZE(inputs);r++){
  const struct generic_slot *slot=&p->inputs[inputs[r].role];
  for(unsigned i=0;i<inputs[r].count;i++){
   u64 actual=slot->width==8?readq(generic_pointer(slot)+8*i):readl(generic_pointer(slot)+4*i);
   if(inputs[r].role==GENERIC_IDS)for(unsigned byte=0;byte<slot->width;byte++)ids_hash=(ids_hash^((actual>>(byte*8))&255))*1099511628211ULL;
   if(actual!=inputs[r].values[i]){
    if(!mismatches){first_role=inputs[r].role;first_index=i;first_actual=actual;first_expected=inputs[r].values[i];}
    mismatches++;
   }
  }
 }
 pr_info("GENERIC_BINDING_PROBE stage=%s live=%u bucket=%u mismatches=%u first_role=%u index=%u actual=%llu expected=%llu ids_hash=%016llx\n",stage,count,p->batch,mismatches,first_role,first_index,first_actual,first_expected,ids_hash);
}
/* The diagnostic VA is recovered from the original sampler's arguments and
 * qualified against both source checkpoints before use. Read only the FP32
 * word at each returned index; never modify tensors or substitute a sampler. */
static void generic_probe_logits(unsigned count,const u32 *out)
{
 unsigned nan=0,missing=0;u32 first=0;
 for(unsigned row=0;row<count;row++){
  u64 address=generic_logits_probe+4ULL*(row*151936ULL+out[row]);u32 raw;
  if(generic_read_probe_word(address,&raw)){
   if(!row)first=raw;
   if((raw&0x7f800000U)==0x7f800000U&&(raw&0x007fffffU))nan++;
  }else{
   missing++;
  }
 }
 pr_info("GENERIC_LOGITS_PROBE live=%u argmax_nan=%u unmapped=%u first_token=%u first_bits=%08x\n",count,nan,missing,out[0],first);
}
static void generic_copy(void __iomem *target,const void *source,unsigned bytes)
{
 u64 start=generic_accounting?ktime_get_ns():0;memcpy_toio(target,source,bytes);
 if(generic_accounting)generic_account[5]+=ktime_get_ns()-start;
}
static int generic_write(const struct generic_slot *s,const NvU64 *values,unsigned count)
{
 if(!s->width)return 0;
 if(count>s->elements)return -EINVAL;
 if(s->width==8)generic_copy(generic_pointer(s),values,count*8);
 else if(s->width==4){for(unsigned i=0;i<count;i++)generic_i32[i]=values[i];generic_copy(generic_pointer(s),generic_i32,count*4);}
 else if(s->width==1){if(count>ARRAY_SIZE(generic_u8))return -EINVAL;for(unsigned i=0;i<count;i++)generic_u8[i]=values[i];generic_copy(generic_pointer(s),generic_u8,count);}
 else return -EINVAL;
 return 0;
}
static void generic_table_write(unsigned owner,unsigned position,unsigned count)
{
 generic_copy(generic_pointer(&generic_table)+4ULL*((owner+1)*GENERIC_TABLE_STRIDE+position),generic_i32,count*4);
}
static const struct generic_program *generic_choose(unsigned phase,unsigned count,unsigned length,unsigned prefix)
{
 const struct generic_program *best=NULL;
 for(unsigned i=0;i<ARRAY_SIZE(generic_programs);i++){
  const struct generic_program *p=&generic_programs[i];
  if(p->phase!=phase||p->batch<count||(!phase&&(p->tokens!=p->batch*length||p->prefix!=prefix)))continue;
  if(!best||p->batch<best->batch)best=p;
 }
 return best;
}
static unsigned generic_chunk(unsigned position,unsigned remaining,unsigned upper)
{
 unsigned best=0;
 for(unsigned i=0;i<ARRAY_SIZE(generic_programs);i++){
  const struct generic_program *p=&generic_programs[i];unsigned length=p->tokens/p->batch;
  if(!p->phase&&p->prefix==position&&length<=remaining&&length<=upper&&length>best)best=length;
 }
 return best;
}
static bool generic_can_finish(unsigned position,unsigned total)
{
 while(position<total){unsigned n=generic_chunk(position,total-position,GENERIC_DEFAULT_QUANTUM);if(!n)return false;position+=n;}
 return true;
}
static unsigned generic_usable_chunk(unsigned position,unsigned remaining,unsigned upper)
{
 unsigned n=generic_chunk(position,remaining,upper);
 while(n){if(generic_can_finish(position+n,position+remaining))return n;n=generic_chunk(position,remaining,n-1);}
 return 0;
}
/* Core latches this result with the in-flight batch. Planning only selects
 * captured programs; it cannot publish GPU work or retain the borrowed slice. */
int mos_engine_prefill_quantum(u32 requested,u32 count,const struct mos_work *work)
{
 if(!requested||!count||count>GENERIC_BATCH)return -EINVAL;
 unsigned chosen=requested;
 for(unsigned i=0;i<count;){
  if(work[i].position>=work[i].count)return -EINVAL;
  unsigned remaining=work[i].count-work[i].position,length=min(remaining,chosen);
  if(generic_choose(0,1,length,work[i].position)&&generic_can_finish(work[i].position+length,work[i].count)){i++;continue;}
  unsigned smaller=generic_usable_chunk(work[i].position,remaining,length);if(!smaller)return -EINVAL;
  chosen=smaller;i=0;
 }
 generic_quantum=chosen;return chosen;
}
static struct {
 const struct generic_program *program;
 struct state_pending fence;
 unsigned phase,count,submission;
 bool probe;
 u64 start,prepared,gpu_start;
} generic_step;
static int generic_start_submission(void)
{
 const struct generic_program *p=generic_step.program;unsigned i=generic_step.submission;
 generic_update(p,i);
 NV_STATUS status=state_submit_prepared(&generic_context,generic_payload,
     &state_submissions[generic_first+p->first+i],!generic_use_resident(p),&generic_step.fence);
 return status==NV_OK?0:-EIO;
}
static int generic_begin_program(unsigned phase,unsigned count,const struct mos_work *work)
{
 unsigned length=phase?0:min(work[0].count-work[0].position,generic_quantum),cursor=0;
 const struct generic_program *p=generic_choose(phase,count,length,phase?0:work[0].position);
 if(!p)return -EINVAL;
 u64 prepared=generic_prepare(p);
 for(unsigned row=0;row<p->batch;row++){
  bool live=row<count;unsigned owner=live?work[row].handle.slot:0;
  if(live&&(owner>=GENERIC_SLOTS||generic_owner[owner]!=work[row].request))return -EINVAL;
  unsigned position=live?work[row].position:(phase?0:p->prefix),seq=phase?position+1:position+length;
  if(seq>GENERIC_SEQUENCE||(!phase&&live&&(position!=p->prefix||min(work[row].count-position,generic_quantum)!=length)))return -EINVAL;
  generic_lengths[row]=seq;generic_rows[row]=live?owner+1:0;
  if(phase){
   generic_values[row]=live?work[row].token:0;generic_positions[row]=position;
   generic_caches[row]=live?generic_kv(owner,position):0;
   generic_offsets[row]=cursor;
   for(unsigned t=0;t<seq;t++)generic_indices[cursor++]=live?generic_kv(owner,t):0;
   if(live){generic_i32[0]=generic_caches[row];generic_table_write(owner,position,1);}
  }else{
   generic_extends[row]=length;generic_prefixes[row]=position;generic_kv_offsets[row]=cursor;
   for(unsigned t=0;t<position;t++)generic_indices[cursor++]=live?generic_kv(owner,t):0;
   for(unsigned t=0;t<length;t++){
    unsigned at=row*length+t;generic_values[at]=live?generic_prompts[owner][position+t]:0;
    generic_positions[at]=position+t;generic_caches[at]=live?generic_kv(owner,position+t):0;
    if(live)generic_i32[t]=generic_caches[at];
   }
   if(live)generic_table_write(owner,position,length);
   generic_offsets[row]=row*length;
  }
 }
 generic_offsets[p->batch]=phase?cursor:p->tokens;
 generic_kv_offsets[p->batch]=cursor;
 unsigned n=phase?p->batch:p->tokens;
#define WRITE(role,data,amount) do{if(generic_write(&p->inputs[role],data,amount))return -EINVAL;}while(0)
 WRITE(GENERIC_IDS,generic_values,n);WRITE(GENERIC_POSITIONS,generic_positions,n);
 WRITE(GENERIC_CACHES,generic_caches,n);WRITE(GENERIC_LENGTHS,generic_lengths,p->batch);
 WRITE(GENERIC_REQUESTS,generic_rows,p->batch);
 if(phase){
  WRITE(GENERIC_INDPTR,generic_offsets,p->batch+1);WRITE(GENERIC_INDICES,generic_indices,cursor);
  unsigned minimum=UINT_MAX,maximum=0;
  for(unsigned row=0;row<p->batch;row++){minimum=min(minimum,(unsigned)generic_lengths[row]);maximum=max(maximum,(unsigned)generic_lengths[row]);}
  if(maximum*8<minimum*10)minimum=maximum;
  unsigned chunk1=DIV_ROUND_UP(maximum,min(DIV_ROUND_UP(maximum,minimum),GENERIC_MAX_SPLITS));
  unsigned chunk2=DIV_ROUND_UP(maximum,generic_uniform[p->batch][maximum]);
  for(unsigned row=0;row<p->batch;row++)generic_values[row]=GENERIC_STATIC_SPLITS?GENERIC_MAX_SPLITS:max(DIV_ROUND_UP(generic_lengths[row],chunk1),DIV_ROUND_UP(generic_lengths[row],chunk2));
  WRITE(GENERIC_SPLITS,generic_values,p->batch);generic_values[0]=minimum<maximum;WRITE(GENERIC_UNEVEN,generic_values,1);
 }else{
  WRITE(GENERIC_EXTEND_LENGTHS,generic_extends,p->batch);WRITE(GENERIC_EXTEND_OFFSETS,generic_offsets,p->batch);
  WRITE(GENERIC_QO,generic_offsets,p->batch+1);
  WRITE(GENERIC_PREFIX_LENGTHS,generic_prefixes,p->batch);WRITE(GENERIC_INDPTR,generic_kv_offsets,p->batch+1);
  WRITE(GENERIC_INDICES,generic_indices,cursor);
 }
#undef WRITE
 wmb();u64 start=ktime_get_ns();
 u64 gpu_start=generic_accounting?state_gpu_time(&generic_context):0;
 if(generic_accounting){state_profile.first_gpu=state_profile.last_gpu=0;state_profile.valid=true;}
 for(unsigned r=0;r<p->resets;r++){
  const struct generic_reset *reset=&generic_resets[p->reset_first+r];
  for(unsigned m=0;m<ARRAY_SIZE(state_mappings);m++)if(state_mappings[m].va<=reset->va&&reset->va+8<=state_mappings[m].va+state_mappings[m].bytes){
   memcpy_toio((char __iomem *)state_memory[state_mappings[m].allocation].cpu+state_mappings[m].offset+reset->va-state_mappings[m].va,reset->before,8);break;
  }
 }
 wmb();
 generic_step.program=p;generic_step.phase=phase;generic_step.count=count;
 generic_step.probe=generic_binding_probe&&!generic_binding_probed&&!phase;
 if(generic_step.probe){generic_binding_probed=true;generic_probe_inputs(p,count,"pre");}
 generic_step.submission=0;generic_step.start=start;generic_step.prepared=prepared;generic_step.gpu_start=gpu_start;
 return generic_start_submission();
}
static int generic_poll_program(u32 *out)
{
 bool done=false;NV_STATUS status=state_poll_prepared(&generic_step.fence,&done);
 if(status!=NV_OK){pr_err("GENERIC_PROGRAM_FENCE phase=%u prefix=%u tokens=%u batch=%u submission=%u status=%x\n",generic_step.phase,generic_step.program->prefix,generic_step.program->tokens,generic_step.count,generic_step.submission,status);return -EIO;}
 if(!done)return 0;
 const struct generic_program *p=generic_step.program;
 if(++generic_step.submission<p->count){
  /* A bounded diagnostic tests whether an observed completion precedes
   * the last model write. It is not a substitute for a GPU fence. */
  if(!generic_step.phase&&generic_step.submission==p->sampler_first&&generic_prefill_gap_us){
   udelay(generic_prefill_gap_us);
   if(!generic_prefill_gap_logged){pr_info("GENERIC_PREFILL_GAP us=%u bucket=%u boundary=%u\n",generic_prefill_gap_us,p->batch,p->sampler_first);generic_prefill_gap_logged=true;}
  }
  int status=generic_start_submission();return status?status:0;
 }
 if(generic_step.probe)generic_probe_inputs(p,generic_step.count,"post");
 unsigned phase=generic_step.phase,count=generic_step.count;
 u64 start=generic_step.start,prepared=generic_step.prepared,gpu_start=generic_step.gpu_start;
 u64 elapsed=ktime_get_ns()-start+prepared;generic_calls[phase][p->batch]++;if(generic_calls[phase][p->batch]==1)pr_info("MODEL_GPU_BUCKET phase=%u batch=%u requests=%u\n",phase,p->batch,count);
 if(phase)generic_decode_ns+=elapsed;else generic_prefill_ns+=elapsed;
 if(generic_accounting){u64 gpu_end=state_gpu_time(&generic_context);generic_account[1+phase]++;if(gpu_start&&gpu_end>=gpu_start&&gpu_end-gpu_start<5ULL*NSEC_PER_SEC){generic_account[8]+=gpu_end-gpu_start;generic_account[14+phase]+=gpu_end-gpu_start;generic_account[9]++;}}
 if(generic_accounting&&generic_account[1]+generic_account[2]==1&&!generic_account[9])pr_info("IMAGE_PROFILE_TIMER_INVALID first=%llu last=%llu mapped=%u\n",state_profile.first_gpu,state_profile.last_gpu,!!state_profile.timer);
 u64 output_start=generic_accounting?ktime_get_ns():0;
 const struct generic_slot *output=generic_bar_output?&p->device_output:&p->output;
 for(unsigned row=0;row<count;row++){
  out[row]=output->width==8?readq(generic_pointer(output)+8*row):readl(generic_pointer(output)+4*row);
  if(out[row]>=151936)return -EIO;
 }
 if(generic_step.probe&&generic_logits_probe)generic_probe_logits(count,out);
 if(generic_step.probe)for(unsigned i=0;i<generic_probe_word_count;i++){
  u32 raw=0;bool mapped=generic_read_probe_word(generic_probe_words[i],&raw);
  pr_info("GENERIC_WORD_PROBE va=%llx mapped=%u bits=%08x\n",generic_probe_words[i],mapped,raw);
 }
 if(generic_accounting){generic_account[6]+=ktime_get_ns()-output_start;generic_account[3+phase]+=ktime_get_ns()-start+prepared;}
 return 1;
}
int mos_engine_load(void)
{
 if(!modelos_l1_serving())return -ENODEV;
 for(unsigned i=0;i<GENERIC_SLOTS;i++)generic_banks[i]=i;
 return 0;
}
int mos_engine_prefix_start(void)
{
 if(!generic_prefix_tokens)return 0;
 /* Configure only captured suffixes. Unsupported cache sizes fail at boot,
  * rather than silently taking a frame with a different prefix contract. */
 if(generic_prefix_tokens>=GENERIC_MAX_PROMPT||generic_prefix_tokens>1024||
    !generic_can_finish(generic_prefix_tokens,GENERIC_MAX_PROMPT))return -EINVAL;
 return mos_prefix_layout(generic_prefix_enabled,generic_prefix_tokens,GENERIC_MAX_PROMPT,1ULL<<20,1ULL<<27);
}
int mos_engine_profile(u32 op,u64 *out)
{
 if(op<=1){generic_accounting=op;state_profile.enabled=op;state_profile.backend_clock=true;if(op){memset(generic_account,0,sizeof(generic_account));state_profile.launch_ns=0;}}
 if(out){generic_account[0]=3;generic_account[7]=state_profile.launch_ns;memcpy(out,generic_account,sizeof(generic_account));}
 return 0;
}
int mos_engine_reserve(const struct mos_work *w,const u32 *prompt)
{
 unsigned owner=w->handle.slot;
 if(owner>=GENERIC_SLOTS||generic_owner[owner]||(generic_cache_reserved&&owner==generic_cache_slot)||w->count>GENERIC_MAX_PROMPT)return -EINVAL;
 if(!generic_can_finish(0,w->count))return -EINVAL;
 memcpy(generic_prompts[owner],prompt,w->count*4);generic_owner[owner]=w->request;return 0;
}
/* One Instance-private Task; request slots and captured inputs remain owned
 * until the last recorded completion, including cross-channel GPU counters. */
static struct mos_work generic_task_work[GENERIC_BATCH];
static unsigned generic_task_phase,generic_task_count,generic_task_done,generic_task_rows;
static bool generic_task_active;
static int generic_begin_group(void)
{
 unsigned remaining=generic_task_count-generic_task_done,n=remaining;
 const struct mos_work *work=generic_task_work+generic_task_done;
 if(!generic_task_phase){
  unsigned length=min(work[0].count-work[0].position,generic_quantum);
  n=1;while(n<remaining&&work[n].position==work[0].position&&min(work[n].count-work[n].position,generic_quantum)==length)n++;
  while(n&&!generic_choose(0,n,length,work[0].position))n--;
 }
 if(!n)return -EINVAL;
 generic_task_rows=n;
 return generic_begin_program(generic_task_phase,n,work);
}
int mos_engine_submit(u32 phase,u32 count,const struct mos_work *work)
{
 if(generic_task_active)return -EBUSY;
 if(!count||count>GENERIC_BATCH||phase>1)return -EINVAL;
 /* The unqualified grouped-publication experiment retains its synchronous
  * helper; it is not the resident serving configuration. */
 if(generic_launch_mode==2)return -EOPNOTSUPP;
 memcpy(generic_task_work,work,count*sizeof(*work));
 generic_task_phase=phase;generic_task_count=count;generic_task_done=0;generic_task_active=true;
 return generic_begin_group();
}
int mos_engine_poll(u32 *out)
{
 if(!generic_task_active)return -EINVAL;
 int status=generic_poll_program(out+generic_task_done);
 if(status<=0)return status;
 generic_task_done+=generic_task_rows;
 if(generic_task_done<generic_task_count){status=generic_begin_group();return status?status:0;}
 generic_task_active=false;return 1;
}
int mos_engine_batch(u32 phase,u32 count,const struct mos_work *work,u32 *out)
{
 int status=mos_engine_submit(phase,count,work);if(status)return status;
 do{status=mos_engine_poll(out);if(!status){cpu_relax();cond_resched();}}while(!status);
 return status==1?0:status;
}
int mos_engine_release(const struct mos_work *w)
{
 unsigned owner=w->handle.slot;
 if(owner>=GENERIC_SLOTS||generic_owner[owner]!=w->request)return -EINVAL;
 if(generic_task_active)for(unsigned i=0;i<generic_task_count;i++)if(generic_task_work[i].handle.slot==owner)return -EBUSY;
 if(generic_borrowed[owner]){
  if(!generic_cache_users)return -EINVAL;
  generic_borrowed[owner]=false;generic_cache_users--;
 }
 generic_owner[owner]=0;return 0;
}
int mos_engine_prefix(u32 op,const struct mos_work *w)
{
 unsigned owner=w->handle.slot;
 if(generic_task_active)return -EBUSY;
 if(owner>=GENERIC_SLOTS)return -EINVAL;
 if(op==0){
  if(generic_cache_reserved||generic_owner[owner]||!w->count||w->count>=GENERIC_SEQUENCE)return -EINVAL;
  generic_cache_tokens=w->count;generic_cache_slot=owner;generic_cache_bank=generic_banks[owner];
  generic_cache_reserved=true;return 0;
 }
 if(!generic_cache_reserved)return -EINVAL;
 if(op==3){
  if(owner!=generic_cache_slot||generic_cache_users)return -EBUSY;
  generic_cache_reserved=generic_cache_valid=false;generic_cache_tokens=0;return 0;
 }
 if(generic_owner[owner]!=w->request||owner==generic_cache_slot||generic_borrowed[owner])return -EINVAL;
 if(op==1){
  /* Prefix publication is optional. An older reader cannot be displaced,
   * and crossing the boundary would leave an already-written suffix behind. */
  if(generic_cache_users||min(w->count,w->position+generic_quantum)!=generic_cache_tokens)return 1;
  unsigned old=generic_cache_bank;generic_cache_bank=generic_banks[owner];generic_banks[owner]=old;
  generic_cache_valid=true;
 }else if(op==2){
  if(!generic_cache_valid||w->position!=generic_cache_tokens)return -EINVAL;
  for(unsigned t=0;t<generic_cache_tokens;t++)generic_i32[t]=generic_cache_bank*GENERIC_SEQUENCE+t+1;
  generic_table_write(owner,0,generic_cache_tokens);wmb();
 }else return -EINVAL;
 generic_borrowed[owner]=true;generic_cache_users++;return 0;
}
int mos_engine_unload(void)
{
 if(generic_task_active)return -EBUSY;
 for(unsigned i=0;i<GENERIC_SLOTS;i++)if(generic_owner[i])return -EBUSY;
 smp_store_release(&generic_ready,false);memunmap(generic_payload);generic_payload=NULL;
 pr_info("GENERIC_ACCOUNT prefill_ns=%llu decode_ns=%llu no_libcuda=1\n",generic_prefill_ns,generic_decode_ns);
 for(unsigned phase=0;phase<2;phase++)for(unsigned b=1;b<=GENERIC_SLOTS;b++)if(generic_calls[phase][b])pr_info("GENERIC_BUCKET phase=%u batch=%u calls=%llu\n",phase,b,generic_calls[phase][b]);
 return modelos_l1_release_held();
}
static NV_STATUS generic_attach(struct l1_context *c,void *source)
{
 for(unsigned i=0;i<ARRAY_SIZE(state_submissions);i++)if(state_submissions[i].setup){NV_STATUS s=state_replay_submission(c,source,&state_submissions[i]);if(s!=NV_OK)return s;}
 NV_STATUS s=state_copy_snapshot(source,true);if(s!=NV_OK)return s;
 while(generic_first<ARRAY_SIZE(state_submissions)&&state_submissions[generic_first].setup)generic_first++;
 generic_context=*c;generic_payload=memremap(0x100000000ULL,STATE_IMAGE_BYTES,MEMREMAP_WB);
 if(!generic_payload)return NV_ERR_NO_MEMORY;
 memset_io(generic_pointer(&generic_table),0,GENERIC_TABLE_STRIDE*4);wmb();
 smp_store_release(&generic_ready,true);pr_info("GENERIC_PROVIDER_READY programs=%zu shared_kv=1 no_libcuda=1\n",ARRAY_SIZE(generic_programs));return NV_OK;
}
