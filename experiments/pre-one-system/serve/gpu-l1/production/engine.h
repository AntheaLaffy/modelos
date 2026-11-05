/* SPDX-License-Identifier: MIT */
/* B1 production executor. Rust owns admission, request lifetime and scheduling.
 * This snapshot exposes one KV/scratch allocation; never admit overlapping work.
 * All graph nodes retain the witnessed production instruction bytes. */
#include "../modelos_serve/core.h"
static struct executor *production_service;
static struct l1_launch_resources production_resources;
static u32 production_owner,production_slot,prompt_ids[128],prefix_key[3];
static bool prefix_valid;
static u64 prefill_ns,decode_ns,submit_ns,steps,requests;
static u64 request_start,base_prefill,base_decode,base_submit;
static u32 request_inputs;
static struct {u32 id,input;u64 elapsed,prefill,decode,submit;} history[64];
static unsigned history_count;
bool modelos_l1_serving(void){return production_service!=NULL;}
static int production_run(unsigned root,u32 *out,bool prefill)
{
 struct executor *c=production_service;u64 start=ktime_get_ns();
 NvU32 completion=submit(c,root,true);u64 submitted=ktime_get_ns();
 NV_STATUS s=wait_counter(release_ptr(c),completion);
 u64 duration=ktime_get_ns()-start;
 submit_ns+=submitted-start;if(prefill)prefill_ns+=duration;else decode_ns+=duration;steps++;
 if(s!=NV_OK){pr_err("PRODUCTION_SUBMIT_FAIL status=0x%x root=%u completed=%u\n",s,root,READ_ONCE(*(u32 *)((char *)c->r->host.cpu+0x1010)));return -EIO;}
 *out=READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0xf00000));
 return *out<151936?0:-EIO;
}
static int production_decode(u32 token,u32 position,u32 *out)
{
 struct {NvU64 token,position,slot;NvU32 begin,end;} meta={token,position,position+1,0,position+1};
 memcpy((char *)production_service->r->host.cpu+0xf00000,&meta,sizeof(meta));wmb();
 return production_run(0,out,false);
}
int mos_engine_load(void){return modelos_l1_serving()&&!current->mm?0:-ENODEV;}
int mos_engine_reserve(const struct mos_work *w,const u32 *prompt)
{
 if(production_owner)return -ENOSPC;
 bool hit=prefix_valid&&w->count>=3&&!memcmp(prompt,prefix_key,sizeof(prefix_key));
 int root=production_prefill_root(w->count,hit?3:0);
 if(root<0&&production_prefill_root(w->count,0)<0)return -EINVAL;
 if(w->count>ARRAY_SIZE(prompt_ids))return -EINVAL;
 request_start=ktime_get_ns();base_prefill=prefill_ns;base_decode=decode_ns;base_submit=submit_ns;request_inputs=w->count;
 memcpy(prompt_ids,prompt,w->count*4);production_owner=w->request;production_slot=w->handle.slot;requests++;
 return 0;
}
int mos_engine_batch(u32 phase,const struct mos_work *w,u32 *out)
{
 if(!production_service||production_owner!=w->request||production_slot!=w->handle.slot)return -EINVAL;
 if(phase)return production_decode(w->token,w->position,out);
 if(w->position)return -EINVAL;
 /* Match the witnessed SGLang radix-prefix behavior. The first three KV
  * positions are an immutable Instance prefix while its exact key matches.
  * One Request owns the mutable suffix; decode never overwrites the prefix. */
 unsigned prefix=prefix_valid&&w->count>=3&&!memcmp(prompt_ids,prefix_key,sizeof(prefix_key))?3:0;
 int root=production_prefill_root(w->count,prefix);
 if(root<0){prefix=0;root=production_prefill_root(w->count,0);}
 if(root<0)return -EINVAL;
 NvU64 metadata[512]={0};
 for(unsigned p=0;p<w->count-prefix;p++){metadata[p]=prompt_ids[p+prefix];metadata[128+p]=p+prefix;metadata[256+p]=p+prefix+1;}
 metadata[385]=w->count-prefix;metadata[386]=(NvU64)prefix<<32;
 memcpy((char *)production_service->r->host.cpu+0xf01000,metadata,sizeof(metadata));wmb();
 int ret=production_run(root,out,true);
 if(!ret&&!prefix&&w->count>=3){memcpy(prefix_key,prompt_ids,sizeof(prefix_key));prefix_valid=true;}
 return ret;
}
int mos_engine_release(const struct mos_work *w)
{
 if(production_owner!=w->request||production_slot!=w->handle.slot)return -EINVAL;
 /* Every run is fenced before release; stale KV outside the next length is
  * excluded by its index range and every live slot is overwritten first. */
 if(history_count<ARRAY_SIZE(history))history[history_count++]=(typeof(history[0])){w->request,request_inputs,ktime_get_ns()-request_start,prefill_ns-base_prefill,decode_ns-base_decode,submit_ns-base_submit};
 production_owner=0;return 0;
}
int mos_engine_prefix(u32 op,const struct mos_work *w){return -EOPNOTSUPP;}
int mos_engine_unload(void)
{
 if(production_owner)return -EBUSY;
 struct executor *c=production_service;production_service=NULL;kvfree(c);
 for(unsigned i=0;i<history_count;i++)pr_info("PRODUCTION_REQUEST id=%u input=%u elapsed_ns=%llu prefill_ns=%llu decode_ns=%llu submit_ns=%llu\n",history[i].id,history[i].input,history[i].elapsed,history[i].prefill,history[i].decode,history[i].submit);
 pr_info("PRODUCTION_ACCOUNT requests=%llu steps=%llu prefill_ns=%llu decode_ns=%llu submit_ns=%llu no_libcuda=1\n",requests,steps,prefill_ns,decode_ns,submit_ns);
 return modelos_l1_release_held();
}
