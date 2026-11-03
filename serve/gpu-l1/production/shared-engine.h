/* SPDX-License-Identifier: MIT */
/* Buckets borrow one fenced Instance's KV. Only newcomer rows enter prefill. */
#include "../modelos_serve/core.h"
static struct executor *production_service;
static struct l1_launch_resources production_resources;
static u32 production_owner[PRODUCTION_BATCH],prompt_ids[PRODUCTION_BATCH][128];
static unsigned char decode_metadata[PRODUCTION_METADATA_BYTES],prefill_metadata[PRODUCTION_PREFILL_BYTES];
static u64 prefill_ns,decode_ns,submit_ns,steps,new_rows,padded_rows;
static u64 bucket_calls[2][PRODUCTION_BATCH+1];
bool modelos_l1_serving(void){return production_service!=NULL;}
bool mos_engine_ready(void){return true;}
static void put64(unsigned char *p,unsigned offset,NvU64 value){memcpy(p+offset,&value,8);}
static void put32(unsigned char *p,unsigned offset,NvU32 value){memcpy(p+offset,&value,4);}
int mos_engine_load(void){return modelos_l1_serving()&&!current->mm?0:-ENODEV;}
int mos_engine_reserve(const struct mos_work *w,const u32 *prompt)
{
 unsigned slot=w->handle.slot;
 if(slot>=PRODUCTION_BATCH||production_owner[slot]||w->count!=128)return -EINVAL;
 memcpy(prompt_ids[slot],prompt,128*4);production_owner[slot]=w->request;return 0;
}
int mos_engine_batch(u32 phase,u32 count,const struct mos_work *work,u32 *out)
{
 struct executor *c=production_service;
 if(!c||!count||count>PRODUCTION_BATCH||phase>1)return -EINVAL;
 const struct production_frame *plan=production_choose(phase,count);
 if(!plan)return -EINVAL;
 unsigned root=plan->root,bucket=plan->bucket,cursor=0;
 if(phase)memset(decode_metadata,0,METADATA_DECODE_BYTES);else memset(prefill_metadata,0,sizeof(prefill_metadata));
 for(unsigned row=0;row<bucket;row++){
  bool live=row<count;const struct mos_work *w=live?&work[row]:NULL;
  if(live&&(w->handle.slot>=PRODUCTION_BATCH||production_owner[w->handle.slot]!=w->request))return -EINVAL;
  unsigned owner=live?w->handle.slot:0,position=live?w->position:work[0].position;
  unsigned base=live?owner*256:PRODUCTION_BATCH*256+row*128;
  if(!phase){
   if(live&&(position||w->count!=128))return -EINVAL;
   for(unsigned p=0;p<128;p++){
    unsigned at=row*128+p;
    put64(prefill_metadata,PRODUCTION_PREFILL_IDS+at*8,live?prompt_ids[owner][p]:0);
    put64(prefill_metadata,PRODUCTION_PREFILL_POSITION+at*8,p);
    put64(prefill_metadata,PRODUCTION_PREFILL_SLOT+at*8,base+p+1);
   }
  }else{
   unsigned length=position+1;if(length>256)return -EINVAL;
   put64(decode_metadata,PRODUCTION_META_IDS+row*8,live?w->token:0);
   put64(decode_metadata,PRODUCTION_META_POSITION+row*8,position);
   put64(decode_metadata,PRODUCTION_META_SLOT+row*8,base+(live?position:0)+1);
   put32(decode_metadata,PRODUCTION_META_LENGTHS+row*4,length);
   put32(decode_metadata,PRODUCTION_META_INDPTR+row*4,cursor);
   put32(decode_metadata,PRODUCTION_SPLIT_OFFSET+row*4,request_kv_splits[length]);
   for(unsigned p=0;p<length;p++)put64(decode_metadata,PRODUCTION_META_INDICES+(cursor+p)*8,base+(live?p:0)+1);
   cursor+=length;
  }
 }
 if(phase){
  put32(decode_metadata,PRODUCTION_META_INDPTR+bucket*4,cursor);
  metadata_store(c,0xf00000,decode_metadata,METADATA_DECODE_BYTES);
 }else{
  for(unsigned row=0;row<=bucket;row++)put64(prefill_metadata,PRODUCTION_PREFILL_QO+row*8,row*128);
  metadata_store(c,0xf80000,prefill_metadata,sizeof(prefill_metadata));
  new_rows+=count*128;padded_rows+=(bucket-count)*128;
 }
 wmb();u64 begin=ktime_get_ns();NvU32 completion=submit(c,root,true);u64 submitted=ktime_get_ns();
 NV_STATUS status=wait_counter(release_ptr(c),completion);u64 duration=ktime_get_ns()-begin;
 submit_ns+=submitted-begin;if(phase)decode_ns+=duration;else prefill_ns+=duration;
 steps++;bucket_calls[phase][bucket]++;
 if(status!=NV_OK){pr_err("PRODUCTION_FAILURE phase=%u root=%u bucket=%u count=%u status=0x%x\n",phase,root,bucket,count,status);return -EIO;}
 for(unsigned row=0;row<count;row++){out[row]=metadata_token(c,row);if(out[row]>=151936)return -EIO;}
 return 0;
}
int mos_engine_release(const struct mos_work *w)
{
 unsigned slot=w->handle.slot;if(slot>=PRODUCTION_BATCH||production_owner[slot]!=w->request)return -EINVAL;
 production_owner[slot]=0;return 0;
}
int mos_engine_prefix(u32 op,const struct mos_work *w){return -EOPNOTSUPP;}
int mos_engine_unload(void)
{
 for(unsigned i=0;i<PRODUCTION_BATCH;i++)if(production_owner[i])return -EBUSY;
 pr_info("PRODUCTION_ACCOUNT steps=%llu prefill_ns=%llu decode_ns=%llu submit_ns=%llu new_rows=%llu padded_rows=%llu resident_rows=0 shared_kv=1 no_libcuda=1\n",steps,prefill_ns,decode_ns,submit_ns,new_rows,padded_rows);
 for(unsigned phase=0;phase<2;phase++)for(unsigned b=1;b<=PRODUCTION_BATCH;b++)if(bucket_calls[phase][b])pr_info("PRODUCTION_BUCKET phase=%u bucket=%u calls=%llu\n",phase,b,bucket_calls[phase][b]);
 struct executor *c=production_service;production_service=NULL;kvfree(c);
 return modelos_l1_release_held();
}
