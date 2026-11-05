/* SPDX-License-Identifier: MIT */
/* Unchanged batched production kernels; one actual matrix/attention pass per batch.
 * Production prefill reads a contiguous K/V view: admit a complete cohort
 * before prefill, then permit per-Request cancellation and retirement. New
 * cohorts start after all old Requests drain. Decode padding uses unused KV. */
#include "../modelos_serve/core.h"
static struct executor *production_service;
static struct l1_launch_resources production_resources;
static u32 production_owner[PRODUCTION_BATCH],prefix_base[PRODUCTION_BATCH],prompt_ids[PRODUCTION_BATCH][128];
static bool cohort_active;
bool mos_engine_ready(void){unsigned owners=0;for(unsigned i=0;i<PRODUCTION_BATCH;i++)owners+=READ_ONCE(production_owner[i])!=0;return READ_ONCE(cohort_active)||owners==PRODUCTION_BATCH;}
static unsigned char decode_metadata[PRODUCTION_METADATA_BYTES],prefill_metadata[PRODUCTION_PREFILL_BYTES];
static u64 prefill_ns,decode_ns,submit_ns,steps,batch_hist[PRODUCTION_BATCH+1];
static struct {u64 prefill,decode,submit,forwards;} cohorts[32];
static unsigned cohort_count;
static u64 cohort_prefill,cohort_decode,cohort_submit,cohort_steps;
bool modelos_l1_serving(void){return production_service!=NULL;}
static void put64(unsigned char *p,unsigned offset,NvU64 value){memcpy(p+offset,&value,8);}
static void put32(unsigned char *p,unsigned offset,NvU32 value){memcpy(p+offset,&value,4);}
int mos_engine_load(void){return modelos_l1_serving()&&!current->mm?0:-ENODEV;}
int mos_engine_reserve(const struct mos_work *w,const u32 *prompt)
{
 unsigned slot=w->handle.slot;if(cohort_active||slot>=PRODUCTION_BATCH||production_owner[slot]||w->count!=128)return -EINVAL;
 memcpy(prompt_ids[slot],prompt,128*4);production_owner[slot]=w->request;return 0;
}
int mos_engine_batch(u32 phase,u32 count,const struct mos_work *work,u32 *out)
{
 struct executor *c=production_service;if(!c||!count||count>PRODUCTION_BATCH)return -EINVAL;
 memset(decode_metadata,0,sizeof(decode_metadata));memset(prefill_metadata,0,sizeof(prefill_metadata));
 unsigned cursor=0;
 for(unsigned row=0;row<PRODUCTION_BATCH;row++){
  bool active=row<count;const struct mos_work *w=active?&work[row]:NULL;
  if(active&&(w->handle.slot>=PRODUCTION_BATCH||production_owner[w->handle.slot]!=w->request))return -EINVAL;
  unsigned owner=active?w->handle.slot:0,position=active?w->position:work[0].position;
  /* Private slots occupy only positions 1..256 in each 2048-slot region. */
  unsigned slot=active?PRODUCTION_BATCH*128+owner*128+(position-128)+1:PRODUCTION_BATCH*2048-PRODUCTION_BATCH+row+1;
  if(!phase){
   if(count!=PRODUCTION_BATCH)return -EINVAL;
   prefix_base[owner]=row*128;
   if(active&&(w->count!=128||position))return -EINVAL;
   for(unsigned p=0;p<128;p++){
    unsigned i=row*128+p;
    put64(prefill_metadata,PRODUCTION_PREFILL_IDS+i*8,active?prompt_ids[owner][p]:0);
    put64(prefill_metadata,PRODUCTION_PREFILL_POSITION+i*8,p);
    put64(prefill_metadata,PRODUCTION_PREFILL_SLOT+i*8,row*128+p+1);
   }
  }else{
   /* Preserve the cohort split heuristic after cancellation; inactive rows
    * read only their private padding slot at the same sequence length. */
   unsigned length=position+1;
   put64(decode_metadata,PRODUCTION_META_IDS+row*8,active?w->token:0);
   put64(decode_metadata,PRODUCTION_META_POSITION+row*8,position);
   put64(decode_metadata,PRODUCTION_META_SLOT+row*8,slot);
   put32(decode_metadata,PRODUCTION_META_LENGTHS+row*4,length);
   put32(decode_metadata,PRODUCTION_META_INDPTR+row*4,cursor);
   for(unsigned p=0;p<length;p++)put64(decode_metadata,PRODUCTION_META_INDICES+(cursor+p)*8,active?(p<128?prefix_base[owner]+p+1:PRODUCTION_BATCH*128+owner*128+(p-128)+1):slot);
   cursor+=length;
  }
 }
 unsigned root;
 if(phase){put32(decode_metadata,PRODUCTION_META_INDPTR+PRODUCTION_BATCH*4,cursor);memcpy((char *)c->r->host.cpu+0xf00000,decode_metadata,PRODUCTION_META_INDICES+cursor*8);root=0;}
 else{
  for(unsigned row=0;row<=PRODUCTION_BATCH;row++)put64(prefill_metadata,PRODUCTION_PREFILL_QO+row*8,row*128);
  memcpy((char *)c->r->host.cpu+0xf80000,prefill_metadata,sizeof(prefill_metadata));root=PRODUCTION_PREFILL_ROOT;
 }
 if(!phase){cohort_prefill=prefill_ns;cohort_decode=decode_ns;cohort_submit=submit_ns;cohort_steps=steps;}
 wmb();u64 begin=ktime_get_ns();NvU32 completion=submit(c,root,true);u64 submitted=ktime_get_ns();
 NV_STATUS status=wait_counter(release_ptr(c),completion);u64 duration=ktime_get_ns()-begin;
 submit_ns+=submitted-begin;if(phase)decode_ns+=duration;else prefill_ns+=duration;steps++;batch_hist[count]++;
 if(status!=NV_OK)return -EIO;
 if(!phase)cohort_active=true;
 for(unsigned row=0;row<count;row++){out[row]=READ_ONCE(*(NvU64 *)((char *)c->r->host.cpu+0xf00000+PRODUCTION_META_IDS+row*8));if(out[row]>=151936)return -EIO;}
 return 0;
}
int mos_engine_release(const struct mos_work *w)
{
 unsigned slot=w->handle.slot;if(slot>=PRODUCTION_BATCH||production_owner[slot]!=w->request)return -EINVAL;
 production_owner[slot]=0;bool any=false;for(unsigned i=0;i<PRODUCTION_BATCH;i++)any|=production_owner[i]!=0;if(!any){cohort_active=false;if(cohort_count<ARRAY_SIZE(cohorts))cohorts[cohort_count++]=(typeof(cohorts[0])){prefill_ns-cohort_prefill,decode_ns-cohort_decode,submit_ns-cohort_submit,steps-cohort_steps};}return 0;
}
int mos_engine_prefix(u32 op,const struct mos_work *w){return -EOPNOTSUPP;}
int mos_engine_unload(void)
{
 for(unsigned i=0;i<PRODUCTION_BATCH;i++)if(production_owner[i])return -EBUSY;
 for(unsigned i=0;i<cohort_count;i++)pr_info("PRODUCTION_COHORT index=%u forwards=%llu prefill_ns=%llu decode_ns=%llu submit_ns=%llu\n",i,cohorts[i].forwards,cohorts[i].prefill,cohorts[i].decode,cohorts[i].submit);
 struct executor *c=production_service;production_service=NULL;kvfree(c);
 pr_info("PRODUCTION_ACCOUNT steps=%llu prefill_ns=%llu decode_ns=%llu submit_ns=%llu no_libcuda=1\n",steps,prefill_ns,decode_ns,submit_ns);
 for(unsigned i=1;i<=PRODUCTION_BATCH;i++)pr_info("PRODUCTION_BATCH size=%u steps=%llu\n",i,batch_hist[i]);
 return modelos_l1_release_held();
}
