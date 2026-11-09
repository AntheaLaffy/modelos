/* SPDX-License-Identifier: MIT */
/* Same-image production arithmetic gate; no GPU or token-serving claim. */
#include "platform.h"
#include "mailbox.h"
#include "moves.h"
#include "../core/strata-dispatch.h"
#include "residency.c"
#include "strata-tier-data.h"
#include "strata-dispatch-data.h"
__attribute__((used,retain,visibility("default")))
const struct mos_strata_tier_image *mos_strata_initial_tier_image(void) {return &strata_tier_image;}

static unsigned char offload_arena[16UL<<20] __attribute__((aligned(64)));
static u64 offload_used;
static float offload_output[MOS_DISPATCH_OUTPUT_BYTES/4] __attribute__((aligned(64)));
static struct mos_strata_residency offload_residency[48*512];
static void *offload_allocate(void *owner,mos_u64 bytes,mos_u64 alignment)
{
 if(!alignment||(alignment&(alignment-1))||alignment>4096)return NULL;
 u64 at=ALIGN(offload_used,alignment);
 if(at>sizeof(offload_arena)||bytes>sizeof(offload_arena)-at)return NULL;
 offload_used=at+bytes;return offload_arena+at;
}
static void offload_release(void *owner,void *pointer) { /* Boot fixture arena stays owned. */ }
static mos_u64 offload_now(void *owner){return role_now_ns();}
static void offload_fatal(void *owner,const char *message){role_panic("ROLE_EXPERT_FATAL %s\n",message);}
static int offload_batch(void *owner,const struct mos_strata_dispatch_job *jobs,mos_u32 count)
{
 /* This fixture admits the production row-phase path only. */
 return -EINVAL;
}
static int offload_tasks(void *owner,void *context,mos_u32 count,int (*task)(void *,mos_u32))
{
 mos_u64 rows=mos_strata_dispatch_phase_rows(context),boundary=role_next_boundary();
 mos_u32 workers=rows>2048?2:1;
 int rc=mos_offload_workers(workers,boundary);
 if(rc)return rc;
 u64 begin=role_now_ns();
 rc=mos_offload_tasks(owner,context,count,task);
 if(rc==-117)offload_fatal(owner,"uncertain row ownership");
 if(mos_offload_workers(0,boundary))offload_fatal(owner,"row roles failed to park");
 pr_info("ROLE_EXPERT_PHASE rows=%llu workers=%u mailbox=1 elapsed_ns=%llu\n",rows,workers,role_now_ns()-begin);
 return rc;
}
static int offload_ram(void *owner,mos_u64 key,mos_u32 allocation,mos_u64 offset,mos_u64 bytes,const void **out)
{
 (void)key;
 for(unsigned i=0;i<ARRAY_SIZE(mos_dispatch_fixture_spans);i++){
  const struct mos_dispatch_fixture_span *f=&mos_dispatch_fixture_spans[i];
  if(f->allocation==allocation&&offset>=f->offset&&bytes<=f->bytes&&offset-f->offset<=f->bytes-bytes){
   *out=(const char *)owner+f->fixture_offset+offset-f->offset;return 0;
  }
 }
 return -ENODATA;
}
struct offload_expert_dispatch {struct mos_strata_dispatch *dispatch;};
static int offload_expert_dispatch_task(void *context,mos_u32 first)
{
 struct offload_expert_dispatch *work=context;
 if(first)return -EINVAL;
 return mos_strata_dispatch_cpu(work->dispatch,MOS_DISPATCH_LAYER,(const float *)mos_dispatch_input,
     mos_dispatch_ids,MOS_DISPATCH_TOKENS,10,offload_output);
}
static int offload_expert_execute(const void *expected,void *backing,
    int (*ram)(void *,mos_u64,mos_u32,mos_u64,mos_u64,const void **),bool coordinator)
{
 if(mos_offload_bind(2))return -EINVAL;
 /* The previous dispatch has drained its row workers before its arena can
  * be reused. A second source-backed activation shares this same workspace. */
 offload_used=0;
 struct mos_strata_tier_instance instance;
 int rc=mos_strata_tier_bind(&instance,&strata_tier_image,offload_residency,sizeof(offload_residency),backing,ram);
 if(rc)return rc;
 struct mos_strata_dispatch_ops ops={NULL,offload_allocate,offload_release,offload_now,offload_fatal,offload_batch,offload_tasks,2};
 struct mos_strata_dispatch *dispatch=mos_strata_dispatch_create(&instance,&ops);
 if(!dispatch)return -ENOMEM;
 struct offload_expert_dispatch work={dispatch};u64 ticket=0;
 if(coordinator){
  /* Only the owner posts. All source Moves and ObjectMemory lookups have
   * already fenced; the AP borrows pinned views and its private arena. */
  rc=mos_offload_coordinator_post(offload_expert_dispatch_task,&work,&ticket);
  if(rc==-117)offload_fatal(NULL,"uncertain coordinator post; retaining expert workspace");
  if(!rc){
   do{rc=mos_offload_coordinator_poll(ticket);if(!rc)role_pause();}while(!rc);
   if(rc!=1&&rc!=-5)offload_fatal(NULL,"uncertain coordinator fence; retaining expert workspace");
   if(rc==1)rc=0;
  }
 }else rc=offload_expert_dispatch_task(&work,0);
 mos_strata_dispatch_destroy(dispatch);
 if(mos_offload_stop())offload_fatal(NULL,"expert stop did not fence");
 u64 mismatched=0;
 for(u64 n=0;n<sizeof(offload_output);n++)mismatched+=((const u8 *)offload_output)[n]!=((const u8 *)expected)[n];
 pr_info("ROLE_CPU_EXPERT_REFERENCE mismatched_bytes=%llu compared_bytes=%zu\n",mismatched,sizeof(offload_output));
 mos_strata_tier_unbind(&instance);
 if(!rc&&coordinator)pr_info("ROLE_OFFLOAD_COORDINATOR_PASS layer=47 ticket=%llu output_bytes=102400 exact=%u parent_cpu=1 child_rows=1 owner_inputs=1\n",ticket,!mismatched);
 if(!rc)pr_info("ROLE_CPU_EXPERT_PASS layer=47 bytes=102400 mailbox=1 fpu=boot no_kthreads=1 arena_used=%llu\n",offload_used);
 return rc;
}
static int offload_expert_probe(const void *data,u64 bytes)
{
 struct payload {char magic[8];u64 weights,expected,expected_offset;};
 const struct payload *p=data;
 if(bytes<512||memcmp(p->magic,"MOSEXP1",8)||p->weights!=MOS_DISPATCH_FIXTURE_BYTES||
    p->expected!=MOS_DISPATCH_OUTPUT_BYTES||p->weights>bytes-512||
    p->expected_offset<512+p->weights||p->expected_offset>bytes||p->expected>bytes-p->expected_offset)return -EINVAL;
 return offload_expert_execute((const char *)data+p->expected_offset,(char *)data+512,offload_ram,false);
}
char *mos_strata_getenv(const char *name){return NULL;}
long mos_strata_strtol(const char *s,char **end,int base){offload_fatal(NULL,"unexpected parser");__builtin_unreachable();}
int mos_strata_cxa_guard_acquire(unsigned long long *guard)
{
 for(;;){u64 value=__atomic_load_n(guard,__ATOMIC_ACQUIRE),expected=0;
  if(value&1)return 0;
  if(!value&&__atomic_compare_exchange_n(guard,&expected,256,0,__ATOMIC_ACQUIRE,__ATOMIC_RELAXED))return 1;
  role_pause();
 }
}
void mos_strata_cxa_guard_release(unsigned long long *guard){__atomic_store_n(guard,1,__ATOMIC_RELEASE);}
void mos_strata_cxa_guard_abort(unsigned long long *guard){__atomic_store_n(guard,0,__ATOMIC_RELEASE);}

static u32 crc32(const void *,u64);
struct offload_expert_activation {const void *payload;u64 bytes;u32 expected_crc;};
static int offload_expert_activation_task(void *context,mos_u32 first)
{
 struct offload_expert_activation *activation=context;
 if(first)return -EINVAL;
 pr_info("ROLE_EXPERT_FIXTURE_REFERENCE crc_match=%u\n",crc32(activation->payload,activation->bytes)==activation->expected_crc);
 return offload_expert_probe(activation->payload,activation->bytes);
}
