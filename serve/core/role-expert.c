/* SPDX-License-Identifier: MIT */
/* Native row-phase component. Production dispatch and math are linked unchanged. */
#include <linux/types.h>
#include "role.h"
#include <linux/string.h>
#include "strata-dispatch.h"
#include "strata-role.h"
#include "role-step.h"
#include "strata-tier-data.h"
#include "strata-dispatch-data.h"
struct component {char magic[8];u64 weights,expected,expected_offset;};
static const struct component *payload;
static u64 payload_bytes;
static unsigned char arena[64UL<<20] __attribute__((aligned(64)));
static u64 used;
static float output[MOS_DISPATCH_OUTPUT_BYTES/4] __attribute__((aligned(64)));
static struct mos_strata_residency residency[48*512];
static struct mos_strata_tier_instance instance;
static void *allocate(void *owner,mos_u64 bytes,mos_u64 alignment)
{
 u64 at;if(!alignment||alignment&(alignment-1)||alignment>4096)return 0;
 at=(used+alignment-1)&~(alignment-1);
 if(at>sizeof(arena)||bytes>sizeof(arena)-at)return 0;
 used=at+bytes;return arena+at;
}
static void release(void *owner,void *pointer) { /* Whole Image arena is retained. */ }
static mos_u64 now(void *owner){u32 l,h;asm volatile("rdtsc":"=a"(l),"=d"(h));return (u64)h<<32|l;}
extern void role_puts(const char *);
static void fatal(void *owner,const char *message){role_puts("ROLE_EXPERT_FATAL ");role_puts(message);role_puts("\n");mos_core_role_panic();}
static int tasks(void *owner,void *context,mos_u32 count,int (*task)(void *,mos_u32))
{
 mos_u64 rows=mos_strata_dispatch_phase_rows(context);
 unsigned wanted=rows>2048?2:1;
 if(mos_strata_role_phase_workers(wanted))return -22;
 for(unsigned i=0;i<wanted;i++)if(role_reconfigure(2+i,ROLE_CPU,0))mos_core_role_panic();
 role_puts("ROLE_EXPERT_PHASE rows=");role_hex(rows);role_puts(" workers=");role_hex(wanted);role_puts("\n");
 int ret=mos_strata_role_tasks(owner,context,count,task);
 /* Uncertain child ownership must retain every core and target. */
 if(ret==-117)mos_core_role_panic();
 for(unsigned i=0;i<wanted;i++)if(role_reconfigure(2+i,ROLE_IDLE,0))mos_core_role_panic();
 return ret;
}
static int batch(void *owner,const struct mos_strata_dispatch_job *jobs,mos_u32 count){return -22;}
static int ram(void *owner,mos_u32 allocation,mos_u64 offset,mos_u64 bytes,const void **out)
{
 for(unsigned i=0;i<sizeof(mos_dispatch_fixture_spans)/sizeof(mos_dispatch_fixture_spans[0]);i++){
  const struct mos_dispatch_fixture_span *f=&mos_dispatch_fixture_spans[i];
  if(f->allocation==allocation&&offset>=f->offset&&bytes<=f->bytes&&offset-f->offset<=f->bytes-bytes){
   *out=(const char *)owner+f->fixture_offset+offset-f->offset;return 0;
  }
 }
 return -61;
}
u64 mos_core_role_expert_bind(const void *p,u64 bytes){payload=p;payload_bytes=bytes;return (u64)p;}
int mos_core_role_cpu_kernel(u64 kernel,u64 args,u32 first,u32 count)
{
 if(kernel!=1||args!=(u64)payload||first||count!=1||payload_bytes<512||
    memcmp(payload->magic,"MOSEXP1",8)||payload->weights!=MOS_DISPATCH_FIXTURE_BYTES||
    payload->expected!=MOS_DISPATCH_OUTPUT_BYTES||payload->weights>payload_bytes-512||
    payload->expected_offset<512+payload->weights||payload->expected_offset>payload_bytes||
    payload->expected>payload_bytes-payload->expected_offset)return -22;
 if(mos_strata_role_phase_bind(2))return -22;
 if(mos_strata_tier_bind(&instance,&strata_tier_image,residency,sizeof(residency),(char *)payload+512,ram))return -22;
 struct mos_strata_dispatch_ops ops={0,allocate,release,now,fatal,batch,tasks,2};
 struct mos_strata_dispatch *runtime=mos_strata_dispatch_create(&instance,&ops);
 if(!runtime)return -12;
 int ret=mos_strata_dispatch_cpu(runtime,MOS_DISPATCH_LAYER,(const float *)mos_dispatch_input,
          mos_dispatch_ids,MOS_DISPATCH_TOKENS,10,output);
 mos_strata_dispatch_destroy(runtime);
 if(mos_strata_role_phase_stop())mos_core_role_panic();
 return ret;
}
int mos_core_role_expert_check(void)
{
 return memcmp(output,(const char *)payload+payload->expected_offset,sizeof(output))?-5:0;
}
/* Existing production defaults need no environment. Unexpected parsing traps;
 * the Image compiler, rather than a process environment, selects the policy. */
char *mos_strata_getenv(const char *name){return 0;}
long mos_strata_strtol(const char *s,char **end,int base){mos_core_role_panic();}
int mos_strata_cxa_guard_acquire(unsigned long long *guard)
{
 for(;;){u64 value=__atomic_load_n(guard,__ATOMIC_ACQUIRE),expected=0;
  if(value&1)return 0;
  if(!value&&__atomic_compare_exchange_n(guard,&expected,256,0,__ATOMIC_ACQUIRE,__ATOMIC_RELAXED))return 1;
  asm volatile("pause");
 }
}
void mos_strata_cxa_guard_release(unsigned long long *guard){__atomic_store_n(guard,1,__ATOMIC_RELEASE);}
void mos_strata_cxa_guard_abort(unsigned long long *guard){__atomic_store_n(guard,0,__ATOMIC_RELEASE);}
