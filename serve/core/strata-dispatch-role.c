/* SPDX-License-Identifier: MIT */
/* Process-free production host dispatcher adapter. No arithmetic is defined. */
#include "strata-dispatch-role.h"
#include "strata-role.h"
static void *allocate(void *opaque,mos_u64 bytes,mos_u64 alignment)
{
 struct mos_strata_role_runtime *r=opaque;
 return r->services.allocate(r->services.owner,bytes,alignment);
}
static void release(void *opaque,void *pointer)
{
 struct mos_strata_role_runtime *r=opaque;r->services.release(r->services.owner,pointer);
}
static mos_u64 now(void *opaque)
{
 struct mos_strata_role_runtime *r=opaque;return r->services.now_ns(r->services.owner);
}
static void fatal(void *opaque,const char *message)
{
 struct mos_strata_role_runtime *r=opaque;r->services.fatal(r->services.owner,message);
 __builtin_trap(); /* A fatal callback may not return to uncertain ownership. */
}
static int batch(void *owner,const struct mos_strata_dispatch_job *jobs,mos_u32 count)
{
 /* Admitted native IQ formats use the unchanged production row-phase planner.
  * The older whole-expert fallback requires another admitted kernel binding. */
 return -22;
}
static int tasks(void *opaque,void *context,mos_u32 count,int (*task)(void *,mos_u32))
{
 struct mos_strata_role_runtime *r=opaque;struct mos_strata_role_services *s=&r->services;
 mos_u64 rows=mos_strata_dispatch_phase_rows(context);
 mos_u32 available=s->available?s->available(s->owner):s->limit;
 if(!available||available>s->limit)return -16;
 mos_u32 selected=s->choose?s->choose(s->owner,rows,available):(rows>2048?available:1);
 if(!selected||selected>available)return -22;
 if(mos_strata_role_phase_workers(selected))return -16;
 if(s->roles(s->owner,selected,r->boundary))fatal(r,"CPU role acquisition did not fence");
 int ret=mos_strata_role_tasks(r,context,count,task);
 if(ret==-117)fatal(r,"uncertain expert child Step; retaining roles and targets");
 if(s->roles(s->owner,0,r->boundary))fatal(r,"CPU role release did not fence");
 return ret;
}
int mos_strata_role_runtime_start(struct mos_strata_role_runtime *r,
 struct mos_strata_tier_instance *instance,const struct mos_strata_role_services *services)
{
 if(!r||!instance||!services||!services->allocate||!services->release||!services->now_ns||
    !services->fatal||!services->roles||!services->limit||services->limit>18)return -22;
 r->services=*services;r->boundary=0;r->busy=0;r->dispatch=0;
 r->ops=(struct mos_strata_dispatch_ops){r,allocate,release,now,fatal,batch,tasks,services->limit};
 r->dispatch=mos_strata_dispatch_create(instance,&r->ops);
 return r->dispatch?0:-12;
}
int mos_strata_role_runtime_run(struct mos_strata_role_runtime *r,mos_u64 boundary,
 mos_u32 layer,const float *activation,const int *ids,mos_u32 tokens,mos_u32 top,float *output,
 struct mos_strata_dispatch_plan *plan)
{
 if(!r||!r->dispatch||r->busy||boundary<r->boundary)return -16;
 r->busy=1;r->boundary=boundary;
 int ret=mos_strata_dispatch_run(r->dispatch,layer,activation,ids,tokens,top,output,plan);
 r->busy=0;return ret;
}
int mos_strata_role_runtime_stop(struct mos_strata_role_runtime *r)
{
 if(!r||!r->dispatch||r->busy)return -16;
 mos_strata_dispatch_destroy(r->dispatch);r->dispatch=0;return 0;
}
