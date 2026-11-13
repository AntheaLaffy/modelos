/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_ACTIVATION_CONTROL_H
#define MODELOS_ACTIVATION_CONTROL_H
#include "../platform/objects.h"
/* Owner-thread operations outlive the submitting HTTP connection. Only a
 * completely fenced engine enters the Instance registry. Operation receipts
 * retain their identity after subsequent activations, including failures. */
struct mos_copy_activation {
    struct mos_object_id owner;
    struct mos_copy_activation *next;
    struct engine_instance *context;
    u64 id,instance,source,started,finished;
    int status;
    bool done;
};
static struct mos_copy_activation *copy_activations,*copy_activation_active;
static u64 copy_activation_next;

static struct mos_copy_activation *mos_copy_activation_find(u64 id) {
    for(struct mos_copy_activation *op=copy_activations;op;op=op->next)
        if(op->id==id)return op;
    return NULL;
}
static bool mos_copy_activation_pending(void) {return copy_activation_active!=NULL;}

static int mos_copy_activation_post_source(u64 source,struct mos_copy_activation **out) {
    if(!out)return -EINVAL;
    *out=NULL;
    if(source>1ULL+~0U)return -EINVAL;
    if(copy_activation_active)return -EBUSY;
    if(copy_activation_next==~0ULL)return -EOVERFLOW;
    struct mos_object_id owner;
    int rc=mos_role_ram_alloc(4,sizeof(struct mos_copy_activation),64,&owner);
    if(rc)return rc;
    u64 physical,bytes;u32 tier;
    rc=mos_role_object_location(owner,&physical,&bytes,&tier);
    if(rc || tier || bytes<sizeof(struct mos_copy_activation)) {
        int drop=mos_role_object_free(owner);return drop?drop:rc?rc:-EINVAL;
    }
    struct mos_copy_activation *op=role_va(physical);
    memset(op,0,sizeof(*op));op->owner=owner;op->id=++copy_activation_next;
    op->source=source;op->started=ktime_get_ns();op->next=copy_activations;copy_activations=op;
    *out=op;
    rc=source?mos_engine_native_copy_from_post(source-1,&op->context):
        mos_engine_native_copy_post(&op->context);
    if(rc) {op->status=rc;op->done=true;op->finished=ktime_get_ns();return rc;}
    copy_activation_active=op;
    return 0;
}

static int mos_copy_activation_post(struct mos_copy_activation **out) {
    return mos_copy_activation_post_source(0,out);
}

/* One owner pass advances one backend phase. Weight tickets return pending;
 * individual program/disk/MMU platform calls are still synchronous. Image,
 * staging, mappings and leases survive exact completion or quarantine. */
static void mos_copy_activation_progress(void) {
    struct mos_copy_activation *op=copy_activation_active;
    if(!op)return;
    int rc=mos_engine_image_poll(op->context);
    if(!rc)return;
    if(rc==1) {
        rc=mos_instance_adopt(mos_engine_native_model_key(),op->context,0,&op->instance);
        if(!rc)op->context=NULL; /* registry now owns the Ready engine */
    }
    op->status=rc<0?rc:rc? -EIO:0;
    op->done=true;op->finished=ktime_get_ns();copy_activation_active=NULL;
    /* An uncertain failure stays reachable in its receipt. Never release a
     * pending ticket or use a failed load as permission to reclaim backing. */
}
#endif
