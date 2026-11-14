/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_ACTIVATION_CONTROL_H
#define MODELOS_ACTIVATION_CONTROL_H
#include "../../os/platform/objects.h"
#include "instance-control.h"
/* Owner-thread operations outlive the submitting HTTP connection. Only a
 * completely fenced engine enters the Instance registry. Operation receipts
 * retain their identity after subsequent activations, including failures. */
struct mos_copy_activation {
    struct mos_object_id owner;
    struct mos_copy_activation *next;
    struct engine_instance *context;
    u64 id,instance,image,source,started,finished;
    int status;
    bool done,target_retained;
};
static struct mos_copy_activation *copy_activations,*copy_activation_active;
static u64 copy_activation_next;

static struct mos_copy_activation *mos_copy_activation_find(u64 id) {
    for(struct mos_copy_activation *op=copy_activations;op;op=op->next)
        if(op->id==id)return op;
    return NULL;
}
static bool mos_copy_activation_pending(void) {return copy_activation_active!=NULL;}

static int mos_copy_activation_post_target(u64 source,bool retained,struct mos_copy_activation **out) {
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
    op->source=source;op->target_retained=retained;op->started=ktime_get_ns();op->next=copy_activations;copy_activations=op;
    *out=op;
    rc=source?mos_engine_native_copy_from_post(source-1,&op->context):
        mos_engine_native_copy_post(&op->context);
    if(rc) {op->status=rc;op->done=true;op->finished=ktime_get_ns();return rc;}
    copy_activation_active=op;
    return 0;
}

static int mos_copy_activation_post_source(u64 source,struct mos_copy_activation **out) {
    return mos_copy_activation_post_target(source,false,out);
}
static int mos_copy_activation_post(struct mos_copy_activation **out) {
    return mos_copy_activation_post_source(0,out);
}
static int mos_copy_activation_post_retained(u64 source,struct mos_copy_activation **out) {
    return mos_copy_activation_post_target(source,true,out);
}
/* The registered initial park has exactly one lifecycle poller. */
static bool mos_copy_activation_owns(u64 instance) {
    return copy_activation_active && copy_activation_active->target_retained &&
        copy_activation_active->instance==instance && instance;
}
static void mos_copy_activation_finish(struct mos_copy_activation *op,int status) {
    op->status=status<0?status:status?-EIO:0;
    op->done=true;op->finished=ktime_get_ns();copy_activation_active=NULL;
}

/* One owner pass advances one backend phase. Weight tickets return pending;
 * individual program/disk/MMU platform calls are still synchronous. Image,
 * staging, mappings and leases survive exact completion or quarantine. */
static void mos_copy_activation_progress(void) {
    struct mos_copy_activation *op=copy_activation_active;
    if(!op)return;
    if(op->instance) {
        struct mos_instance_info info;u64 after=0;bool found=false;int rc;
        while((rc=mos_instance_next(after,&info))>0) {
            after=info.id;if(info.id==op->instance){found=true;break;}
        }
        if(!found){mos_copy_activation_finish(op,rc<0?rc:-ESTALE);return;}
        if(info.state==5){mos_copy_activation_finish(op,0);return;}
        if(info.state!=2 && info.state!=3 && info.state!=7) {
            mos_copy_activation_finish(op,-EIO);return;
        }
        /* No Request/text Op was admitted on this freshly quiesced Instance.
         * Other Instances may continue their own text/compute work. */
        rc=mos_copy_park_progress(&info,true);
        if(rc)mos_copy_activation_finish(op,rc);
        return;
    }
    int rc=mos_engine_image_poll(op->context);
    op->image=mos_engine_instance_image(op->context);
    if(!rc)return;
    if(rc==1) {
        rc=mos_instance_adopt(op->image,op->context,0,&op->instance);
        if(!rc) {
            op->context=NULL; /* registry now owns the fenced engine */
            if(op->target_retained) {
                rc=mos_quiesce_for(op->instance);
                if(!rc)return; /* initial park completes on later passes */
            }
        }
    }
    mos_copy_activation_finish(op,rc);
    /* An uncertain failure keeps its context or registered Instance reachable.
     * Never use a failed operation as permission to reclaim pending backing. */
}
#endif
