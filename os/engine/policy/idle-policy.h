/* SPDX-License-Identifier: MIT */
#ifndef MODELOS_IDLE_POLICY_H
#define MODELOS_IDLE_POLICY_H
#include "../../../serve/core/core.h"
#include "../../platform/objects.h"
/* Owner-only records retain stable Instance identities. Time chooses when to
 * ask for quiescence; only the existing placement owner can release storage. */
struct mos_idle_policy {
    struct mos_object_id owner;
    struct mos_idle_policy *next;
    u64 instance,after_ns,idle_since,deadline,parks;
    u64 wake_posts,wake_started,wake_ready;
    bool wake_pending;
    int status;
    bool observing;
};
static struct mos_idle_policy *idle_policies;
static struct mos_idle_policy *mos_idle_find(u64 instance) {
    for(struct mos_idle_policy *p=idle_policies;p;p=p->next)
        if(p->instance==instance)return p;
    return NULL;
}
/* These receipts describe only HTTP-triggered retained activation on an
 * explicitly configured Instance; they are not cold Image loading times. */
static void mos_idle_wake_started(u64 instance,u64 now) {
    struct mos_idle_policy *p=mos_idle_find(instance);if(!p)return;
    p->wake_posts++;p->wake_started=now;p->wake_ready=0;p->wake_pending=true;
}
static void mos_idle_ready_observed(struct mos_idle_policy *p,u64 now) {
    if(p->wake_pending){p->wake_ready=now;p->wake_pending=false;}
}
static void mos_idle_wake_ready(u64 instance,u64 now) {
    struct mos_idle_policy *p=mos_idle_find(instance);
    if(p)mos_idle_ready_observed(p,now);
}
static int mos_idle_configure(u64 instance,u64 after,u64 now) {
    struct mos_idle_policy *p=mos_idle_find(instance);
    if(!p) {
        struct mos_object_id owner;
        int rc=mos_role_ram_alloc(4,sizeof(*p),64,&owner);if(rc)return rc;
        u64 physical,bytes;u32 tier;
        rc=mos_role_object_location(owner,&physical,&bytes,&tier);
        if(rc || tier || bytes<sizeof(*p)) {
            int drop=mos_role_object_free(owner);return drop?drop:rc?rc:-22;
        }
        p=role_va(physical);memset(p,0,sizeof(*p));p->owner=owner;
        p->instance=instance;p->next=idle_policies;idle_policies=p;
    }
    p->after_ns=after;p->idle_since=now;p->observing=true;
    p->deadline=0;p->status=0;return 0;
}
/* Unknown partial HTTP input may block retirement but is not observed Model
 * activity. Stats/control polling and empty keepalives never refresh age. */
static bool mos_idle_observe(struct mos_idle_policy *p,u64 now,bool ready,bool busy,bool blocked) {
    p->deadline=0;
    if(!p->after_ns || p->status)return false;
    if(!ready || busy) {p->idle_since=now;p->observing=false;return false;}
    if(!p->observing){p->idle_since=now;p->observing=true;}
    if(blocked)return false;
    p->deadline=p->after_ns>~0ULL-p->idle_since?~0ULL:p->idle_since+p->after_ns;
    return now>=p->deadline;
}
static u64 mos_idle_wait_deadline(u64 network) {
    for(struct mos_idle_policy *p=idle_policies;p;p=p->next)
        if(p->deadline && p->deadline<network)network=p->deadline;
    return network;
}
#endif
