/* SPDX-License-Identifier: MIT */
/* One owner ABI. The absent-device backend is only the CPU suite's checked
 * fixture; it never claims model arithmetic or a GPU completion. */
#include "platform.h"
extern bool mos_gpu_ready(void);
extern int mos_gpu_load(void),mos_gpu_reserve(const struct mos_work *,const u32 *),mos_gpu_release(const struct mos_work *);
extern int mos_gpu_prefill_quantum(u32,u32,const struct mos_work *),mos_gpu_submit(u32,u32,const struct mos_work *),mos_gpu_poll(u32 *);
extern int mos_gpu_profile(u32,u64 *),mos_gpu_supports(u32,u32,const struct mos_work *),mos_gpu_resume(void);
#include "../engine/native-owner.c"
/* Mutable state belongs to the Rust Gpu's owned RAM object. The compatibility
 * pointer identifies the current public service; it owns no model storage. */
struct engine_instance {
    struct mos_object_id owner;
    struct source_instance model;
    u32 gpu_path; /* 0=qualified capture/native fallback,1=captured,2=native. */
    u64 captured_epoch;
    bool captured_pending,last_captured,fixture_slots[64],fixture_pending;
    struct mos_work fixture_work[64];
    unsigned fixture_count,fixture_phase;
};
static struct engine_instance *service_engine;
int mos_engine_instance_create(struct engine_instance **out) {
    if(!out || *out)return -EINVAL;
    struct mos_object_id id;int rc=mos_role_ram_alloc(4,sizeof(struct engine_instance),64,&id);if(rc)return rc;
    u64 physical,bytes;u32 tier;
    rc=mos_role_object_location(id,&physical,&bytes,&tier);
    if(rc || tier || bytes<sizeof(struct engine_instance)) {
        int drop=mos_role_object_free(id);return drop?drop:rc?rc:-EINVAL;
    }
    struct engine_instance *c=role_va(physical);memset(c,0,sizeof(*c));c->owner=id;
    if(!service_engine)service_engine=c;
    *out=c;return 0;
}
void *mos_owner_ram_address(struct mos_object_id id,u64 need) {
    u64 physical,bytes;u32 tier;
    if(!need || mos_role_object_location(id,&physical,&bytes,&tier) || tier || bytes<need)return NULL;
    return role_va(physical);
}
int mos_engine_instance_select(struct engine_instance *c) {
    if(service_engine==c)return 0;
    if(service_engine) {
        struct engine_instance *old=service_engine;
        if(old->fixture_pending || old->model.pending || old->model.step_queued ||
           old->model.move_stage || old->model.placement_queued)return -EBUSY;
        for(unsigned i=0;i<64;i++)if(old->fixture_slots[i] || old->model.owners[i])return -EBUSY;
    }
    service_engine=c;return 0;
}
int mos_engine_instance_path(struct engine_instance *c,u32 mode) {
    if(!c)return -ENODEV;
    if(mode>2)return -EINVAL;
    if(c->captured_pending || c->model.step_queued)return -EBUSY;
    c->gpu_path=mode;return 0;
}
static int reserve_both(struct engine_instance *c,const struct mos_work *w,const u32 *prompt,u32 budget) {
    int rc=source_reserve_budget(&c->model,w,prompt,budget);if(rc)return rc;
    if(!source_uses_captured_kv(&c->model))return 0;
    rc=mos_gpu_reserve(w,prompt);
    if(rc){int release=source_release(&c->model,w);return release?release:rc;}
    return 0;
}
int mos_native_model_input_present(void) {return source_image_present();}
int mos_engine_async(void) { return 1; }
bool mos_engine_instance_ready(struct engine_instance *c) {
    if(!c)return false; return role_has_gpu ? c->model.live && mos_gpu_ready() : role_fixture_outputs != 0; }
int mos_engine_instance_load(struct engine_instance *c) {
    if(!c)return -ENODEV;
    if(role_has_gpu){int rc=mos_gpu_load();if(rc)return rc;c->last_captured=false;
        rc=source_load(&c->model,&source_default_image);return rc?rc:source_training_probe(&c->model);}
    return role_fixture_inputs && role_fixture_outputs ? 0 : -ENODEV;
}
int mos_engine_prefix_start(void) { return 0; }
int mos_engine_instance_profile(struct engine_instance *c,u32 op, u64 *out) {
    if(!c)return -ENODEV;
    if(role_has_gpu) {
        mos_gpu_profile(op,NULL);
        source_profile_control(&c->model,op);
        if(op<=1) {
            memset(c->model.times,0,sizeof(c->model.times));
            c->model.times[0]=6;c->model.profiling=op==1;
            c->model.profile_step=false;
        }
        if(c->last_captured)return mos_gpu_profile(op,out);
        if(out)memcpy(out,c->model.times,sizeof(c->model.times));return 0;
    }
    if (out)
        memset(out, 0, 16 * sizeof(*out));
    return 0;
}
int mos_engine_instance_reserve(struct engine_instance *c,const struct mos_work *w, const u32 *prompt) {
    if(!c)return -ENODEV;
    if(role_has_gpu)return reserve_both(c,w,prompt,128);
    if (w->handle.slot >= 64 || c->fixture_slots[w->handle.slot] || w->count != role_fixture_inputs ||
        memcmp(prompt, role_fixture_input, w->count * 4))
        return -EINVAL;
    c->fixture_slots[w->handle.slot] = true;
    return 0;
}
int mos_engine_instance_reserve_budget(struct engine_instance *c,const struct mos_work *w,const u32 *prompt,u32 budget) {
    if(!c)return -ENODEV;
    return role_has_gpu?reserve_both(c,w,prompt,budget):mos_engine_instance_reserve(c,w,prompt);
}
int mos_engine_instance_admit_check(struct engine_instance *c,u32 count,const struct mos_submission *items) {
    if(!c)return -ENODEV;
    return role_has_gpu?source_admit_check(&c->model,count,items):0;
}
int mos_engine_instance_release(struct engine_instance *c,const struct mos_work *w) {
    if(!c)return -ENODEV;
    if(role_has_gpu){int rc=source_release(&c->model,w);return rc?rc:source_uses_captured_kv(&c->model)?mos_gpu_release(w):0;}
    if (w->handle.slot >= 64 || !c->fixture_slots[w->handle.slot])
        return -EINVAL;
    c->fixture_slots[w->handle.slot] = false;
    return 0;
}
int mos_engine_instance_prefix(struct engine_instance *c,u32 op, const struct mos_work *w) {
    if(!c)return -ENODEV;
    if(role_has_gpu)return op==1?1:-EOPNOTSUPP;
    return op == 1 ? 1 : 0;
}
int mos_engine_instance_prefill_quantum(struct engine_instance *c,u32 requested, u32 count, const struct mos_work *w) {
    if(!c)return -ENODEV;
    if(role_has_gpu) {
        int q=source_prefill_quantum(&c->model,requested,count,w);if(q<0)return q;
        if(c->gpu_path==2)return q;
        int captured=mos_gpu_prefill_quantum(q,count,w);
        if(captured<0)return c->gpu_path==1?captured:q;
        c->model.quantum=captured;return captured;
    }
    return w->position == 0 && requested >= role_fixture_inputs ? (int)role_fixture_inputs : -EINVAL;
}
/* The device, not an individual Instance's last-path flag, decides whether
 * its captured compute register state still belongs to this execution. */
static int engine_restore_captured(struct engine_instance *c) {
    u64 epoch=m3_native_channel_epoch();
    if(c->last_captured && epoch!=~0ULL && c->captured_epoch==epoch)return 0;
    int rc=mos_gpu_resume();if(!rc)c->captured_epoch=epoch;return rc;
}
int mos_engine_instance_submit(struct engine_instance *c,u32 phase, u32 count, const struct mos_work *w) {
    if(!c)return -ENODEV;
    if(role_has_gpu) {
        if(c->captured_pending || c->model.step_queued)return -EBUSY;
        bool captured=source_uses_captured_kv(&c->model) && c->gpu_path!=2 && mos_gpu_supports(phase,count,w);
        if(!captured) {
            if(c->gpu_path==1)return -EOPNOTSUPP;
            c->last_captured=false;return source_submit(&c->model,phase,count,w);
        }
        int rc=source_drop_channel(&c->model);if(rc)return rc;
        rc=engine_restore_captured(c);if(rc)return rc;
        rc=mos_gpu_submit(phase,count,w);if(rc)return rc;
        memcpy(c->model.work,w,count*sizeof(*w));c->model.count=count;
        for(unsigned i=0;i<count;i++)c->model.ends[i]=w[i].position+(phase?1:min(w[i].count-w[i].position,c->model.quantum));
        c->model.step_queued=c->captured_pending=c->last_captured=true;return 0;
    }
    if (c->fixture_pending || !count || count > 64 || phase > 1)
        return -EINVAL;
    memcpy(c->fixture_work, w, count * sizeof(*w));
    c->fixture_count = count;
    c->fixture_phase = phase;
    c->fixture_pending = true;
    return 0;
}
int mos_engine_instance_poll(struct engine_instance *c,u32 *out) {
    if(!c)return -ENODEV;
    if(role_has_gpu) {
        if(!c->captured_pending)return source_poll(&c->model,out);
        int rc=mos_gpu_poll(out);if(rc!=1)return rc;
        for(unsigned i=0;i<c->model.count;i++)c->model.positions[c->model.work[i].handle.slot]=c->model.ends[i];
        c->model.step_queued=c->captured_pending=false;return 1;
    }
    if (!c->fixture_pending)
        return 0;
    for (unsigned i = 0; i < c->fixture_count; i++) {
        const struct mos_work *w = &c->fixture_work[i];
        unsigned index = c->fixture_phase ? w->position - role_fixture_inputs + 1 : 0;
        if (w->handle.slot >= 64 || !c->fixture_slots[w->handle.slot] || index >= role_fixture_outputs)
            return -EINVAL;
        if (index && w->token != role_fixture_output[index - 1])
            return -EIO;
        out[i] = role_fixture_output[index];
    }
    c->fixture_pending = false;
    return 1;
}
int mos_engine_instance_batch(struct engine_instance *c,u32 phase, u32 count, const struct mos_work *w, u32 *out) {
    if(!c)return -ENODEV;
    int rc = mos_engine_instance_submit(c,phase, count, w);
    if (rc)
        return rc;
    do {
        rc = mos_engine_instance_poll(c,out);
    } while (!rc);
    return rc == 1 ? 0 : rc;
}
int mos_engine_instance_placement_post(struct engine_instance *c,u32 resident,u64 step) {
    if(!c)return -ENODEV;
    if(!role_has_gpu)return -ENODEV;
    if(c->captured_pending)return -EBUSY;
    return source_placement_post(&c->model,resident,step);
}
int mos_engine_instance_placement_poll(struct engine_instance *c,u64 step) {
    if(!c)return -ENODEV;
    return role_has_gpu?source_placement_poll(&c->model,step):-ENODEV;
}
int mos_engine_instance_unload(struct engine_instance *c) {
    if(!c)return -ENODEV;
    if(role_has_gpu) {int rc=source_unload(&c->model);if(rc)return rc;}
    else {
        if(c->fixture_pending)return -EBUSY;
        for(unsigned i=0;i<64;i++)if(c->fixture_slots[i])return -EBUSY;
    }
    struct mos_object_id id=c->owner;
    int rc=mos_role_object_free(id);if(rc)return rc;
    if(service_engine==c)service_engine=NULL;
    return 0;
}
/* Existing controls address the one public service until the model registry
 * supplies explicit selectors. All execution methods carry their Instance. */
int mos_engine_path(u32 mode) {return mos_engine_instance_path(service_engine,mode);}
bool mos_engine_ready(void) {return mos_engine_instance_ready(service_engine);}
int mos_engine_profile(u32 op,u64 *out) {return mos_engine_instance_profile(service_engine,op,out);}
int mos_engine_admit_check(u32 count,const struct mos_submission *items) {return mos_engine_instance_admit_check(service_engine,count,items);}
