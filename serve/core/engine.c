/* SPDX-License-Identifier: MIT */
/* One owner ABI. The absent-device backend is only the CPU suite's checked
 * fixture; it never claims model arithmetic or a GPU completion. */
#include "platform.h"
extern bool mos_gpu_ready(void);
extern int mos_gpu_load(void),mos_gpu_reserve(const struct mos_work *,const u32 *),mos_gpu_release(const struct mos_work *);
extern int mos_gpu_prefill_quantum(u32,u32,const struct mos_work *),mos_gpu_submit(u32,u32,const struct mos_work *),mos_gpu_poll(u32 *);
extern int mos_gpu_profile(u32,u64 *),mos_gpu_supports(u32,u32,const struct mos_work *),mos_gpu_resume(void);
#include "../engine/native-owner.c"
static struct source_instance source_model;
/* 0=qualified capture with native fallback,1=captured,2=native. */
static u32 gpu_path;
static bool captured_pending,last_captured;
int mos_engine_path(u32 mode) {
    if(mode>2)return -EINVAL;
    if(captured_pending || source_model.step_queued)return -EBUSY;
    gpu_path=mode;return 0;
}
static int reserve_both(const struct mos_work *w,const u32 *prompt,u32 budget) {
    int rc=source_reserve_budget(&source_model,w,prompt,budget);if(rc)return rc;
    rc=mos_gpu_reserve(w,prompt);
    if(rc){int release=source_release(&source_model,w);return release?release:rc;}
    return 0;
}
static bool fixture_slots[64], fixture_pending;
static struct mos_work fixture_work[64];
static unsigned fixture_count, fixture_phase;
int mos_native_model_input_present(void) {return source_image_present();}
int mos_engine_async(void) { return 1; }
bool mos_engine_ready(void) { return role_has_gpu ? source_model.live && mos_gpu_ready() : role_fixture_outputs != 0; }
int mos_engine_load(void) {
    if(role_has_gpu){int rc=mos_gpu_load();if(rc)return rc;last_captured=false;return source_load(&source_model,&source_default_image);}
    return role_fixture_inputs && role_fixture_outputs ? 0 : -ENODEV;
}
int mos_engine_prefix_start(void) { return 0; }
int mos_engine_profile(u32 op, u64 *out) {
    if(role_has_gpu) {
        mos_gpu_profile(op,NULL);
        source_profile_control(&source_model,op);
        if(op<=1) {
            memset(source_model.times,0,sizeof(source_model.times));
            source_model.times[0]=5;source_model.profiling=op==1;
            source_model.profile_step=false;
        }
        if(last_captured)return mos_gpu_profile(op,out);
        if(out)memcpy(out,source_model.times,sizeof(source_model.times));return 0;
    }
    if (out)
        memset(out, 0, 16 * sizeof(*out));
    return 0;
}
int mos_engine_reserve(const struct mos_work *w, const u32 *prompt) {
    if(role_has_gpu)return reserve_both(w,prompt,128);
    if (w->handle.slot >= 64 || fixture_slots[w->handle.slot] || w->count != role_fixture_inputs ||
        memcmp(prompt, role_fixture_input, w->count * 4))
        return -EINVAL;
    fixture_slots[w->handle.slot] = true;
    return 0;
}
int mos_engine_reserve_budget(const struct mos_work *w,const u32 *prompt,u32 budget) {
    return role_has_gpu?reserve_both(w,prompt,budget):mos_engine_reserve(w,prompt);
}
int mos_engine_admit_check(u32 count,const struct mos_submission *items) {
    return role_has_gpu?source_admit_check(&source_model,count,items):0;
}
int mos_engine_release(const struct mos_work *w) {
    if(role_has_gpu){int rc=source_release(&source_model,w);return rc?rc:mos_gpu_release(w);}
    if (w->handle.slot >= 64 || !fixture_slots[w->handle.slot])
        return -EINVAL;
    fixture_slots[w->handle.slot] = false;
    return 0;
}
int mos_engine_prefix(u32 op, const struct mos_work *w) {
    if(role_has_gpu)return op==1?1:-EOPNOTSUPP;
    return op == 1 ? 1 : 0;
}
int mos_engine_prefill_quantum(u32 requested, u32 count, const struct mos_work *w) {
    if(role_has_gpu) {
        int q=source_prefill_quantum(&source_model,requested,count,w);if(q<0)return q;
        if(gpu_path==2)return q;
        int captured=mos_gpu_prefill_quantum(q,count,w);
        if(captured<0)return gpu_path==1?captured:q;
        source_model.quantum=captured;return captured;
    }
    return w->position == 0 && requested >= role_fixture_inputs ? (int)role_fixture_inputs : -EINVAL;
}
int mos_engine_submit(u32 phase, u32 count, const struct mos_work *w) {
    if(role_has_gpu) {
        if(captured_pending || source_model.step_queued)return -EBUSY;
        bool captured=gpu_path!=2 && mos_gpu_supports(phase,count,w);
        if(!captured) {
            if(gpu_path==1)return -EOPNOTSUPP;
            last_captured=false;return source_submit(&source_model,phase,count,w);
        }
        int rc=source_drop_channel(&source_model);if(rc)return rc;
        if(!last_captured){rc=mos_gpu_resume();if(rc)return rc;}
        rc=mos_gpu_submit(phase,count,w);if(rc)return rc;
        memcpy(source_model.work,w,count*sizeof(*w));source_model.count=count;
        for(unsigned i=0;i<count;i++)source_model.ends[i]=w[i].position+(phase?1:min(w[i].count-w[i].position,source_model.quantum));
        source_model.step_queued=captured_pending=last_captured=true;return 0;
    }
    if (fixture_pending || !count || count > 64 || phase > 1)
        return -EINVAL;
    memcpy(fixture_work, w, count * sizeof(*w));
    fixture_count = count;
    fixture_phase = phase;
    fixture_pending = true;
    return 0;
}
int mos_engine_poll(u32 *out) {
    if(role_has_gpu) {
        if(!captured_pending)return source_poll(&source_model,out);
        int rc=mos_gpu_poll(out);if(rc!=1)return rc;
        for(unsigned i=0;i<source_model.count;i++)source_model.positions[source_model.work[i].handle.slot]=source_model.ends[i];
        source_model.step_queued=captured_pending=false;return 1;
    }
    if (!fixture_pending)
        return 0;
    for (unsigned i = 0; i < fixture_count; i++) {
        const struct mos_work *w = &fixture_work[i];
        unsigned index = fixture_phase ? w->position - role_fixture_inputs + 1 : 0;
        if (w->handle.slot >= 64 || !fixture_slots[w->handle.slot] || index >= role_fixture_outputs)
            return -EINVAL;
        if (index && w->token != role_fixture_output[index - 1])
            return -EIO;
        out[i] = role_fixture_output[index];
    }
    fixture_pending = false;
    return 1;
}
int mos_engine_batch(u32 phase, u32 count, const struct mos_work *w, u32 *out) {
    int rc = mos_engine_submit(phase, count, w);
    if (rc)
        return rc;
    do {
        rc = mos_engine_poll(out);
    } while (!rc);
    return rc == 1 ? 0 : rc;
}
int mos_engine_placement_post(u32 resident,u64 step) {
    if(!role_has_gpu)return -ENODEV;
    if(captured_pending)return -EBUSY;
    return source_placement_post(&source_model,resident,step);
}
int mos_engine_placement_poll(u64 step) {
    return role_has_gpu?source_placement_poll(&source_model,step):-ENODEV;
}
int mos_engine_unload(void) {
    if(role_has_gpu)return source_unload(&source_model);
    if (fixture_pending)
        return -EBUSY;
    memset(fixture_slots, 0, sizeof(fixture_slots));
    return 0;
}
