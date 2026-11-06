/* SPDX-License-Identifier: MIT */
/* One owner ABI. The absent-device backend is only the CPU suite's checked
 * fixture; it never claims model arithmetic or a GPU completion. */
#include "platform.h"
#include "../engine/native-owner.c"
static bool fixture_slots[64], fixture_pending;
static struct mos_work fixture_work[64];
static unsigned fixture_count, fixture_phase;
int mos_native_model_input_present(void) {return source_image_present();}
int mos_engine_async(void) { return 1; }
bool mos_engine_ready(void) { return role_has_gpu ? source_model.live : role_fixture_outputs != 0; }
int mos_engine_load(void) {
    if(role_has_gpu)return source_load();
    return role_fixture_inputs && role_fixture_outputs ? 0 : -ENODEV;
}
int mos_engine_prefix_start(void) { return 0; }
int mos_engine_profile(u32 op, u64 *out) {
    if(role_has_gpu) {
        if(op==0)memset(source_model.times,0,sizeof(source_model.times));
        if(out)memcpy(out,source_model.times,sizeof(source_model.times));return 0;
    }
    if (out)
        memset(out, 0, 16 * sizeof(*out));
    return 0;
}
int mos_engine_reserve(const struct mos_work *w, const u32 *prompt) {
    if(role_has_gpu)return source_reserve(w,prompt);
    if (w->handle.slot >= 64 || fixture_slots[w->handle.slot] || w->count != role_fixture_inputs ||
        memcmp(prompt, role_fixture_input, w->count * 4))
        return -EINVAL;
    fixture_slots[w->handle.slot] = true;
    return 0;
}
int mos_engine_reserve_budget(const struct mos_work *w,const u32 *prompt,u32 budget) {
    return role_has_gpu?source_reserve_budget(w,prompt,budget):mos_engine_reserve(w,prompt);
}
int mos_engine_admit_check(u32 count,const struct mos_submission *items) {
    return role_has_gpu?source_admit_check(count,items):0;
}
int mos_engine_release(const struct mos_work *w) {
    if(role_has_gpu)return source_release(w);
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
    if(role_has_gpu)return source_prefill_quantum(requested,count,w);
    return w->position == 0 && requested >= role_fixture_inputs ? (int)role_fixture_inputs : -EINVAL;
}
int mos_engine_submit(u32 phase, u32 count, const struct mos_work *w) {
    if(role_has_gpu)return source_submit(phase,count,w);
    if (fixture_pending || !count || count > 64 || phase > 1)
        return -EINVAL;
    memcpy(fixture_work, w, count * sizeof(*w));
    fixture_count = count;
    fixture_phase = phase;
    fixture_pending = true;
    return 0;
}
int mos_engine_poll(u32 *out) {
    if(role_has_gpu)return source_poll(out);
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
int mos_engine_unload(void) {
    if(role_has_gpu)return source_unload();
    if (fixture_pending)
        return -EBUSY;
    memset(fixture_slots, 0, sizeof(fixture_slots));
    return 0;
}
