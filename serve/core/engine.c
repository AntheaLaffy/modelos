/* SPDX-License-Identifier: MIT */
/* One owner ABI. The absent-device backend is only the CPU suite's checked
 * fixture; it never claims model arithmetic or a GPU completion. */
#include "platform.h"
extern int mos_gpu_load(void), mos_gpu_async(void), mos_gpu_unload(void),
    mos_gpu_prefix_start(void);
extern bool mos_gpu_ready(void);
extern int mos_gpu_reserve(const struct mos_work *, const u32 *);
extern int mos_gpu_release(const struct mos_work *);
extern int mos_gpu_prefix(u32, const struct mos_work *);
extern int mos_gpu_profile(u32, u64 *);
extern int mos_gpu_prefill_quantum(u32, u32, const struct mos_work *);
extern int mos_gpu_submit(u32, u32, const struct mos_work *);
extern int mos_gpu_poll(u32 *);
#include "../engine/native-owner.c"
static bool fixture_slots[64], fixture_pending;
static struct mos_work fixture_work[64];
static unsigned fixture_count, fixture_phase;
static bool native_source_context(void) {
    struct m3_native_context context;
    return role_has_gpu && !m3_gpu_native_context(&context);
}
int mos_native_model_input_present(void) {return source_image_present();}
int mos_engine_async(void) { return 1; }
bool mos_engine_ready(void) { return native_source_context() ? source_model.live : role_has_gpu ? mos_gpu_ready() : role_fixture_outputs != 0; }
int mos_engine_load(void) {
    if(native_source_context())return source_load();
    return role_has_gpu ? mos_gpu_load()
                        : (role_fixture_inputs && role_fixture_outputs ? 0 : -ENODEV);
}
int mos_engine_prefix_start(void) { if(native_source_context())return 0;return role_has_gpu ? mos_gpu_prefix_start() : 0; }
int mos_engine_profile(u32 op, u64 *out) {
    if(native_source_context()) {
        if(op==0)memset(source_model.times,0,sizeof(source_model.times));
        if(out)memcpy(out,source_model.times,sizeof(source_model.times));return 0;
    }
    if (role_has_gpu)
        return mos_gpu_profile(op, out);
    if (out)
        memset(out, 0, 16 * sizeof(*out));
    return 0;
}
int mos_engine_reserve(const struct mos_work *w, const u32 *prompt) {
    if(native_source_context())return source_reserve(w,prompt);
    if (role_has_gpu)
        return mos_gpu_reserve(w, prompt);
    if (w->handle.slot >= 64 || fixture_slots[w->handle.slot] || w->count != role_fixture_inputs ||
        memcmp(prompt, role_fixture_input, w->count * 4))
        return -EINVAL;
    fixture_slots[w->handle.slot] = true;
    return 0;
}
int mos_engine_release(const struct mos_work *w) {
    if(native_source_context())return source_release(w);
    if (role_has_gpu)
        return mos_gpu_release(w);
    if (w->handle.slot >= 64 || !fixture_slots[w->handle.slot])
        return -EINVAL;
    fixture_slots[w->handle.slot] = false;
    return 0;
}
int mos_engine_prefix(u32 op, const struct mos_work *w) {
    if(native_source_context())return op==1?1:-EOPNOTSUPP;
    return role_has_gpu ? mos_gpu_prefix(op, w) : (op == 1 ? 1 : 0);
}
int mos_engine_prefill_quantum(u32 requested, u32 count, const struct mos_work *w) {
    if(native_source_context())return source_prefill_quantum(requested,count,w);
    return role_has_gpu
               ? mos_gpu_prefill_quantum(requested, count, w)
               : (w->position == 0 && requested >= role_fixture_inputs ? (int)role_fixture_inputs
                                                                       : -EINVAL);
}
int mos_engine_submit(u32 phase, u32 count, const struct mos_work *w) {
    if(native_source_context())return source_submit(phase,count,w);
    if (role_has_gpu)
        return mos_gpu_submit(phase, count, w);
    if (fixture_pending || !count || count > 64 || phase > 1)
        return -EINVAL;
    memcpy(fixture_work, w, count * sizeof(*w));
    fixture_count = count;
    fixture_phase = phase;
    fixture_pending = true;
    return 0;
}
int mos_engine_poll(u32 *out) {
    if(native_source_context())return source_poll(out);
    if (role_has_gpu)
        return mos_gpu_poll(out);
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
    if(native_source_context())return source_unload();
    if (role_has_gpu)
        return mos_gpu_unload();
    if (fixture_pending)
        return -EBUSY;
    memset(fixture_slots, 0, sizeof(fixture_slots));
    return 0;
}
