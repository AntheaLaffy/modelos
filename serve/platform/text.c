/* SPDX-License-Identifier: MIT */
/* The existing text component, posted as one CPU Op on a changeable role. */
#include "bridge.h"
#include "kernel-memory.h"
#include "platform.h"
void *mos_text_reserved_memory(unsigned table) {
    return role_va(table ? role_table_phys : role_linear_phys);
}
void __noreturn mos_text_kernel_trap(unsigned code) {
    role_panic("ROLE_TEXT_TRAP %u\n", code);
}
static int entropy(unsigned char *out, size_t bytes) {
    while (bytes--) {
        u64 x;
        u8 ok;
        unsigned tries = 0;
        do {
            asm volatile("rdrand %0; setc %1" : "=r"(x), "=qm"(ok));
        } while (!ok && ++tries < 32);
        if (!ok)
            return -5;
        *out++ = x;
    }
    return 0;
}
void get_random_bytes(void *p, size_t n) {
    if (entropy(p, n))
        role_panic("ROLE_ENTROPY\n");
}
static unsigned long long text_clock(void) { return role_now_ns(); }
int mos_owner_text_init(void) {
    mos_text_set_entropy(entropy);
    mos_text_set_clock(text_clock);
    u64 begin = role_now_ns();
    int result = mos_text_init(role_va(role_tokenizer_phys), role_tokenizer_bytes, 128);
    if (!result)
        pr_info("ROLE_TEXT_READY contexts=%u elapsed_ns=%llu\n", MOS_TEXT_CONTEXTS,
                role_now_ns() - begin);
    return result;
}
struct text_call {
    struct mos_text_model *model;
    bool routed;
    int image;
    const void *in;
    void *out;
    size_t bytes, capacity;
    int result;
    u64 posted, entered, finished;
};
static struct text_call call;
static bool pending;
static u64 boundary;
static int helper_cpu = -1;
static bool profiling;
/* Calls, mailbox-to-entry, execution, completion-to-owner, role commands.
 * The last four values returned by the API are the existing text counters. */
static u64 accounting[5];
static void encode(void *p) {
    struct text_call *c = p;
    if (profiling)
        c->entered = role_now_ns();
    if (c->routed) {
        c->image=mos_text_http_image(c->in,c->bytes);
        if (c->image<0 || (c->image==2&&!c->model)) {
            c->result=c->image<0?-EINVAL:-ENODEV;
            return;
        }
        if (c->image==1) c->model=NULL;
    }
    c->result = c->model ? mos_text_model_http_prepare(c->model, c->in, c->bytes, c->out, c->capacity)
                         : mos_text_http_prepare(c->in, c->bytes, c->out, c->capacity);
    if (profiling)
        c->finished = role_now_ns();
}
static int post_open(struct mos_text_model *model, bool routed, const void *in, size_t bytes, void *out, size_t capacity) {
    if (pending)
        return -EBUSY;
    boundary = role_next_boundary();
    if (helper_cpu < 0) {
        u64 begin = profiling ? role_now_ns() : 0;
        int cpu = role_acquire_worker(boundary);
        if (cpu < 0)
            return cpu;
        helper_cpu = cpu;
        if (profiling)
            accounting[4] += role_now_ns() - begin;
    }
    call = (struct text_call){.model = model, .routed = routed, .image = 1, .in = in, .out = out, .bytes = bytes, .capacity = capacity};
    if (profiling) {
        call.posted = role_now_ns();
    }
    int rc = 0;
    if (helper_cpu > 0)
        rc = role_cpu_post(helper_cpu, encode, &call, boundary);
    else
        encode(&call);
    if (!rc)
        pending = true;
    return rc;
}
bool mos_owner_text_poll_open(int *result) {
    if (!pending || (helper_cpu > 0 && !role_cpu_done(helper_cpu)))
        return false;
    u64 begin = profiling ? role_now_ns() : 0;
    *result = call.result;
    if (*result >= 0)
        *result = call.model ? mos_text_model_http_adopt(call.model, call.out, *result)
                             : mos_text_http_adopt(call.out, *result);
    pending = false;
    if (profiling) {
        accounting[0]++;
        accounting[1] += call.entered - call.posted;
        accounting[2] += call.finished - call.entered;
        accounting[3] += begin - call.finished;
    }
    return true;
}
void mos_owner_text_idle(void) {
    if (pending || helper_cpu < 0)
        return;
    if (helper_cpu > 0) {
        u64 begin = profiling ? role_now_ns() : 0;
        if (role_reconfigure(helper_cpu, ROLE_IDLE, role_next_boundary()))
            role_panic("ROLE_TEXT_IDLE\n");
        if (profiling)
            accounting[4] += role_now_ns() - begin;
    }
    helper_cpu = -1;
}
int mos_owner_text_profile(unsigned op, u64 *out) {
    if (pending)
        return -EBUSY;
    if (op <= 1) {
        profiling = op;
        if (op)
            memset(accounting, 0, sizeof(accounting));
    }
    u64 text[4];
    mos_text_profile(op, text);
    if (out) {
        memcpy(out, accounting, sizeof(accounting));
        memcpy(out + ARRAY_SIZE(accounting), text, sizeof(text));
    }
    return 0;
}
int mos_owner_text_event(unsigned id, unsigned op, unsigned value, void *out, size_t cap) {
    return mos_text_http_event(id, op, value, out, cap);
}
void mos_owner_text_drop(unsigned id) { mos_text_http_drop(id); }

/* Snapshot of the live text role, read by the owner without a mailbox Op. */
int mos_owner_text_core(void) { return helper_cpu; }

/* The worker keeps its selected Model through the prepare fence and adopt.
 * Null preserves the compiled default text component's existing ABI. */
int mos_owner_text_post_open(const void *in, size_t bytes, void *out, size_t capacity) {
    return mos_owner_text_post_open_for(NULL, in, bytes, out, capacity);
}
int mos_owner_text_event_for(struct mos_text_model *model, unsigned id, unsigned op,
                            unsigned value, void *out, size_t cap) {
    return model ? mos_text_model_http_event(model, id, op, value, out, cap)
                 : mos_text_http_event(id, op, value, out, cap);
}
void mos_owner_text_drop_for(struct mos_text_model *model, unsigned id) {
    if (model) mos_text_model_http_drop(model, id);
    else mos_text_http_drop(id);
}

int mos_owner_text_post_open_for(struct mos_text_model *model,const void *in,size_t bytes,void *out,size_t capacity) {
    return post_open(model,false,in,bytes,out,capacity);
}
int mos_owner_text_post_open_routed(struct mos_text_model *flash,const void *in,size_t bytes,void *out,size_t capacity) {
    return post_open(flash,true,in,bytes,out,capacity);
}
int mos_owner_text_image(void) {return call.image;}
