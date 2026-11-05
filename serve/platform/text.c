/* SPDX-License-Identifier: MIT */
/* The existing text component, posted as one CPU Op on a changeable role. */
#include "bridge.h"
#include "platform.h"
void *mos_text_reserved_memory(unsigned table) {
    return role_va(table ? role_table_phys : role_linear_phys);
}
void __noreturn mos_text_kernel_trap(unsigned code) { role_panic("ROLE_TEXT_TRAP %u\n", code); }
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
    return mos_text_init(role_va(role_tokenizer_phys), role_tokenizer_bytes, 128);
}
struct text_call {
    const void *in;
    void *out;
    size_t bytes, capacity;
    int result;
};
static struct text_call call;
static bool pending;
static u64 boundary;
static void encode(void *p) {
    struct text_call *c = p;
    c->result = mos_text_http_open(c->in, c->bytes, c->out, c->capacity);
}
int mos_owner_text_post_open(const void *in, size_t bytes, void *out, size_t capacity) {
    if (pending)
        return -EBUSY;
    boundary = role_next_boundary();
    if (role_reconfigure(1, ROLE_CPU, boundary))
        return -EBUSY;
    call = (struct text_call){in, out, bytes, capacity, 0};
    int rc = role_cpu_post(1, encode, &call, boundary);
    if (!rc)
        pending = true;
    return rc;
}
bool mos_owner_text_poll_open(int *result) {
    if (!pending || !role_cpu_done(1))
        return false;
    *result = call.result;
    pending = false;
    if (role_reconfigure(1, ROLE_IDLE, boundary))
        role_panic("ROLE_TEXT_IDLE\n");
    return true;
}
int mos_owner_text_event(unsigned id, unsigned op, unsigned value, void *out, size_t cap) {
    if (pending)
        return -EBUSY;
    return mos_text_http_event(id, op, value, out, cap);
}
void mos_owner_text_drop(unsigned id) {
    if (pending)
        role_panic("ROLE_TEXT_DROP_IN_FLIGHT\n");
    mos_text_http_drop(id);
}
