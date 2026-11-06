/* SPDX-License-Identifier: MIT */
/* One compiled algorithm, independent encoder and owner instance state. */
#include "bridge.h"
#include "instance.h"
#include "kernel-memory.h"
#include <string.h>
#define INPUT_BYTES (128U << 10)
#define OUTPUT_TOKENS 32768U
#define DECODE_BYTES (64U << 10)
#define WIRE_BYTES (1U << 20)
enum { OWNER, ENCODER };
_Static_assert(MOS_TEXT_CONTEXTS == 2, "one owner and one encoder instance");
struct w2c_env {
    w2c_mos__text *module;
};
struct text_context {
    struct mos_text_instance instance;
    struct w2c_env environment;
    u32 input, encoded, decoded, wire;
} __attribute__((aligned(64)));
static struct text_context contexts[MOS_TEXT_CONTEXTS];
static int (*entropy)(unsigned char *, size_t);
static unsigned long long (*cpu_clock)(void);
static bool started, ready;
static w2c_mos__text *wasm(struct text_context *c) { return &c->instance.module; }
void mos_text_set_entropy(int (*fill)(unsigned char *, size_t)) {
    __atomic_store_n(&entropy, fill, __ATOMIC_RELEASE);
}
void mos_text_set_clock(unsigned long long (*clock)(void)) {
    __atomic_store_n(&cpu_clock, clock, __ATOMIC_RELEASE);
}
u64 w2c_env_mos_cpu_clock_ns(struct w2c_env *env) {
    unsigned long long (*clock)(void) = __atomic_load_n(&cpu_clock, __ATOMIC_ACQUIRE);
    return clock ? clock() : 0;
}
u32 w2c_env_mos_random_fill(struct w2c_env *env, u32 offset, u32 bytes) {
    wasm_rt_memory_t *memory = &env->module->w2c_memory;
    int (*fill)(unsigned char *, size_t) = __atomic_load_n(&entropy, __ATOMIC_ACQUIRE);
    if (!fill || (uint64_t)offset + bytes > memory->size)
        return 1;
    return fill(memory->data + offset, bytes) ? 1 : 0;
}
static int init_context(struct text_context *c, const void *json, size_t bytes,
                        size_t slots) {
    c->environment.module = wasm(c);
    wasm2c_mos__text_instantiate(wasm(c), &c->environment);
    u32 address = w2c_mos__text_mos_text_alloc(wasm(c), bytes);
    memcpy(wasm(c)->w2c_memory.data + address, json, bytes);
    int result = (int32_t)w2c_mos__text_mos_text_init(wasm(c), address, bytes, slots);
    w2c_mos__text_mos_text_free(wasm(c), address, bytes);
    if (result)
        return result;
    c->input = w2c_mos__text_mos_text_alloc(wasm(c), INPUT_BYTES);
    c->encoded = w2c_mos__text_mos_text_alloc(wasm(c), OUTPUT_TOKENS * 4);
    c->decoded = w2c_mos__text_mos_text_alloc(wasm(c), DECODE_BYTES);
    c->wire = w2c_mos__text_mos_text_alloc(wasm(c), WIRE_BYTES);
    return 0;
}
int mos_text_init(const void *json, size_t bytes, size_t slots) {
    if (started || !__atomic_load_n(&entropy, __ATOMIC_ACQUIRE) || bytes > UINT32_MAX ||
        !slots || slots > 128)
        return -1;
    started = true;
    wasm_rt_init();
    /* Initialization is serialized; serving never initializes an instance. */
    int result = init_context(&contexts[OWNER], json, bytes, slots);
    if (!result)
        result = init_context(&contexts[ENCODER], json, bytes, 1);
    ready = result == 0;
    return result;
}
int mos_text_encode(const void *text, size_t bytes, unsigned int *output, size_t capacity) {
    if (!ready || bytes > INPUT_BYTES)
        return -1;
    struct text_context *c = &contexts[ENCODER];
    memcpy(wasm(c)->w2c_memory.data + c->input, text, bytes);
    int result = (int32_t)w2c_mos__text_mos_text_encode(
        wasm(c), c->input, bytes, c->encoded,
        capacity < OUTPUT_TOKENS ? capacity : OUTPUT_TOKENS);
    if (result >= 0)
        memcpy(output, wasm(c)->w2c_memory.data + c->encoded, result * 4U);
    return result;
}
int mos_text_http_prepare(const void *body, size_t bytes, void *wire, size_t capacity) {
    if (!ready || bytes > INPUT_BYTES)
        return -1;
    struct text_context *c = &contexts[ENCODER];
    memcpy(wasm(c)->w2c_memory.data + c->input, body, bytes);
    int result = (int32_t)w2c_mos__text_mos_text_http_prepare(
        wasm(c), c->input, bytes, c->wire, capacity < WIRE_BYTES ? capacity : WIRE_BYTES);
    if (result >= 0)
        memcpy(wire, wasm(c)->w2c_memory.data + c->wire, result);
    return result;
}
int mos_text_http_adopt(void *wire, size_t bytes) {
    if (!ready || bytes < 16 || bytes > WIRE_BYTES)
        return -1;
    struct text_context *c = &contexts[OWNER];
    memcpy(wasm(c)->w2c_memory.data + c->wire, wire, bytes);
    int result = (int32_t)w2c_mos__text_mos_text_http_adopt(wasm(c), c->wire, bytes);
    if (result >= 0)
        memcpy(wire, wasm(c)->w2c_memory.data + c->wire, result);
    return result;
}
int mos_text_http_open(const void *body, size_t bytes, void *wire, size_t capacity) {
    int result = mos_text_http_prepare(body, bytes, wire, capacity);
    return result < 0 ? result : mos_text_http_adopt(wire, result);
}
int mos_text_http_event(unsigned int id, unsigned int op, unsigned int value, void *output,
                        size_t capacity) {
    if (!ready)
        return -1;
    struct text_context *c = &contexts[OWNER];
    int result = (int32_t)w2c_mos__text_mos_text_http_event(
        wasm(c), id, op, value, c->decoded,
        capacity < DECODE_BYTES ? capacity : DECODE_BYTES);
    if (result >= 0)
        memcpy(output, wasm(c)->w2c_memory.data + c->decoded, result);
    return result;
}
void mos_text_http_drop(unsigned int id) {
    if (ready)
        w2c_mos__text_mos_text_http_drop(wasm(&contexts[OWNER]), id);
}
void mos_text_profile(unsigned int op, unsigned long long output[4]) {
    memset(output, 0, 32);
    if (!ready)
        return;
    /* The role adapter refuses profile/reset while the encoder Op is pending.
     * Each component retains its clock boundary; add the separate work totals. */
    for (unsigned i = 0; i < MOS_TEXT_CONTEXTS; i++) {
        struct text_context *c = &contexts[i];
        unsigned long long sample[4];
        w2c_mos__text_mos_text_profile(wasm(c), op, c->decoded);
        memcpy(sample, wasm(c)->w2c_memory.data + c->decoded, sizeof(sample));
        for (unsigned k = 0; k < 4; k++)
            output[k] += sample[k];
    }
}
int mos_text_reset(size_t slot) {
    return ready ? (int32_t)w2c_mos__text_mos_text_reset(wasm(&contexts[OWNER]), slot) : -1;
}
int mos_text_step(size_t slot, unsigned int token, unsigned int final_token, void *output,
                  size_t capacity) {
    if (!ready)
        return -1;
    struct text_context *c = &contexts[OWNER];
    int result = (int32_t)w2c_mos__text_mos_text_step(
        wasm(c), slot, token, final_token, c->decoded,
        capacity < DECODE_BYTES ? capacity : DECODE_BYTES);
    if (result >= 0)
        memcpy(output, wasm(c)->w2c_memory.data + c->decoded, result);
    return result;
}
