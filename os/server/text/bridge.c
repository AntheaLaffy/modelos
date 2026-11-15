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
    bool initialized;
} __attribute__((aligned(64)));
/* Caller storage is a model-owned RAM object; no model-count registry. */
struct mos_text_model {
    struct text_context contexts[MOS_TEXT_CONTEXTS];
    bool started, ready;
} __attribute__((aligned(64)));
static struct mos_text_model default_model;
extern int mos_text_bind_model_memory(void *,size_t,void *,size_t) __attribute__((weak));
#define MODEL_API __attribute__((used,retain,visibility("default")))
static int (*entropy)(unsigned char *, size_t);
static unsigned long long (*cpu_clock)(void);
static bool runtime_started;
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
    c->initialized = true;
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
/* The tokenizer is parsed once. The second context is instantiated (its own
 * memory and funcref table), then given a copy of the first context's
 * initialized linear memory and stack pointer: the same tokenizer state and
 * buffers, independent from then on. */
static int copy_context(struct text_context *c, struct text_context *from) {
    c->environment.module = wasm(c);
    wasm2c_mos__text_instantiate(wasm(c), &c->environment);
    c->initialized = true;
    wasm_rt_memory_t *target = &wasm(c)->w2c_memory, *source = &wasm(from)->w2c_memory;
    /* Each runtime reports a failed grow differently; the size says it all. */
    if (target->pages < source->pages)
        wasm_rt_grow_memory(target, source->pages - target->pages);
    if (target->size != source->size)
        return -1;
    memcpy(target->data, source->data, source->size);
    wasm(c)->w2c_0x5F_stack_pointer = wasm(from)->w2c_0x5F_stack_pointer;
    c->input = from->input;
    c->encoded = from->encoded;
    c->decoded = from->decoded;
    c->wire = from->wire;
    return 0;
}
MODEL_API int mos_text_model_init(struct mos_text_model *model, size_t storage_bytes, const struct mos_text_model_memory *memory, const void *json, size_t bytes, size_t slots) {
    if (!model || storage_bytes < sizeof(*model) || (uintptr_t)model % 64 || model->started || !__atomic_load_n(&entropy, __ATOMIC_ACQUIRE) || bytes > UINT32_MAX ||
        !slots || slots > UINT32_MAX)
        return -1;
    /* Initialization is serialized by the caller, with no live text Op on
     * this model. Allocation binding is used only while instantiating;
     * subsequent grow touches each module's own retained linear region. */
    if (mos_text_bind_model_memory) {
        if (!memory && model != &default_model) return -1;
        int rc=mos_text_bind_model_memory(memory?memory->linear:NULL,
            memory?memory->linear_bytes:0,memory?memory->table:NULL,
            memory?memory->table_bytes:0);
        if (rc) return rc;
    } else if (memory) return -1;
    memset(model,0,sizeof(*model));model->started = true;
    if (!runtime_started) { wasm_rt_init(); runtime_started = true; }
    /* Initialization is serialized; serving never initializes an instance. */
    int result = init_context(&model->contexts[OWNER], json, bytes, slots);
    if (!result)
        result = copy_context(&model->contexts[ENCODER], &model->contexts[OWNER]);
    model->ready = result == 0;
    return result;
}
MODEL_API int mos_text_model_encode(struct mos_text_model *model, const void *text, size_t bytes, unsigned int *output, size_t capacity) {
    if (!model || !model->ready || bytes > INPUT_BYTES)
        return -1;
    struct text_context *c = &model->contexts[ENCODER];
    memcpy(wasm(c)->w2c_memory.data + c->input, text, bytes);
    int result = (int32_t)w2c_mos__text_mos_text_encode(
        wasm(c), c->input, bytes, c->encoded,
        capacity < OUTPUT_TOKENS ? capacity : OUTPUT_TOKENS);
    if (result >= 0)
        memcpy(output, wasm(c)->w2c_memory.data + c->encoded, result * 4U);
    return result;
}
MODEL_API int mos_text_model_http_prepare(struct mos_text_model *model, const void *body, size_t bytes, void *wire, size_t capacity) {
    if (!model || !model->ready || bytes > INPUT_BYTES)
        return -1;
    struct text_context *c = &model->contexts[ENCODER];
    memcpy(wasm(c)->w2c_memory.data + c->input, body, bytes);
    int result = (int32_t)w2c_mos__text_mos_text_http_prepare(
        wasm(c), c->input, bytes, c->wire, capacity < WIRE_BYTES ? capacity : WIRE_BYTES);
    if (result >= 0)
        memcpy(wire, wasm(c)->w2c_memory.data + c->wire, result);
    return result;
}
MODEL_API size_t mos_text_model_http_available(struct mos_text_model *model) {
    if (!model || !model->ready)
        return 0;
    return w2c_mos__text_mos_text_http_available(wasm(&model->contexts[OWNER]));
}
MODEL_API int mos_text_model_http_adopt(struct mos_text_model *model, void *wire, size_t bytes) {
    if (!model || !model->ready || bytes < 16 || bytes > WIRE_BYTES)
        return -1;
    struct text_context *c = &model->contexts[OWNER];
    memcpy(wasm(c)->w2c_memory.data + c->wire, wire, bytes);
    int result = (int32_t)w2c_mos__text_mos_text_http_adopt(wasm(c), c->wire, bytes);
    if (result >= 0)
        memcpy(wire, wasm(c)->w2c_memory.data + c->wire, result);
    return result;
}
MODEL_API int mos_text_model_http_open(struct mos_text_model *model, const void *body, size_t bytes, void *wire, size_t capacity) {
    int result = mos_text_model_http_prepare(model, body, bytes, wire, capacity);
    return result < 0 ? result : mos_text_model_http_adopt(model, wire, result);
}
MODEL_API int mos_text_model_http_event(struct mos_text_model *model, unsigned int id, unsigned int op, unsigned int value, void *output, size_t capacity) {
    if (!model || !model->ready)
        return -1;
    struct text_context *c = &model->contexts[OWNER];
    int result = (int32_t)w2c_mos__text_mos_text_http_event(
        wasm(c), id, op, value, c->decoded,
        capacity < DECODE_BYTES ? capacity : DECODE_BYTES);
    if (result >= 0)
        memcpy(output, wasm(c)->w2c_memory.data + c->decoded, result);
    return result;
}
MODEL_API void mos_text_model_http_drop(struct mos_text_model *model, unsigned int id) {
    if (model && model->ready)
        w2c_mos__text_mos_text_http_drop(wasm(&model->contexts[OWNER]), id);
}
MODEL_API void mos_text_model_profile(struct mos_text_model *model, unsigned int op, unsigned long long output[4]) {
    memset(output, 0, 32);
    if (!model || !model->ready)
        return;
    /* The role adapter refuses profile/reset while the encoder Op is pending.
     * Each component retains its clock boundary; add the separate work totals. */
    for (unsigned i = 0; i < MOS_TEXT_CONTEXTS; i++) {
        struct text_context *c = &model->contexts[i];
        unsigned long long sample[4];
        w2c_mos__text_mos_text_profile(wasm(c), op, c->decoded);
        memcpy(sample, wasm(c)->w2c_memory.data + c->decoded, sizeof(sample));
        for (unsigned k = 0; k < 4; k++)
            output[k] += sample[k];
    }
}
MODEL_API int mos_text_model_reset(struct mos_text_model *model, size_t slot) {
    return model && model->ready ? (int32_t)w2c_mos__text_mos_text_reset(wasm(&model->contexts[OWNER]), slot) : -1;
}
MODEL_API int mos_text_model_step(struct mos_text_model *model, size_t slot, unsigned int token, unsigned int final_token, void *output, size_t capacity) {
    if (!model || !model->ready)
        return -1;
    struct text_context *c = &model->contexts[OWNER];
    int result = (int32_t)w2c_mos__text_mos_text_step(
        wasm(c), slot, token, final_token, c->decoded,
        capacity < DECODE_BYTES ? capacity : DECODE_BYTES);
    if (result >= 0)
        memcpy(output, wasm(c)->w2c_memory.data + c->decoded, result);
    return result;
}

MODEL_API size_t mos_text_model_bytes(void) {return sizeof(struct mos_text_model);}
MODEL_API int mos_text_model_close(struct mos_text_model *model) {
    if (!model || !model->started) return -1;
    /* Caller first fences every CPU Op and network user. A terminal SSE
     * publication does not drop its Request; do not free that decoder. */
    for (unsigned i=0;i<MOS_TEXT_CONTEXTS;i++)
        if (model->contexts[i].initialized &&
            w2c_mos__text_mos_text_live(wasm(&model->contexts[i]))) return -16;
    model->ready = false;
    for (unsigned i=0;i<MOS_TEXT_CONTEXTS;i++)
        if (model->contexts[i].initialized)
            wasm2c_mos__text_free(wasm(&model->contexts[i]));
    memset(model,0,sizeof(*model));return 0;
}
/* Existing single-model callers retain their original default binding. */
int mos_text_init(const void *json, size_t bytes, size_t slots) {return mos_text_model_init(&default_model, sizeof(default_model), NULL, json, bytes, slots);}
int mos_text_encode(const void *text, size_t bytes, unsigned int *output, size_t capacity) {return mos_text_model_encode(&default_model, text, bytes, output, capacity);}
int mos_text_http_prepare(const void *body, size_t bytes, void *wire, size_t capacity) {return mos_text_model_http_prepare(&default_model, body, bytes, wire, capacity);}
size_t mos_text_http_available(void) {return mos_text_model_http_available(&default_model);}
int mos_text_http_adopt(void *wire, size_t bytes) {return mos_text_model_http_adopt(&default_model, wire, bytes);}
int mos_text_http_open(const void *body, size_t bytes, void *wire, size_t capacity) {return mos_text_model_http_open(&default_model, body, bytes, wire, capacity);}
int mos_text_http_event(unsigned int id, unsigned int op, unsigned int value, void *output, size_t capacity) {return mos_text_model_http_event(&default_model, id, op, value, output, capacity);}
void mos_text_http_drop(unsigned int id) {mos_text_model_http_drop(&default_model, id);}
void mos_text_profile(unsigned int op, unsigned long long output[4]) {mos_text_model_profile(&default_model, op, output);}
int mos_text_reset(size_t slot) {return mos_text_model_reset(&default_model, slot);}
int mos_text_step(size_t slot, unsigned int token, unsigned int final_token, void *output, size_t capacity) {return mos_text_model_step(&default_model, slot, token, final_token, output, capacity);}

int mos_text_http_image(const void *body,size_t bytes,const char *native_name,
 unsigned int binding) {
    struct text_context *c=&default_model.contexts[ENCODER];
    size_t name_bytes=strlen(native_name);
    if (!default_model.ready||bytes>INPUT_BYTES||name_bytes>WIRE_BYTES) return -1;
    memcpy(wasm(c)->w2c_memory.data+c->input,body,bytes);
    /* The encoder's wire output is idle until preparation follows selection. */
    memcpy(wasm(c)->w2c_memory.data+c->wire,native_name,name_bytes);
    return (int32_t)w2c_mos__text_mos_text_http_image(wasm(c),c->input,bytes,c->wire,
     name_bytes,binding);
}
