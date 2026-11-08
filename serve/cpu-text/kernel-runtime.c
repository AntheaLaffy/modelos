/* SPDX-License-Identifier: MIT */
/* WABT platform allocation adapter. The production tokenizer stays unchanged. */
#include "kernel-memory.h"
#include "wasm-rt.h"
#define LINEAR_BYTES MOS_TEXT_INSTANCE_LINEAR_BYTES
#define TABLE_BYTES MOS_TEXT_INSTANCE_TABLE_BYTES
extern void *mos_text_reserved_memory(unsigned int);
extern void mos_text_kernel_trap(unsigned int) __attribute__((noreturn));
/* Only initialization allocates these instance slices. Each later memory grow
 * touches its own linear storage; owner and encoder never share a Wasm heap. */
static unsigned memories_used, tables_used;
static void *bound_linear,*bound_table;
static size_t bound_linear_bytes,bound_table_bytes;
/* Owner-serialized initialization binding only. Existing modules grow from
 * their memory/table descriptor and never consult this mutable binding. */
int mos_text_bind_model_memory(void *linear,size_t linear_bytes,void *table,size_t table_bytes) {
    if (!linear && !table && !linear_bytes && !table_bytes) {
        bound_linear=bound_table=NULL;
        bound_linear_bytes=bound_table_bytes=0;
    } else {
        uintptr_t l=(uintptr_t)linear,t=(uintptr_t)table;
        if (!l || !t || l%65536 || t%64 ||
            linear_bytes<2*65536 || linear_bytes%(2*65536) ||
            table_bytes<128 || table_bytes%128 ||
            linear_bytes>UINTPTR_MAX-l || table_bytes>UINTPTR_MAX-t ||
            (l<t+table_bytes && t<l+linear_bytes)) return -1;
        bound_linear=linear;bound_table=table;
        bound_linear_bytes=linear_bytes/2;bound_table_bytes=table_bytes/2;
    }
    memories_used=tables_used=0;return 0;
}
void wasm_rt_init(void) {}
bool wasm_rt_is_initialized(void) { return true; }
void wasm_rt_trap(wasm_rt_trap_t code) { mos_text_kernel_trap(code); }
void wasm_rt_allocate_memory(wasm_rt_memory_t *memory, uint64_t initial, uint64_t maximum,
                             bool is64) {
    size_t capacity=bound_linear?bound_linear_bytes:LINEAR_BYTES;
    if (is64 || initial > capacity / 65536 || initial > maximum ||
        memories_used >= MOS_TEXT_CONTEXTS)
        wasm_rt_trap(WASM_RT_TRAP_EXHAUSTION);
    memory->data = (uint8_t *)(bound_linear?bound_linear:mos_text_reserved_memory(0)) + capacity * memories_used++;
    memory->pages = initial;
    memory->max_pages = maximum < capacity / 65536 ? maximum : capacity / 65536;
    memory->size = initial * 65536;
    memory->is64 = false;
    memset(memory->data, 0, memory->size);
}
uint64_t wasm_rt_grow_memory(wasm_rt_memory_t *memory, uint64_t pages) {
    uint64_t old = memory->pages;
    if (pages > memory->max_pages - old)
        return UINT32_MAX;
    memory->pages += pages;
    memset(memory->data + memory->size, 0, pages * 65536);
    memory->size = memory->pages * 65536;
    return old;
}
void wasm_rt_free_memory(wasm_rt_memory_t *memory) { memory->data = NULL; }
void wasm_rt_allocate_funcref_table(wasm_rt_funcref_table_t *table, uint32_t elements,
                                    uint32_t maximum) {
    size_t bytes=bound_table?bound_table_bytes:TABLE_BYTES;
    uint32_t capacity = bytes / sizeof(wasm_rt_funcref_t);
    if (elements > capacity || elements > maximum || tables_used >= MOS_TEXT_CONTEXTS)
        wasm_rt_trap(WASM_RT_TRAP_EXHAUSTION);
    table->data =
        (void *)((uint8_t *)(bound_table?bound_table:mos_text_reserved_memory(1)) + bytes * tables_used++);
    table->size = elements;
    table->max_size = maximum < capacity ? maximum : capacity;
    memset(table->data, 0, elements * sizeof(wasm_rt_funcref_t));
}
void wasm_rt_free_funcref_table(wasm_rt_funcref_table_t *table) { table->data = NULL; }
