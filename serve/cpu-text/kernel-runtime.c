/* SPDX-License-Identifier: MIT */
/* WABT platform allocation adapter. The production tokenizer stays unchanged. */
#include "wasm-rt.h"
#include "kernel-memory.h"
#define LINEAR_BYTES MOS_TEXT_LINEAR_BYTES
#define TABLE_BYTES MOS_TEXT_TABLE_BYTES
extern void *mos_text_reserved_memory(unsigned int);
extern void mos_text_kernel_trap(unsigned int) __attribute__((noreturn));
uint32_t wasm_rt_call_stack_depth;
void wasm_rt_init(void){}
bool wasm_rt_is_initialized(void){return true;}
void wasm_rt_trap(wasm_rt_trap_t code){mos_text_kernel_trap(code);}
void wasm_rt_allocate_memory(wasm_rt_memory_t *memory,uint64_t initial,uint64_t maximum,bool is64)
{
 if(is64||initial>LINEAR_BYTES/65536)wasm_rt_trap(WASM_RT_TRAP_EXHAUSTION);
 memory->data=mos_text_reserved_memory(0);memory->pages=initial;memory->max_pages=maximum<LINEAR_BYTES/65536?maximum:LINEAR_BYTES/65536;
 memory->size=initial*65536;memory->is64=false;memset(memory->data,0,memory->size);
}
uint64_t wasm_rt_grow_memory(wasm_rt_memory_t *memory,uint64_t pages)
{
 uint64_t old=memory->pages;if(pages>memory->max_pages-old)return UINT32_MAX;
 memory->pages+=pages;memset(memory->data+memory->size,0,pages*65536);memory->size=memory->pages*65536;return old;
}
void wasm_rt_free_memory(wasm_rt_memory_t *memory){memory->data=NULL;}
void wasm_rt_allocate_funcref_table(wasm_rt_funcref_table_t *table,uint32_t elements,uint32_t maximum)
{
 if((uint64_t)elements*sizeof(wasm_rt_funcref_t)>TABLE_BYTES)wasm_rt_trap(WASM_RT_TRAP_EXHAUSTION);
 table->data=mos_text_reserved_memory(1);table->size=elements;table->max_size=maximum;memset(table->data,0,elements*sizeof(wasm_rt_funcref_t));
}
void wasm_rt_free_funcref_table(wasm_rt_funcref_table_t *table){table->data=NULL;}
