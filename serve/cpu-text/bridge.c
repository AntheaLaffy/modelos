/* SPDX-License-Identifier: MIT */
/* Native wrapper around unmodified wasm2c output. One serialized owner. */
#include "bridge.h"
#include "tokenizer.h"
#include <string.h>
#define INPUT_BYTES (128U<<10)
#define OUTPUT_TOKENS 32768U
#define DECODE_BYTES (64U<<10)
struct w2c_env { w2c_mos__text *module; };
static w2c_mos__text module;
static struct w2c_env environment={&module};
static int (*entropy)(unsigned char *,size_t);
static unsigned long long (*cpu_clock)(void);
static u32 input,encoded,decoded,wire_buffer;
static int initialized;
void mos_text_set_entropy(int (*fill)(unsigned char *,size_t)){entropy=fill;}
void mos_text_set_clock(unsigned long long (*clock)(void)){cpu_clock=clock;}
u64 w2c_env_mos_cpu_clock_ns(struct w2c_env *env){return cpu_clock?cpu_clock():0;}
u32 w2c_env_mos_random_fill(struct w2c_env *env,u32 offset,u32 bytes)
{
 wasm_rt_memory_t *memory=&env->module->w2c_memory;
 if(!entropy||(uint64_t)offset+bytes>memory->size)return 1;
 return entropy(memory->data+offset,bytes)?1:0;
}
int mos_text_init(const void *json,size_t bytes,size_t slots)
{
 if(initialized||!entropy||bytes>UINT32_MAX||slots>128)return -1;
 wasm_rt_init();wasm2c_mos__text_instantiate(&module,&environment);
 u32 address=w2c_mos__text_mos_text_alloc(&module,bytes);
 memcpy(module.w2c_memory.data+address,json,bytes);
 int result=(int32_t)w2c_mos__text_mos_text_init(&module,address,bytes,slots);
 w2c_mos__text_mos_text_free(&module,address,bytes);if(result)return result;
 input=w2c_mos__text_mos_text_alloc(&module,INPUT_BYTES);
 encoded=w2c_mos__text_mos_text_alloc(&module,OUTPUT_TOKENS*4);
 decoded=w2c_mos__text_mos_text_alloc(&module,DECODE_BYTES);
 wire_buffer=w2c_mos__text_mos_text_alloc(&module,1U<<20);
 initialized=1;return 0;
}
int mos_text_encode(const void *text,size_t bytes,unsigned int *output,size_t capacity)
{
 if(!initialized||bytes>INPUT_BYTES)return -1;
 memcpy(module.w2c_memory.data+input,text,bytes);
 int result=(int32_t)w2c_mos__text_mos_text_encode(&module,input,bytes,encoded,capacity<OUTPUT_TOKENS?capacity:OUTPUT_TOKENS);
 if(result>=0)memcpy(output,module.w2c_memory.data+encoded,result*4U);
 return result;
}
int mos_text_http_open(const void *body,size_t bytes,void *wire,size_t capacity)
{
 if(!initialized||bytes>INPUT_BYTES)return -1;
 memcpy(module.w2c_memory.data+input,body,bytes);
 int result=(int32_t)w2c_mos__text_mos_text_http_prepare(&module,input,bytes,wire_buffer,capacity<(1U<<20)?capacity:1U<<20);
 if(result>=0)result=(int32_t)w2c_mos__text_mos_text_http_adopt(&module,wire_buffer,result);
 if(result>=0)memcpy(wire,module.w2c_memory.data+wire_buffer,result);
 return result;
}
int mos_text_http_event(unsigned int id,unsigned int op,unsigned int value,void *output,size_t capacity)
{
 if(!initialized)return -1;
 int result=(int32_t)w2c_mos__text_mos_text_http_event(&module,id,op,value,decoded,capacity<DECODE_BYTES?capacity:DECODE_BYTES);
 if(result>=0)memcpy(output,module.w2c_memory.data+decoded,result);
 return result;
}
void mos_text_http_drop(unsigned int id){if(initialized)w2c_mos__text_mos_text_http_drop(&module,id);}
void mos_text_profile(unsigned int op,unsigned long long output[4])
{w2c_mos__text_mos_text_profile(&module,op,decoded);memcpy(output,module.w2c_memory.data+decoded,32);}
int mos_text_reset(size_t slot)
{return initialized?(int32_t)w2c_mos__text_mos_text_reset(&module,slot):-1;}
int mos_text_step(size_t slot,unsigned int token,unsigned int final_token,void *output,size_t capacity)
{
 if(!initialized)return -1;
 int result=(int32_t)w2c_mos__text_mos_text_step(&module,slot,token,final_token,decoded,capacity<DECODE_BYTES?capacity:DECODE_BYTES);
 if(result>=0)memcpy(output,module.w2c_memory.data+decoded,result);
 return result;
}
