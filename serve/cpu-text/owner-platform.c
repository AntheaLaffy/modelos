/* SPDX-License-Identifier: MIT */
/* One serialized production text component; the owner posts long encodes. */
#include <linux/init.h>
#include <linux/io.h>
#include <linux/ktime.h>
#include <linux/random.h>
#include <linux/rcupdate.h>
#include <linux/smp.h>
#include <linux/vmalloc.h>
#include <asm/fpu/api.h>
#include <asm/irq_stack.h>
#include "bridge.h"
#include "text-asset.h"
static void *linear_memory,*table_memory,*text_stack;
void *mos_text_reserved_memory(unsigned int table){return table?table_memory:linear_memory;}
void __noreturn mos_text_kernel_trap(unsigned int code){panic("owner text trap %u",code);}
static unsigned long long text_clock(void){return ktime_get_ns();}
static int entropy_fill(unsigned char *out,size_t bytes){get_random_bytes(out,bytes);return 0;}
struct text_call {unsigned op,id,frame,value;const void *input;void *output;size_t bytes,capacity;int result;};
static noinline void text_dispatch(struct text_call *c)
{
 switch(c->op){
 case 0:c->result=mos_text_init(c->input,c->bytes,128);break;
 case 1:c->result=mos_text_http_open(c->input,c->bytes,c->output,c->capacity);break;
 case 2:c->result=mos_text_http_event(c->id,c->frame,c->value,c->output,c->capacity);break;
 case 3:mos_text_http_drop(c->id);break;
 }
}
#define TEXT_CALL_ARGUMENT , [arg1] "r" (call)
static int text_invoke(struct text_call *call)
{
 kernel_fpu_begin();
 call_on_stack((char *)text_stack+(512U<<10)-16,text_dispatch,ASM_CALL_ARG1,TEXT_CALL_ARGUMENT);
 kernel_fpu_end();return call->result;
}
int mos_owner_text_init(void)
{
 linear_memory=vmalloc(512UL<<20);table_memory=vmalloc(4UL<<20);text_stack=vmalloc(512UL<<10);
 if(!linear_memory||!table_memory||!text_stack)return -ENOMEM;
 mos_text_set_entropy(entropy_fill);mos_text_set_clock(text_clock);
 void *asset=memremap(MODELOS_TEXT_ASSET_PHYS,MODELOS_TEXT_ASSET_BYTES,MEMREMAP_WB);if(!asset)return -ENOMEM;
 struct text_call call={.op=0,.input=asset,.bytes=MODELOS_TEXT_ASSET_BYTES};int status=text_invoke(&call);memunmap(asset);return status;
}
/* A capacity-one SPSC descriptor ring. The owner retains both buffers until
 * poll acquires the completion. Short event/drop calls run only while this
 * ring is empty, so the original tokenizer/AOT memory has one caller. */
static struct text_call encode_call;
static u32 encode_posted ____cacheline_aligned,encode_done ____cacheline_aligned;
int mos_owner_text_post_open(const void *in,size_t bytes,void *out,size_t capacity)
{
 u32 sequence=READ_ONCE(encode_posted);
 if(smp_load_acquire(&encode_done)!=sequence)return -EBUSY;
 encode_call=(struct text_call){.op=1,.input=in,.bytes=bytes,.output=out,.capacity=capacity};
 smp_store_release(&encode_posted,sequence+1);return 0;
}
bool mos_owner_text_poll_open(int *result)
{
 if(smp_load_acquire(&encode_done)!=READ_ONCE(encode_posted))return false;
 *result=encode_call.result;return true;
}
void mos_owner_text_worker(void)
{
 u32 seen=0;
 for(;;){
  u32 sequence=smp_load_acquire(&encode_posted);
  if(sequence!=seen){text_invoke(&encode_call);seen=sequence;smp_store_release(&encode_done,sequence);}
  /* Transitional boot kernel only; M4 workers use the same descriptor Op. */
  rcu_all_qs();cpu_relax();
 }
}
int mos_owner_text_event(unsigned id,unsigned op,unsigned value,void *out,size_t capacity)
{struct text_call c={.op=2,.id=id,.frame=op,.value=value,.output=out,.capacity=capacity};return text_invoke(&c);}
void mos_owner_text_drop(unsigned id){struct text_call c={.op=3,.id=id};text_invoke(&c);}
