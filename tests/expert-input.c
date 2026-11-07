/* SPDX-License-Identifier: MIT */
/* Actual typed restoration code, controlled queue and CPU fences only. */
#include <stdint.h>
#include <string.h>
#include <assert.h>
#include <stdbool.h>
#include "serve/offload/expert-input.h"
static void *role_va(mos_u64 address){return (void *)(uintptr_t)address;}
#include "serve/offload/catalog.c"
#include "serve/offload/expert-input.c"
static unsigned char disk[96],scratch[16];
static bool reserved,resident,active,allow;
static mos_u64 offset,length;
static int (*continuation)(void *,mos_u32);
static void *context;
static int reserve_busy,post_busy,post_error,target_error,release_busy,poll_error;
static unsigned polls,releases,copies,posts;
int mos_offload_image_reserve_typed(mos_u32 slot,mos_u64 source,mos_u64 destination,mos_u64 bytes,mos_u32 kind)
{
 assert(slot==7&&!destination&&kind==2&&!reserved);
 if(reserve_busy){reserve_busy=0;return -16;}
 assert(bytes==16&&source<=sizeof(disk)-bytes);reserved=true;offset=source;length=bytes;return 0;
}
int mos_offload_image_target(mos_u32 slot,mos_u64 *address,mos_u64 *bytes)
{
 assert(slot==7&&reserved);if(target_error)return -22;
 *address=(uintptr_t)scratch;*bytes=length;return 0;
}
int mos_offload_image_post_cpu(mos_u32 slot,int (*task)(void *,mos_u32),void *opaque)
{
 assert(slot==7&&reserved&&!active);
 if(post_busy){post_busy=0;return -16;}if(post_error)return post_error;
 active=true;posts++;continuation=task;context=opaque;return 0;
}
int mos_offload_image_poll(void)
{
 assert(active);polls++;if(!allow)return 0;
 active=false;if(poll_error){reserved=false;return poll_error;}
 memcpy(scratch,disk+offset,length);assert(!continuation(context,0));copies++;
 resident=true;return 1;
}
int mos_offload_image_release(mos_u32 slot)
{
 assert(slot==7&&reserved&&resident&&!active);releases++;
 if(release_busy){release_busy=0;return -16;}
 reserved=resident=false;return 0;
}
static void reset(void)
{
 reserved=resident=active=allow=false;reserve_busy=post_busy=post_error=target_error=release_busy=poll_error=0;
 polls=releases=copies=posts=0;
}
static void to_poll(struct mos_expert_input *input)
{
 for(unsigned n=0;n<10&&input->state!=MOS_EXPERT_POLL;n++)assert(!mos_expert_input_poll(input));
 assert(input->state==MOS_EXPERT_POLL);
}
int main(void)
{
 struct mos_strata_expert_format format={.n_embd=2,.n_ff=2,.gu_row=8,.down_row=8,
  .up_offset=16,.down_offset=32,.blob_bytes=48};
 struct mos_source_object objects[3]={0};const struct mos_source_object *tensors[3];
 for(unsigned r=0;r<3;r++){
  objects[r].logical=r*32;objects[r].bytes=32;objects[r].shape[0]=2;
  objects[r].shape[1]=2;objects[r].shape[2]=2;objects[r].kind=1;tensors[r]=objects+r;
 }
 for(unsigned n=0;n<sizeof(disk);n++)disk[n]=n+1;
 unsigned char destination[48]={0},expected[48];
 for(unsigned r=0;r<3;r++)memcpy(expected+r*16,disk+r*32+16,16);
 struct mos_expert_input input={0};reset();
 assert(mos_expert_input_start(&input,tensors,&format,1,MOS_OFFLOAD_IMAGE_SLOTS,destination,48)==-22);
 assert(mos_expert_input_start(&input,tensors,&format,2,7,destination,48)==-22);
 assert(mos_expert_input_start(&input,tensors,&format,1,7,destination,47)==-22);
 assert(input.state==MOS_EXPERT_EMPTY&&!reserved);
 assert(!mos_expert_input_start(&input,tensors,&format,1,7,destination,48));
 assert(mos_expert_input_start(&input,tensors,&format,1,7,destination,48)==-16);
 reserve_busy=post_busy=1;
 for(unsigned r=0;r<3;r++){
  to_poll(&input);assert(mos_expert_input_retire(&input)==-16);
  allow=false;assert(!mos_expert_input_poll(&input));assert(copies==r);
  allow=true;assert(!mos_expert_input_poll(&input));assert(input.state==MOS_EXPERT_RELEASE);
  unsigned old_polls=polls;release_busy=1;
  assert(!mos_expert_input_poll(&input));assert(polls==old_polls);
  assert(mos_expert_input_poll(&input)==(r==2?1:0));assert(polls==old_polls);
 }
 assert(!memcmp(destination,expected,48)&&input.copied_bytes==48&&posts==3);
 assert(mos_expert_input_poll(&input)==1&&!active&&!reserved);
 assert(!mos_expert_input_retire(&input)&&input.state==MOS_EXPERT_EMPTY);
 reset();assert(!mos_expert_input_start(&input,tensors,&format,1,7,destination,48));
 to_poll(&input);allow=true;poll_error=-5;
 assert(mos_expert_input_poll(&input)==-5&&input.state==MOS_EXPERT_FAILED&&!input.scratch);
 assert(!mos_expert_input_retire(&input));
 for(unsigned scenario=0;scenario<2;scenario++){
  reset();input=(struct mos_expert_input){0};
  assert(!mos_expert_input_start(&input,tensors,&format,1,7,destination,48));
  if(scenario==0)post_error=-22;else target_error=1;
  for(unsigned n=0;n<8&&input.state!=MOS_EXPERT_QUARANTINED;n++)mos_expert_input_poll(&input);
  assert(mos_expert_input_poll(&input)==-117&&input.scratch);
  assert(mos_expert_input_retire(&input)==-16&&reserved&&!copies);
 }
 return 0;
}
