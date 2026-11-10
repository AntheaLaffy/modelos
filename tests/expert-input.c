/* SPDX-License-Identifier: MIT */
/* Actual typed restoration: direct destination ranges and controlled DMA fences. */
#include <stdint.h>
#include <string.h>
#include <assert.h>
#include <stdbool.h>
#include "serve/offload/expert-input.h"
static mos_u64 role_pa(const void *address){return (uintptr_t)address;}
#include "serve/offload/catalog.c"
#include "serve/offload/expert-input.c"
static unsigned char disk[96];
static bool reserved,active,allow;
static mos_u64 offset,length,destination;
static int reserve_busy,post_busy,post_error,reserve_error,poll_error;
static unsigned copies,posts;
int mos_offload_image_reserve_into(mos_u32 slot,mos_u64 source,mos_u64 target,mos_u64 bytes)
{
 assert(slot==7&&!reserved);
 if(reserve_busy){reserve_busy=0;return -16;}if(reserve_error)return reserve_error;
 assert(source>>48==MOS_OFFLOAD_SOURCE_PACK);source-=MOS_OFFLOAD_SOURCE(MOS_OFFLOAD_SOURCE_PACK);
 assert(bytes==16&&source<=sizeof(disk)-bytes);reserved=true;offset=source;length=bytes;destination=target;return 0;
}
int mos_offload_image_post(mos_u32 slot)
{
 assert(slot==7&&reserved&&!active);
 if(post_busy){post_busy=0;return -16;}if(post_error)return post_error;
 active=true;posts++;return 0;
}
int mos_offload_image_poll(void)
{
 assert(active);if(!allow)return 0;
 if(poll_error==-117)return -117;
 active=reserved=false;if(poll_error)return poll_error;
 memcpy((void *)(uintptr_t)destination,disk+offset,length);copies++;return 1;
}
static void reset(void)
{
 reserved=active=allow=false;reserve_busy=post_busy=post_error=reserve_error=poll_error=0;
 copies=posts=0;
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
 unsigned char target[50]={0},expected[48];unsigned char *out=target+1;
 for(unsigned r=0;r<3;r++)memcpy(expected+r*16,disk+r*32+16,16);
 struct mos_expert_input input={0};reset();
 assert(mos_expert_input_start(&input,tensors,&format,1,MOS_OFFLOAD_IMAGE_SLOTS,out,48)==-22);
 assert(mos_expert_input_start(&input,tensors,&format,2,7,out,48)==-22);
 assert(mos_expert_input_start(&input,tensors,&format,1,7,out,47)==-22);
 assert(input.state==MOS_EXPERT_EMPTY&&!reserved);
 assert(!mos_expert_input_start(&input,tensors,&format,1,7,out,48));
 assert(mos_expert_input_start(&input,tensors,&format,1,7,out,48)==-16);
 reserve_busy=post_busy=1;
 for(unsigned r=0;r<3;r++){
  to_poll(&input);assert(mos_expert_input_retire(&input)==-16);
  allow=false;assert(!mos_expert_input_poll(&input));assert(copies==r);
  allow=true;assert(mos_expert_input_poll(&input)==(r==2?1:0));
  assert(!reserved&&!active);
 }
 assert(!memcmp(out,expected,48)&&!target[0]&&!target[49]&&input.copied_bytes==48&&posts==3);
 assert(mos_expert_input_poll(&input)==1&&!active&&!reserved);
 assert(!mos_expert_input_retire(&input)&&input.state==MOS_EXPERT_EMPTY);
 reset();assert(!mos_expert_input_start(&input,tensors,&format,1,7,out,48));
 to_poll(&input);allow=true;poll_error=-5;
 assert(mos_expert_input_poll(&input)==-5&&input.state==MOS_EXPERT_FAILED&&!input.scratch);
 assert(!mos_expert_input_retire(&input));
 reset();assert(!mos_expert_input_start(&input,tensors,&format,1,7,out,48));
 reserve_error=-22;
 assert(mos_expert_input_poll(&input)==-22&&input.state==MOS_EXPERT_FAILED&&!reserved);
 assert(!mos_expert_input_retire(&input));
 for(unsigned scenario=0;scenario<2;scenario++){
  reset();input=(struct mos_expert_input){0};
  assert(!mos_expert_input_start(&input,tensors,&format,1,7,out,48));
  if(scenario==0)post_error=-22;
  else {to_poll(&input);poll_error=-117;allow=true;}
  for(unsigned n=0;n<8&&input.state!=MOS_EXPERT_QUARANTINED;n++)mos_expert_input_poll(&input);
  assert(mos_expert_input_poll(&input)==-117&&input.scratch);
  assert(mos_expert_input_retire(&input)==-16&&reserved&&!copies);
 }
 return 0;
}
