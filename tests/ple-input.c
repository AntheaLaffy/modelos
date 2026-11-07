/* SPDX-License-Identifier: MIT */
/* Actual PLE state machine, controlled CPU/disk fences; no numerical claim. */
#include <stdint.h>
#include <string.h>
#include <assert.h>
#include <stdbool.h>
#include "serve/offload/ple-input.h"
static void *role_va(mos_u64 address){return (void *)(uintptr_t)address;}
#include "serve/offload/ple-input.c"
static unsigned char disk[128*90],scratch[90];
static mos_u64 ticket,last,offset;
static int (*hash_task)(void *,mos_u32),(*decode_task)(void *,mos_u32);
static void *hash_context,*decode_context;
static bool active,reserved,resident,allow;
static int hash_bad,hash_outside,post_unknown,poll_unknown,disk_error,release_busy;
static unsigned hash_calls,decodes,disk_polls,releases;
int mos_strata_ple_rows(const int *tokens,int *history,mos_u32 count,mos_u32 *rows)
{
 hash_calls++;if(hash_bad)return -22;
 for(unsigned n=0;n<count*16;n++)rows[n]=hash_outside?128:n;
 history[0]=count>1?tokens[count-2]:history[1];history[1]=tokens[count-1];return 0;
}
void mos_strata_ple_decode_iq4(const unsigned char *raw,float *output)
{for(unsigned n=0;n<160;n++)output[n]=raw[0]*1000+n;decodes++;}
int mos_offload_coordinator_post(int (*task)(void *,mos_u32),void *opaque,mos_u64 *out)
{assert(!ticket&&!active);ticket=++last;*out=ticket;hash_task=task;hash_context=opaque;return post_unknown?-117:0;}
int mos_offload_coordinator_poll(mos_u64 id)
{
 assert(id==ticket&&id);if(poll_unknown)return -116;if(!allow)return 0;
 int rc=hash_task(hash_context,0);ticket=0;return rc?-5:1;
}
int mos_offload_image_reserve_typed(mos_u32 slot,mos_u64 source,mos_u64 destination,mos_u64 bytes,mos_u32 kind)
{assert(slot==7&&!destination&&bytes==90&&!kind&&!reserved&&!ticket);assert(source<=sizeof(disk)-bytes);reserved=true;offset=source;return 0;}
int mos_offload_image_target(mos_u32 slot,mos_u64 *address,mos_u64 *bytes)
{assert(slot==7&&reserved);*address=(uintptr_t)scratch;*bytes=90;return 0;}
int mos_offload_image_post_cpu(mos_u32 slot,int (*task)(void *,mos_u32),void *opaque)
{assert(slot==7&&reserved&&!active);active=true;decode_task=task;decode_context=opaque;return 0;}
int mos_offload_image_poll(void)
{
 assert(active);disk_polls++;if(!allow)return 0;
 active=false;if(disk_error){reserved=false;return -5;}
 memcpy(scratch,disk+offset,90);assert(!decode_task(decode_context,0));resident=true;return 1;
}
int mos_offload_image_release(mos_u32 slot)
{
 assert(slot==7&&reserved&&resident&&!active);releases++;
 if(release_busy){release_busy=0;return -16;}
 reserved=resident=false;return 0;
}
static void reset(void)
{
 ticket=0;active=reserved=resident=allow=false;
 hash_bad=hash_outside=post_unknown=poll_unknown=disk_error=release_busy=0;
 hash_calls=decodes=disk_polls=releases=0;
}
static void to_row(struct mos_ple_input *p)
{
 for(unsigned n=0;n<8&&p->state!=MOS_PLE_POLL;n++)assert(!mos_ple_input_poll(p));
 assert(p->state==MOS_PLE_POLL&&active);
}
int main(void)
{
 struct mos_source_object table={.bytes=128*90,.shape={160,128,0,0},.dtype=20,.kind=1};
 int history[2]={3,4},tokens[8]={10,11,12,13,14,15,16,17};
 static float output[8*2560+1];struct mos_ple_input p={0};reset();
 for(unsigned r=0;r<128;r++)memset(disk+r*90,r,90);
 output[8*2560]=42;
 assert(mos_ple_input_start(&p,&table,tokens,9,history,7,output,sizeof(output))==-22);
 assert(mos_ple_input_start(&p,&table,tokens,8,history,7,output,8*10240-1)==-22);
 assert(!mos_ple_input_start(&p,&table,tokens,8,history,7,output,sizeof(output)));
 tokens[7]=999; /* admitted token snapshot, not a borrowed mutable token array */
 assert(!mos_ple_input_poll(&p));assert(p.state==MOS_PLE_HASH_POLL);
 assert(!mos_ple_input_poll(&p)&&!hash_calls&&history[1]==4);
 allow=true;assert(!mos_ple_input_poll(&p)&&hash_calls==1&&history[1]==4);
 for(unsigned row=0;row<128;row++){
  to_row(&p);allow=false;assert(!mos_ple_input_poll(&p)&&history[1]==4);
  assert(mos_ple_input_retire(&p)==-16);
  allow=true;assert(!mos_ple_input_poll(&p)&&history[1]==4);
  unsigned before=disk_polls;release_busy=1;
  assert(!mos_ple_input_poll(&p)&&disk_polls==before&&history[1]==4);
  assert(mos_ple_input_poll(&p)==(row==127?1:0)&&disk_polls==before);
 }
 assert(history[0]==16&&history[1]==17&&decodes==128&&output[8*2560]==42);
 for(unsigned row=0;row<128;row++)for(unsigned col=0;col<160;col++)assert(output[row*160+col]==(float)(row*1000+col));
 assert(mos_ple_input_poll(&p)==1&&!mos_ple_input_retire(&p));
 /* Failed partial gather leaves the persistent token history unchanged. */
 reset();history[0]=3;history[1]=4;
 assert(!mos_ple_input_start(&p,&table,tokens,1,history,7,output,sizeof(output)));
 allow=true;assert(!mos_ple_input_poll(&p));assert(!mos_ple_input_poll(&p));
 to_row(&p);assert(!mos_ple_input_poll(&p));assert(!mos_ple_input_poll(&p));
 to_row(&p);disk_error=1;assert(mos_ple_input_poll(&p)==-5);
 assert(history[0]==3&&history[1]==4&&!mos_ple_input_retire(&p));
 for(unsigned scenario=0;scenario<4;scenario++){
  reset();p=(struct mos_ple_input){0};
  assert(!mos_ple_input_start(&p,&table,tokens,1,history,7,output,sizeof(output)));
  if(scenario==0)hash_bad=1;else if(scenario==1)hash_outside=1;
  else if(scenario==2)post_unknown=1;else poll_unknown=1;
  allow=true;mos_ple_input_poll(&p);if(scenario!=2)mos_ple_input_poll(&p);
  assert(history[0]==3&&history[1]==4&&!decodes&&!reserved);
  if(scenario<2)assert(mos_ple_input_poll(&p)==-5&&!mos_ple_input_retire(&p));
  else assert(mos_ple_input_poll(&p)==-117&&p.ticket&&mos_ple_input_retire(&p)==-16);
 }
 return 0;
}
