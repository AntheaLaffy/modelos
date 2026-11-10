/* SPDX-License-Identifier: MIT */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
static unsigned char pack[80000],raw[80000],output[240000];
static uint64_t role_pa(const void *address){return (uintptr_t)address;}
#include "serve/offload/data-input.c"
static int (*callback)(void *,mos_u32);static void *context;
static unsigned held,pending,allow,unknown,posts;
static uint64_t offset,bytes,target;
int mos_offload_image_reserve_into(mos_u32 slot,mos_u64 source,mos_u64 destination,mos_u64 size){
 assert(source>>48==MOS_OFFLOAD_SOURCE_PACK);source-=MOS_OFFLOAD_SOURCE(MOS_OFFLOAD_SOURCE_PACK);
 assert(slot==7&&!held&&!pending&&source+size<=sizeof(pack));
 assert(destination>=(uintptr_t)output&&destination+size<=(uintptr_t)(output+sizeof(output)));
 held=1;offset=source;bytes=size;target=destination;return 0;
}
int mos_offload_image_post(mos_u32 slot){
 assert(slot==7&&held&&!pending);if(unknown)return -117;
 pending=1;posts++;return 0;
}
int mos_offload_image_poll(void){assert(held&&pending==1);if(!allow)return 0;memcpy((void *)(uintptr_t)target,pack+offset,bytes);pending=held=0;return 1;}
int mos_offload_coordinator_post(int (*fn)(void *,mos_u32),void *opaque,mos_u64 *ticket){
 assert(!held&&!pending);callback=fn;context=opaque;pending=2;*ticket=++posts;return 0;
}
int mos_offload_coordinator_poll(mos_u64 ticket){assert(ticket==posts&&pending==2);if(!allow)return 0;assert(!callback(context,0));pending=0;return 1;}
static const struct mos_data_span spans[]={
 {13,70001,9,MOS_DATA_RAW,0},
 {80003,70003,11,MOS_DATA_PACK,0},
 {160007,70007,0,MOS_DATA_ZERO,0}
};
int main(void){
 for(unsigned n=0;n<sizeof(pack);n++){pack[n]=(n*3+1)%251;raw[n]=(n*7+5)%253;}
 memset(output,0xa5,sizeof(output));struct mos_data_input i={0};
 struct mos_data_span bad=spans[0];bad.offset=sizeof(output)-1;
 assert(mos_data_input_start(&i,&bad,1,output,sizeof(output),raw,sizeof(raw),sizeof(pack),7)==-22);
 assert(!mos_data_input_start(&i,spans,3,output,sizeof(output),raw,sizeof(raw),sizeof(pack),7));
 int rc=0;unsigned waits=0;
 for(unsigned n=0;n<200&&!rc;n++){
  allow=0;rc=mos_data_input_poll(&i);
  if(pending){assert(!rc);assert(mos_data_input_retire(&i)==-16);assert(!mos_data_input_poll(&i));waits++;allow=1;rc=mos_data_input_poll(&i);}
 }
 assert(rc==1&&waits==3&&i.initialized_bytes==210011&&i.cpu_ops==2&&i.move_ops==1);
 assert(bytes==70003&&!held&&!pending); /* One span, no64KiB scratch fragmentation. */
 for(unsigned n=0;n<sizeof(output);n++){
  unsigned char expected=0xa5;
  if(n>=13&&n<70014)expected=raw[n-13+9];
  if(n>=80003&&n<150006)expected=pack[n-80003+11];
  if(n>=160007&&n<230014)expected=0;
  assert(output[n]==expected);
 }
 assert(!mos_data_input_retire(&i));unknown=1;
 assert(!mos_data_input_start(&i,spans+1,1,output,sizeof(output),raw,sizeof(raw),sizeof(pack),7));
 rc=0;for(unsigned n=0;n<20&&!rc;n++)rc=mos_data_input_poll(&i);
 assert(rc==-117&&held&&!pending&&mos_data_input_retire(&i)==-16);
 return 0;
}
