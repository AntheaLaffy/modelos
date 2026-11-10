/* SPDX-License-Identifier: MIT */
/* Actual PLE state machine: hash on the coordinator, one cold row batch, decode
 * on the coordinator; controlled fences, no numerical claim. */
#include <stdint.h>
#include <string.h>
#include <assert.h>
#include <stdbool.h>
#include "serve/offload/ple-input.h"
static void *role_va(mos_u64 address){return (void *)(uintptr_t)address;}
#include "serve/offload/ple-input.c"
#define LOGICAL 0x1000U
static unsigned char disk[128*90],buffer[MOS_PLE_ROWS*MOS_PLE_ROW_STRIDE];
static mos_u64 ticket,last,sources[MOS_PLE_ROWS];
static mos_u32 batch,*batch_shifts;
static int (*task)(void *,mos_u32);
static void *context;
static bool rows_active,allow;
static int hash_bad,hash_outside,post_unknown,poll_unknown,rows_busy,rows_error,rows_unknown,disk_error;
static unsigned hash_calls,decodes,row_posts;
int mos_strata_ple_rows(const int *tokens,int *history,mos_u32 count,mos_u32 *rows)
{
 hash_calls++;if(hash_bad)return -22;
 for(unsigned n=0;n<count*16;n++)rows[n]=hash_outside?128:127-n;
 history[0]=count>1?tokens[count-2]:history[1];history[1]=tokens[count-1];return 0;
}
void mos_strata_ple_decode_iq4(const unsigned char *raw,float *output)
{for(unsigned n=0;n<160;n++)output[n]=raw[0]*1000+n;decodes++;}
int mos_offload_coordinator_post(int (*t)(void *,mos_u32),void *opaque,mos_u64 *out)
{assert(!ticket&&!rows_active);ticket=++last;*out=ticket;task=t;context=opaque;return post_unknown?-117:0;}
int mos_offload_coordinator_poll(mos_u64 id)
{
 assert(id==ticket&&id);if(poll_unknown)return -116;if(!allow)return 0;
 int rc=task(context,0);ticket=0;return rc?-5:1;
}
int mos_offload_rows_post(const mos_u64 *offsets,mos_u32 count,mos_u32 bytes,mos_u64 destination,mos_u64 stride,mos_u32 *shifts)
{
 assert(!ticket&&!rows_active&&bytes==90&&stride==MOS_PLE_ROW_STRIDE&&destination==(uintptr_t)buffer);
 assert(count&&count<=MOS_PLE_ROWS);row_posts++;
 if(rows_busy){rows_busy=0;return -16;}
 if(rows_error)return rows_error;
 for(mos_u32 n=0;n<count;n++){
  assert(offsets[n]>>48==MOS_OFFLOAD_SOURCE_PACK);
  sources[n]=(offsets[n]&((1ULL<<48)-1))-LOGICAL;assert(sources[n]<=sizeof(disk)-bytes);
  shifts[n]=n%7; /* the device's sector offset of the row inside its page */
 }
 batch=count;batch_shifts=shifts;rows_active=true;return 0;
}
int mos_offload_rows_poll(void)
{
 assert(rows_active);if(rows_unknown)return -116;if(!allow)return 0;
 rows_active=false;if(disk_error)return -5;
 for(mos_u32 n=0;n<batch;n++)memcpy(buffer+(mos_u64)n*MOS_PLE_ROW_STRIDE+batch_shifts[n],disk+sources[n],90);
 return 1;
}
static void reset(void)
{
 ticket=0;rows_active=allow=false;
 hash_bad=hash_outside=post_unknown=poll_unknown=rows_busy=rows_error=rows_unknown=disk_error=0;
 hash_calls=decodes=row_posts=0;memset(buffer,0xff,sizeof(buffer));
}
/* Poll an allowed machine until it reaches state. */
static void until(struct mos_ple_input *p,enum mos_ple_input_state state)
{
 for(unsigned n=0;n<8&&p->state!=state;n++)assert(!mos_ple_input_poll(p));
 assert(p->state==state);
}
int main(void)
{
 struct mos_source_object table={.bytes=128*90,.logical=LOGICAL,.shape={160,128,0,0},.dtype=20,.kind=1};
 int history[2]={3,4},tokens[8]={10,11,12,13,14,15,16,17};
 static float output[8*2560+1];struct mos_ple_input p={0};reset();
 mos_u64 physical=(uintptr_t)buffer;
 for(unsigned r=0;r<128;r++)memset(disk+r*90,r,90);
 output[8*2560]=42;
 assert(mos_ple_input_start(&p,&table,tokens,9,history,buffer,physical,output,sizeof(output))==-22);
 assert(mos_ple_input_start(&p,&table,tokens,8,history,buffer,physical,output,8*10240-1)==-22);
 assert(mos_ple_input_start(&p,&table,tokens,8,history,0,physical,output,sizeof(output))==-22);
 assert(mos_ple_input_start(&p,&table,tokens,8,history,buffer,0,output,sizeof(output))==-22);
 assert(!mos_ple_input_start(&p,&table,tokens,8,history,buffer,physical,output,sizeof(output)));
 assert(mos_ple_input_start(&p,&table,tokens,8,history,buffer,physical,output,sizeof(output))==-16);
 tokens[7]=999; /* admitted token snapshot, not a borrowed mutable token array */
 /* Hash on the coordinator; history stays until every row decodes. */
 assert(!mos_ple_input_poll(&p)&&p.state==MOS_PLE_HASH_POLL);
 assert(!mos_ple_input_poll(&p)&&!hash_calls&&history[1]==4);
 assert(mos_ple_input_retire(&p)==-16);
 allow=true;assert(!mos_ple_input_poll(&p)&&hash_calls==1&&history[1]==4&&p.state==MOS_PLE_ROWS_POST);
 /* A Move holding the queue defers the batch; then all 128 rows go together. */
 rows_busy=1;assert(!mos_ple_input_poll(&p)&&p.state==MOS_PLE_ROWS_POST&&row_posts==1);
 assert(!mos_ple_input_poll(&p)&&p.state==MOS_PLE_ROWS_POLL&&row_posts==2&&batch==128);
 for(unsigned n=0;n<128;n++)assert(sources[n]==(127-n)*90);
 allow=false;assert(!mos_ple_input_poll(&p)&&history[1]==4&&!decodes);
 assert(mos_ple_input_retire(&p)==-16);
 allow=true;assert(!mos_ple_input_poll(&p)&&p.state==MOS_PLE_DECODE_POST&&!decodes&&history[1]==4);
 assert(!mos_ple_input_poll(&p)&&p.state==MOS_PLE_DECODE_POLL);
 allow=false;assert(!mos_ple_input_poll(&p)&&!decodes&&history[1]==4);
 assert(mos_ple_input_retire(&p)==-16);
 allow=true;assert(mos_ple_input_poll(&p)==1);
 assert(history[0]==16&&history[1]==17&&decodes==128&&output[8*2560]==42);
 for(unsigned row=0;row<128;row++)for(unsigned col=0;col<160;col++)
  assert(output[row*160+col]==(float)((127-row)*1000+col));
 assert(mos_ple_input_poll(&p)==1&&!mos_ple_input_retire(&p)&&p.state==MOS_PLE_EMPTY);
 /* A failed row batch leaves the persistent token history unchanged. */
 reset();allow=true;
 assert(!mos_ple_input_start(&p,&table,tokens,1,history,buffer,physical,output,sizeof(output)));
 until(&p,MOS_PLE_ROWS_POLL);assert(batch==16);
 disk_error=1;assert(mos_ple_input_poll(&p)==-5&&!decodes);
 assert(history[0]==16&&history[1]==17&&mos_ple_input_poll(&p)==-5&&!mos_ple_input_retire(&p));
 /* A refused batch fails without a Move in flight. */
 reset();allow=true;
 assert(!mos_ple_input_start(&p,&table,tokens,1,history,buffer,physical,output,sizeof(output)));
 until(&p,MOS_PLE_ROWS_POST);rows_error=-28;
 assert(mos_ple_input_poll(&p)==-28&&!rows_active&&!mos_ple_input_retire(&p));
 /* Fenced hash failures retire; uncertain ownership quarantines. */
 for(unsigned scenario=0;scenario<5;scenario++){
  reset();p=(struct mos_ple_input){0};
  assert(!mos_ple_input_start(&p,&table,tokens,1,history,buffer,physical,output,sizeof(output)));
  if(scenario==0)hash_bad=1;else if(scenario==1)hash_outside=1;
  else if(scenario==2)post_unknown=1;else if(scenario==3)poll_unknown=1;else rows_unknown=1;
  allow=true;
  if(scenario==4){until(&p,MOS_PLE_ROWS_POLL);}
  else{mos_ple_input_poll(&p);if(scenario!=2)mos_ple_input_poll(&p);}
  assert(history[0]==16&&history[1]==17&&!decodes);
  if(scenario<2)assert(mos_ple_input_poll(&p)==-5&&!row_posts&&!mos_ple_input_retire(&p));
  else if(scenario==4)assert(mos_ple_input_poll(&p)==-117&&p.state==MOS_PLE_QUARANTINED&&mos_ple_input_retire(&p)==-16);
  else assert(mos_ple_input_poll(&p)==-117&&p.ticket&&mos_ple_input_retire(&p)==-16);
 }
 return 0;
}
