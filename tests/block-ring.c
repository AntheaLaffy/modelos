/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
typedef uint8_t u8;
typedef uint32_t u32;
typedef uint64_t u64;
#include "../serve/core/block-ring.h"
int main(void) {
 /* Actual1024-descriptor virtqueue: three descriptors per read. */
 enum {slots=1024/3};struct role_block_request q[slots]={0};
 for(unsigned round=0;round<4;round++) {
  for(unsigned i=0;i<slots;i++) {
   assert(role_block_find(q,slots)==(int)i);
   assert(!role_block_begin(q+i,1+(u64)round*slots+i,512*(i+1)));
   assert(role_block_begin(q+i,999,512)==-16);
  }
  assert(role_block_find(q,slots)==-16);
  for(unsigned i=0;i<slots;i++) {
   unsigned k=(i*37)%slots;u64 cookie=q[k].cookie;
   assert(role_block_complete(q+k,q[k].bytes+2,0)==-5&&q[k].active);
   assert(role_block_complete(q+k,1,255)==-5&&q[k].active);
   assert(!role_block_complete(q+k,q[k].bytes+1,0)&&q[k].cookie==cookie);
   assert(role_block_complete(q+k,q[k].bytes+1,0)==-5);
  }
 }
 assert(!role_block_begin(q,10000,1024));
 assert(role_block_complete(q,1,1)==1&&!q->active); /* I/O error is fenced. */
 assert(role_block_begin(q,0,512)==-22&&!q->active);
 assert(role_block_begin(q,1,513)==-22&&!q->active);
 assert(!role_block_begin_status(q,10001)&&q->bytes==0);
 assert(role_block_complete(q,0,0)==-5&&q->active);
 assert(role_block_complete(q,513,0)==-5&&q->active);
 assert(!role_block_complete(q,1,0)&&!q->active);
 assert(!role_block_begin_status(q,10002));
 assert(role_block_complete(q,1,1)==1&&!q->active);
 puts("BLOCK_RING_PASS:341 independent cookies, out-of-order fences, depth backpressure, slot reuse, write/flush status fences, malformed/duplicate ownership retained");
 return 0;
}
