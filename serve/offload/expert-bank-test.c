/* SPDX-License-Identifier: MIT */
/* Actual member packer: physical padding never consumes logical Expert bytes. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/offload/expert-set.h"
#define EXPERT_SET_API
#include "expert-pack-body.inc"
int main(void) {
 const u64 granule=2ULL<<20;
 struct mos_strata_expert_format formats[2]={{.blob_bytes=3*granule/2+4096},{.blob_bytes=5*granule/2+8192}};
 struct mos_expert_layer layers[2]={{.format=formats,.experts=3,.ram_slots=3},{.format=formats+1,.experts=2,.ram_slots=2}};
 struct mos_expert_set set={.layers=layers,.layer_count=2};struct mos_expert_cursor cursor={0};
 const u64 logical=3*formats[0].blob_bytes+2*formats[1].blob_bytes;
 u64 remaining=logical,physical=0,consumed=0;u32 banks=0;
 while(remaining) {
  u64 bytes=mos_mem_bank_bytes(remaining,4*granule,granule);
  assert(bytes&&bytes<=4*granule&&bytes%granule==0);
  struct mos_expert_backing bank={.bytes=bytes};
  u64 used=mos_expert_set_pack(&set,&cursor,&bank,0);
  assert(used&&used<=remaining&&used<=bytes);remaining-=used;consumed+=used;physical+=bytes;
  assert(++banks<10);
 }
 assert(cursor.layer==2&&cursor.view==5&&consumed==logical&&physical>logical);
 /* kernel372's failure: a valid final Expert larger than a 2MiB floor bank.
  * Prove the old rounding fails through the REAL packer, not an invented
  * subtraction of allocated bank sizes. */
 cursor=(struct mos_expert_cursor){.layer=1,.slot=1,.view=4};
 remaining=formats[1].blob_bytes;
 struct mos_expert_backing truncated={.bytes=(remaining/granule)*granule};
 struct mos_expert_cursor old=cursor;
 assert(!mos_expert_set_pack(&set,&old,&truncated,0)&&old.slot==1);
 struct mos_expert_backing final={.bytes=mos_mem_bank_bytes(remaining,597688320,granule)};
 assert(final.bytes>=remaining&&mos_expert_set_pack(&set,&cursor,&final,0)==remaining&&cursor.layer==2);
 assert(mos_mem_bank_bytes(granule-1,1ULL<<30,granule)==granule);
 assert(mos_mem_bank_bytes(8ULL<<20,3ULL<<20,granule)==granule);
 assert(!mos_mem_bank_bytes(1,0,granule)&&!mos_mem_bank_bytes(0,granule,granule));
 assert(!mos_mem_bank_bytes(1,granule,0)&&!mos_mem_bank_bytes(1,granule,3));
 assert(mos_mem_bank_bytes(UINT64_MAX,1ULL<<30,granule)==1ULL<<30);
/* kernel372: the layout is fully backed but `ram_remaining` keeps a residue
 * that is a whole granule and still smaller than one member, so the next bank
 * packs nothing. That is completion, not -ENOSPC: every slot is placed, and
 * treating it as a deficit failed an activation with all 24.7 GB of Expert
 * RAM already mapped. The cursor is what distinguishes the two. */
 {
  struct mos_expert_cursor done={0};struct mos_expert_entry entries[8];
  struct mos_expert_backing whole={.bytes=logical};
  assert(mos_expert_set_pack(&set,&done,&whole,entries)==logical);
  assert(done.layer==2&&done.view==5);
  struct mos_expert_backing residue={.bytes=granule};struct mos_expert_cursor again=done;
  assert(!mos_expert_set_pack(&set,&again,&residue,0)&&again.layer==2);
 }
 printf("actual Expert pack: %u physical banks, %llu logical bytes, %llu padding bytes; final complete member retained\n",banks,(unsigned long long)logical,(unsigned long long)(physical-logical));
 return 0;
}
