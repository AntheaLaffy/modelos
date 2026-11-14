/* SPDX-License-Identifier: MIT */
/* Expert RAM bank sizing, replayed from the kernel368 activation that failed
 * with ROLE_FLASH_HTTP_LOAD_ERROR status=-28 while 1.1 GiB of RAM was free.
 * The banks and the layout's total are the guest's own recorded numbers. */
#include <assert.h>
#include <stdio.h>
#include "os/image/image.h"
#include "serve/offload/model.h"

static const mos_u64 granule=2ULL<<20;
int main(void) {
 /* ROLE_FLASH_RAM_BUDGET ... experts=24702899200 */
 const mos_u64 budget=24702899200;
 /* ROLE_FLASH_RAM_MAPPING bank=0..5 bytes=... */
 const mos_u64 recorded[]={10731126784ULL,4024434688ULL,3212836864ULL,
                           2680160256ULL,2147483648ULL,1912602624ULL};
 const unsigned banks=sizeof(recorded)/sizeof(*recorded);
 /* Every bank the guest asked for is granule aligned, and no bank may ask for
  * more than the layout still needs at that point: that is what wrapped. */
 mos_u64 remaining=budget;
 for(unsigned n=0;n<banks;n++) {
  mos_u64 bytes=mos_strata_expert_bank_bytes(remaining,recorded[n],granule);
  assert(bytes%granule==0);
  assert(bytes<=remaining);            /* the wrap in kernel368 was here */
  assert(bytes<=recorded[n]);          /* never more than one free region */
  remaining-=bytes;
 }
 /* The sixth bank is the one that used to overshoot: 1906856960 remained
  * against a 1912602624 largest region. Rounding up asked for all of it. */
 assert(mos_strata_expert_bank_bytes(1906856960ULL,1912602624ULL,granule)==1906311168ULL);
 /* A remaining smaller than one granule retires the loop instead of asking
  * for a full granule it does not have. */
 assert(mos_strata_expert_bank_bytes(granule-1,1ULL<<30,granule)==0);
 /* A free region smaller than the need is taken as a whole. */
 assert(mos_strata_expert_bank_bytes(8ULL<<20,3ULL<<20,granule)==3ULL<<20);
 printf("expert bank sizing: %u recorded banks, %llu bytes left of %llu\n",
        banks,(unsigned long long)remaining,(unsigned long long)budget);
 return 0;
}