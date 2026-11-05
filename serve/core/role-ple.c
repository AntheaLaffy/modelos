/* SPDX-License-Identifier: MIT */
/* M5 component adapter. Arithmetic is Strata's linked IQ4_NL decoder. */
#include <linux/types.h>
#include <linux/string.h>
#include "strata-ple.h"
struct ple_header {
 char magic[8];
 u32 rows,raw_bytes,decoded_bytes,raw_crc,decoded_crc,raw_offset,expected_offset;
};
static float output[2560] __attribute__((aligned(64)));
static const struct ple_header *payload;
static u64 payload_bytes;
static u32 crc32(const void *p,u64 n)
{
 const u8 *s=p;u32 crc=~0U;unsigned i;
 while(n--){crc^=*s++;for(i=0;i<8;i++)crc=(crc>>1)^(0xedb88320U&-(crc&1));}
 return ~crc;
}
static int admitted(const struct ple_header *h,u64 bytes)
{
 return bytes>=sizeof(*h)&&!memcmp(h->magic,"MOSPLE1",8)&&h->rows==16&&
  h->raw_bytes==16*90&&h->decoded_bytes==sizeof(output)&&
  h->raw_offset>=sizeof(*h)&&h->raw_offset<=bytes&&h->raw_bytes<=bytes-h->raw_offset&&
  h->expected_offset>=h->raw_offset+h->raw_bytes&&h->expected_offset<=bytes&&
  h->decoded_bytes<=bytes-h->expected_offset;
}
u64 mos_core_role_ple_bind(const void *p,u64 bytes)
{
 /* Only records addresses; the disk Step has not read this buffer yet. */
 payload=p;payload_bytes=bytes;return (u64)p;
}
int mos_core_role_cpu_kernel(u64 kernel,u64 args,u32 first,u32 count)
{
 const struct ple_header *h=(const void *)args;u32 i;
 if(kernel!=1||h!=payload||!admitted(h,payload_bytes)||first>h->rows||count>h->rows-first)return -22;
 const u8 *raw=(const u8 *)h+h->raw_offset;
 if(crc32(raw,h->raw_bytes)!=h->raw_crc)return -5;
 /* Existing production format decoder, one fixed Image row range. */
 for(i=first;i<first+count;i++)mos_strata_ple_decode_iq4(raw+i*90,output+i*160);
 return 0;
}
int mos_core_role_ple_check(void)
{
 const struct ple_header *h=payload;
 if(!h||!admitted(h,payload_bytes)||crc32(output,sizeof(output))!=h->decoded_crc||
    memcmp(output,(const u8 *)h+h->expected_offset,sizeof(output)))return -5;
 return 0;
}
