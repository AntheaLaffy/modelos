/* SPDX-License-Identifier: MIT */
/* Typed QMDv5 control references only. Programs, constants, release counters
 * and opaque kernel parameters keep their admitted Image bindings. */
#include "graph.h"
#include <string.h>
#define RELOC_API __attribute__((used,retain,visibility("default")))
static mos_u32 reloc_read32(const void *p)
{const unsigned char *b=p;return b[0]|((mos_u32)b[1]<<8)|((mos_u32)b[2]<<16)|((mos_u32)b[3]<<24);}
static void reloc_write32(void *p,mos_u32 value)
{unsigned char *b=p;for(unsigned n=0;n<4;n++)b[n]=value>>(n*8);}
static int reloc_disjoint(const void *a,mos_u64 an,const void *b,mos_u64 bn)
{
 mos_u64 x=(unsigned long)a,y=(unsigned long)b;
 return a&&b&&an&&bn&&an<=~0UL-x&&bn<=~0UL-y&&(x+an<=y||y+bn<=x);
}
static mos_u32 reloc_index(const struct mos_strata_qmd_source *s,mos_u32 count,mos_u64 address)
{
 mos_u32 lo=0,hi=count;
 while(lo<hi){mos_u32 mid=lo+(hi-lo)/2;if(s[mid].address<address)lo=mid+1;else hi=mid;}
 return lo<count&&s[lo].address==address?lo:count;
}
static int reloc_sources(const struct mos_strata_qmd_source *s,mos_u32 count,mos_u64 va)
{
 if(!s||((unsigned long)s&7)||!count||!va||(va&255)||va>=1ULL<<40||
    count>((1ULL<<40)-va)/512)return -22;
 for(mos_u32 n=0;n<count;n++){
  if(!s[n].address||(s[n].address&255)||(n&&s[n-1].address>=s[n].address)||
     ((s[n].words[14]>>20)&15)!=5)return -22;
  for(unsigned k=0;k<2;k++)if(s[n].words[10]&(1U<<(16+k*8)))
   if(reloc_index(s,count,(mos_u64)s[n].words[12+k]<<8)==count)return -22;
 }
 return 0;
}
static void reloc_qmd(const struct mos_strata_qmd_source *s,mos_u32 count,mos_u64 va,
 mos_u32 index,void *output)
{
 memcpy(output,s[index].words,384);
 for(unsigned k=0;k<2;k++)if(s[index].words[10]&(1U<<(16+k*8))){
  mos_u32 to=reloc_index(s,count,(mos_u64)s[index].words[12+k]<<8);
  reloc_write32((unsigned char *)output+48+k*4,(va+(mos_u64)to*512)>>8);
 }
}
RELOC_API int mos_strata_graph_qmds(const struct mos_strata_qmd_source *s,mos_u32 count,
 mos_u64 va,void *output,mos_u64 capacity)
{
 int rc=reloc_sources(s,count,va);if(rc)return rc;
 mos_u64 bytes=(mos_u64)count*512;
 if(capacity<bytes)return -28;
 if(!reloc_disjoint(s,(mos_u64)count*sizeof(*s),output,bytes))return -22;
 memset(output,0,bytes);
 for(mos_u32 n=0;n<count;n++)reloc_qmd(s,count,va,n,(unsigned char *)output+(mos_u64)n*512);
 return 0;
}
static int reloc_push(const struct mos_strata_qmd_source *s,mos_u32 count,mos_u64 va,
 const unsigned char *input,mos_u32 bytes,unsigned char *output)
{
 for(mos_u32 at=0;at<bytes;){
  mos_u32 header=reloc_read32(input+at),op=header>>29;
  mos_u32 sub=(header>>13)&7,method=(header&0x1fff)*4,words=(header>>16)&0x1fff;
  if(!header){at+=4;continue;}
  if(op==4){
   if(sub==1&&method==0x2b4){
    mos_u32 index=reloc_index(s,count,(mos_u64)words<<8);if(index==count)return -22;
    mos_u64 target=(va+(mos_u64)index*512)>>8;if(target>0x1fff)return -22;
    if(output)reloc_write32(output+at,(header&~(0x1fffU<<16))|((mos_u32)target<<16));
   }
   if(sub==1&&method>=0x318&&method<=0x49c)return -22;
   at+=4;continue;
  }
  if((op!=1&&op!=3&&op!=5)||!words||words>(bytes-at-4)/4)return -22;
  if(header==0x206220c6){
   mos_u64 old=(((mos_u64)reloc_read32(input+at+4)&0x1ff)<<32)|reloc_read32(input+at+8);
   mos_u32 index=reloc_index(s,count,old<<8);if(index==count)return -22;
   if(memcmp(input+at+12,s[index].words,384))return -22;
   if(output){
    mos_u64 target=va+(mos_u64)index*512;
    reloc_write32(output+at+4,(reloc_read32(input+at+4)&~0x1ffU)|(target>>40));
    reloc_write32(output+at+8,target>>8);
    reloc_qmd(s,count,va,index,output+at+12);
   }
  }else for(mos_u32 n=0;n<words;n++){
   mos_u32 m=method+4*(op==1?n:op==5?(n?1:0):0);
   if(sub==1&&m>=0x318&&m<=0x49c)return -22;
   if(sub==1&&m==0x2b4){
    mos_u32 index=reloc_index(s,count,(mos_u64)reloc_read32(input+at+4+n*4)<<8);
    if(index==count)return -22;
    if(output)reloc_write32(output+at+4+n*4,(va+(mos_u64)index*512)>>8);
   }
  }
  at+=4+words*4;
 }
 return 0;
}
RELOC_API int mos_strata_graph_push(const struct mos_strata_qmd_source *s,mos_u32 count,
 mos_u64 va,const void *input,mos_u32 bytes,void *output,mos_u64 capacity)
{
 int rc=reloc_sources(s,count,va);if(rc)return rc;
 if(!input||!bytes||(bytes&3))return -22;
 if(capacity<bytes)return -28;
 if(!reloc_disjoint(input,bytes,output,bytes)||
    !reloc_disjoint(s,(mos_u64)count*sizeof(*s),output,bytes))return -22;
 rc=reloc_push(s,count,va,input,bytes,0);if(rc)return rc;
 memcpy(output,input,bytes);return reloc_push(s,count,va,input,bytes,output);
}

/* The source's final compute REPORT_SEMAPHORE writes four words, including a
 * timestamp. Rebind only that explicit native Op completion to a caller-owned
 * 16-byte coherent extent. Do not confuse it with QMD/model completion words.
 * Preserve FLUSH_DISABLE (bit2): source work publications may release their
 * FIFO tail before the model graph finishes. graph_poll separately joins all
 * independent MODEL fences and CPU windows; this tail is never a retirement
 * fence for their operands. Framing/QMD admission is by graph_push. */
RELOC_API int mos_strata_graph_tail(const void *input,mos_u32 bytes,
 mos_u64 source,mos_u32 value,mos_u64 target,void *output,mos_u64 capacity)
{
 if(!input||bytes<20||(bytes&3)||!source||(source&15)||source>=1ULL<<57||
    !target||(target&15)||target>=(1ULL<<57)-15)return -22;
 if(capacity<bytes)return -28;
 if(!reloc_disjoint(input,bytes,output,bytes))return -22;
 const unsigned char *tail=(const unsigned char *)input+bytes-20;
 mos_u32 hi=reloc_read32(tail+4),lo=reloc_read32(tail+8),flags=reloc_read32(tail+16);
 if(reloc_read32(tail)!=0x200426c0U || (hi&~0x1ffffffU) ||
    (((mos_u64)hi<<32)|lo)!=source || reloc_read32(tail+12)!=value ||
    (flags&~4U))return -22;
 memcpy(output,input,bytes);
 unsigned char *to=(unsigned char *)output+bytes-20;
 reloc_write32(to+4,target>>32);reloc_write32(to+8,target);
 return 0;
}

#undef RELOC_API
