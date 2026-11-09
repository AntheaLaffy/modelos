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
RELOC_API int mos_program_prepend(struct mos_strata_graph_submission *s,mos_u64 va,
 void *backing,mos_u64 bytes,const void *prefix,mos_u32 words)
{
 mos_u64 added=(mos_u64)words*4;
 if(!s||!backing||(!prefix&&words)||((va|(unsigned long)backing|s->push)&3)||
    bytes>~(mos_u64)0-va||bytes>~0UL-(unsigned long)backing||
    s->push<va||s->push-va>bytes||added>s->push-va||
    (mos_u64)s->words*4>bytes-(s->push-va)||words>~(mos_u32)0-s->words||
    added>~0UL-(unsigned long)prefix)return -22;
 if(!words)return 0;
 void *to=(unsigned char *)backing+(s->push-va-added);
 if(!reloc_disjoint(s,sizeof(*s),to,added))return -22;
 memmove(to,prefix,added);s->push-=added;s->words+=words;return 0;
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
static mos_u32 counter_index(const struct mos_strata_counter_binding *b,mos_u32 count,mos_u64 va)
{
 mos_u32 lo=0,hi=count;while(lo<hi){mos_u32 mid=lo+(hi-lo)/2;if(b[mid].source<va)lo=mid+1;else hi=mid;}
 return lo<count&&b[lo].source==va?lo:count;
}
static mos_u32 counter_control(const mos_u32 *q,unsigned k)
{return q[9+k/2]>>(k%2*16);}
static mos_u32 counter_span(mos_u32 control)
{unsigned mode=(control>>1)&3;return mode==0?16:mode==1?4:mode==2?8:0;}
static mos_u64 counter_address(const mos_u32 *q,unsigned k)
{static const unsigned low[]={15,24,28};return q[low[k]]|((mos_u64)(q[low[k]+1]&0x1ffffffU)<<32);}
static int counter_sources(const struct mos_strata_frame_source *s,const struct mos_strata_counter_binding *b,mos_u32 count)
{
 if(!b||((unsigned long)b&7)||!count)return -22;
 for(mos_u32 n=0;n<count;n++) {
  if(b[n].reserved||(b[n].bytes!=4&&b[n].bytes!=8&&b[n].bytes!=16)||!b[n].source||!b[n].target||
     (b[n].source&3)||(b[n].target&(b[n].bytes-1))||b[n].source>(1ULL<<57)-b[n].bytes||
     b[n].target>(1ULL<<57)-b[n].bytes||(n&&b[n-1].source+b[n-1].bytes>b[n].source))return -22;
  for(mos_u32 k=0;k<n;k++)if(b[n].target<b[k].target+b[k].bytes&&b[k].target<b[n].target+b[n].bytes)return -22;
 }
 for(mos_u32 n=0;n<s->qmd_count;n++)for(unsigned k=0;k<3;k++) {
  mos_u32 control=counter_control(s->qmds[n].words,k);if(!(control&1))continue;
  mos_u32 bytes=counter_span(control),index=counter_index(b,count,counter_address(s->qmds[n].words,k));
  if(!bytes||index==count||b[index].bytes<bytes||(b[index].target&(bytes-1)))return -22;
 }
 return 0;
}
static void counter_qmd(void *output,const struct mos_strata_counter_binding *b,mos_u32 count)
{
 static const unsigned low[]={15,24,28};unsigned char *q=output;
 for(unsigned k=0;k<3;k++) {
  mos_u32 control=reloc_read32(q+(9+k/2)*4)>>(k%2*16);if(!(control&1))continue;
  mos_u32 high=reloc_read32(q+(low[k]+1)*4);
  mos_u64 old=reloc_read32(q+low[k]*4)|((mos_u64)(high&0x1ffffffU)<<32);
  mos_u32 index=counter_index(b,count,old);
  reloc_write32(q+low[k]*4,b[index].target);
  reloc_write32(q+(low[k]+1)*4,(high&~0x1ffffffU)|(b[index].target>>32));
 }
}
static int reloc_push(const struct mos_strata_qmd_source *s,mos_u32 count,mos_u64 va,
 const unsigned char *input,mos_u32 bytes,unsigned char *output,
 const struct mos_strata_counter_binding *bindings,mos_u32 binding_count)
{
 mos_u32 inline_hi=0,inline_lo=0,line=0,lines=0,dma=0,known=0,hi_at=0,lo_at=0,copied=0;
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
    if(binding_count)counter_qmd(output+at+12,bindings,binding_count);
   }
  }else for(mos_u32 n=0;n<words;n++){
   mos_u32 m=method+4*(op==1?n:op==5?(n?1:0):0);
   if(sub==1&&m>=0x318&&m<=0x49c)return -22;
   if(binding_count&&sub==1) {
    mos_u32 value=reloc_read32(input+at+4+n*4),position=at+4+n*4;
    if(m==0x180){line=value;known|=1;copied=0;}
    if(m==0x184){lines=value;known|=2;}
    if(m==0x188){inline_hi=value;hi_at=position;known|=4;copied=0;}
    if(m==0x18c){inline_lo=value;lo_at=position;known|=8;copied=0;}
    if(m==0x1b0){dma=value;known|=16;}
    if(m==0x1b4) {
     mos_u64 old=((mos_u64)(inline_hi&0x1ffffffU)<<32)|inline_lo;
     mos_u32 index=counter_index(bindings,binding_count,old);
     if(index!=binding_count) {
      if(known!=31||(inline_hi&~0x1ffffffU)||lines!=1||!line||(line&3)||line>bindings[index].bytes||
         copied>=line||!(dma&1)||(dma&2)||((dma>>4)&3)>1||((dma>>8)&3))return -22;
      if(output){reloc_write32(output+hi_at,bindings[index].target>>32);reloc_write32(output+lo_at,bindings[index].target);}
      copied+=4;
     }
    }
   }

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
 rc=reloc_push(s,count,va,input,bytes,0,0,0);if(rc)return rc;
 memcpy(output,input,bytes);return reloc_push(s,count,va,input,bytes,output,0,0);
}

/* The source's final compute REPORT_SEMAPHORE writes four words, including a
 * timestamp. Rebind only that explicit native Op completion to a caller-owned
 * 16-byte coherent extent. Do not confuse it with QMD/model completion words.
 * Preserve FLUSH_DISABLE (bit2): source work publications may release their
 * FIFO tail before the model graph finishes. graph_poll separately joins all
 * independent MODEL fences and CPU windows; this tail is never a retirement
 * fence for their operands. Framing/QMD admission is by graph_push. */
static int graph_tail_source(const void *input,mos_u32 bytes,mos_u64 source,
 mos_u32 value,mos_u64 target)
{
 if(!input||bytes<20||(bytes&3)||!source||(source&15)||source>=1ULL<<57||
    !target||(target&15)||target>=(1ULL<<57)-15)return -22;
 const unsigned char *tail=(const unsigned char *)input+bytes-20;
 mos_u32 hi=reloc_read32(tail+4),lo=reloc_read32(tail+8),flags=reloc_read32(tail+16);
 if(reloc_read32(tail)!=0x200426c0U || (hi&~0x1ffffffU) ||
    (((mos_u64)hi<<32)|lo)!=source || reloc_read32(tail+12)!=value ||
    (flags&~4U))return -22;
 return 0;
}
RELOC_API int mos_strata_graph_tail(const void *input,mos_u32 bytes,
 mos_u64 source,mos_u32 value,mos_u64 target,void *output,mos_u64 capacity)
{
 if(capacity<bytes)return -28;
 if(!reloc_disjoint(input,bytes,output,bytes))return -22;
 int rc=graph_tail_source(input,bytes,source,value,target);if(rc)return rc;
 memcpy(output,input,bytes);
 unsigned char *to=(unsigned char *)output+bytes-20;
 reloc_write32(to+4,target>>32);reloc_write32(to+8,target);
 return 0;
}
static int frame_gpu_range(mos_u64 va,mos_u64 bytes,mos_u64 alignment)
{return va&&bytes&&!(va&(alignment-1))&&va<1ULL<<40&&bytes<=(1ULL<<40)-va;}
static int frame_gpu_disjoint(mos_u64 a,mos_u64 an,mos_u64 b,mos_u64 bn)
{return a+an<=b||b+bn<=a;}
static int frame_prepare_bound(const struct mos_strata_frame_source *s,
 const struct mos_strata_frame_target *t,const struct mos_strata_counter_binding *bindings,mos_u32 binding_count)
{
 if(!s||!t||!s->count||!s->publications||!t->channel||!t->submissions||t->capacity<s->count)return -22;
 int rc=reloc_sources(s->qmds,s->qmd_count,t->qmd_va);if(rc)return rc;
 if(binding_count){rc=counter_sources(s,bindings,binding_count);if(rc)return rc;}
 mos_u64 qb=(mos_u64)s->qmd_count*512,rb=(mos_u64)s->count*16,cb=0;
 for(mos_u32 n=0;n<s->count;n++) {
  const struct mos_strata_push_source *p=&s->publications[n];
  if(!p->push||p->bytes<20||(p->bytes&3)||p->bytes/4>=1U<<21)return -22;
  cb+=p->bytes;
 }
 if(qb>t->qmd_bytes||cb>t->command_bytes||rb>t->release_bytes)return -28;
 if(!frame_gpu_range(t->qmd_va,qb,256)||!frame_gpu_range(t->command_va,cb,4)||
    !frame_gpu_range(t->release_va,rb,16)||!frame_gpu_disjoint(t->qmd_va,qb,t->command_va,cb)||
    !frame_gpu_disjoint(t->qmd_va,qb,t->release_va,rb)||!frame_gpu_disjoint(t->command_va,cb,t->release_va,rb)||
    ((unsigned long)t->qmds&7)||((unsigned long)t->commands&3)||((unsigned long)t->releases&15)||
    ((unsigned long)t->submissions&7))return -22;
 const void *outputs[]={t->qmds,t->commands,t->releases,t->submissions};
 mos_u64 lengths[]={qb,cb,rb,(mos_u64)s->count*sizeof(*t->submissions)};
 for(mos_u32 n=0;n<binding_count;n++)if(!frame_gpu_disjoint(bindings[n].target,bindings[n].bytes,t->qmd_va,qb)||
    !frame_gpu_disjoint(bindings[n].target,bindings[n].bytes,t->command_va,cb)||
    !frame_gpu_disjoint(bindings[n].target,bindings[n].bytes,t->release_va,rb))return -22;
 for(unsigned a=0;a<4;a++) {
  if(binding_count&&!reloc_disjoint(bindings,(mos_u64)binding_count*sizeof(*bindings),outputs[a],lengths[a]))return -22;
  for(unsigned b=0;b<a;b++)if(!reloc_disjoint(outputs[a],lengths[a],outputs[b],lengths[b]))return -22;
  if(!reloc_disjoint(s,sizeof(*s),outputs[a],lengths[a])||
     !reloc_disjoint(t,sizeof(*t),outputs[a],lengths[a])||
     !reloc_disjoint(s->qmds,(mos_u64)s->qmd_count*sizeof(*s->qmds),outputs[a],lengths[a])||
     !reloc_disjoint(s->publications,(mos_u64)s->count*sizeof(*s->publications),outputs[a],lengths[a]))return -22;
  for(mos_u32 n=0;n<s->count;n++)if(!reloc_disjoint(s->publications[n].push,s->publications[n].bytes,outputs[a],lengths[a]))return -22;
 }
 for(mos_u32 n=0;n<s->count;n++) {
  const struct mos_strata_push_source *p=&s->publications[n];
  rc=reloc_push(s->qmds,s->qmd_count,t->qmd_va,p->push,p->bytes,0,bindings,binding_count);if(rc)return rc;
  rc=graph_tail_source(p->push,p->bytes,p->completion,p->value,t->release_va+(mos_u64)n*16);if(rc)return rc;
 }
 /* Every operation below has been validated, so no partial output escapes. */
 memset(t->qmds,0,qb);memset(t->releases,0,rb);cb=0;
 for(mos_u32 n=0;n<s->qmd_count;n++){
  void *out=(unsigned char *)t->qmds+(mos_u64)n*512;reloc_qmd(s->qmds,s->qmd_count,t->qmd_va,n,out);
  if(binding_count)counter_qmd(out,bindings,binding_count);
 }
 for(mos_u32 n=0;n<s->count;n++) {
  const struct mos_strata_push_source *p=&s->publications[n];
  unsigned char *out=(unsigned char *)t->commands+cb;
  memcpy(out,p->push,p->bytes);reloc_push(s->qmds,s->qmd_count,t->qmd_va,p->push,p->bytes,out,bindings,binding_count);
  reloc_write32(out+p->bytes-16,(t->release_va+(mos_u64)n*16)>>32);
  reloc_write32(out+p->bytes-12,t->release_va+(mos_u64)n*16);
  t->submissions[n]=(struct mos_strata_graph_submission){.channel=t->channel,
   .push=t->command_va+cb,.words=p->bytes/4,.release=(mos_u32 *)((unsigned char *)t->releases+(mos_u64)n*16),.value=p->value,.work=1};
  cb+=p->bytes;
 }
 return 0;
}

RELOC_API int mos_strata_frame_prepare(const struct mos_strata_frame_source *s,const struct mos_strata_frame_target *t)
{return frame_prepare_bound(s,t,0,0);}
RELOC_API int mos_strata_frame_prepare_counters(const struct mos_strata_frame_source *s,const struct mos_strata_frame_target *t,
 const struct mos_strata_counter_binding *bindings,mos_u32 count)
{if(!count)return -22;return frame_prepare_bound(s,t,bindings,count);}

#undef RELOC_API
