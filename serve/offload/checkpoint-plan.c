/* SPDX-License-Identifier: MIT */
#include "checkpoint-plan.h"
static int checkpoint_extent(mos_u64 address,mos_u64 bytes)
{return address&&bytes&&!(address&3)&&!(bytes&3)&&bytes<=~(mos_u64)0-address;}
static int checkpoint_overlap(mos_u64 a,mos_u64 n,mos_u64 b,mos_u64 m)
{return n&&m&&a<b+m&&b<a+n;}
static int checkpoint_pointer(const void *p,mos_u64 bytes)
{return p&&bytes<=~(mos_u64)0-(mos_u64)(unsigned long)p;}
/* Inputs are validated before the first call. No writable/global scratch. */
static struct mos_checkpoint_region checkpoint_region(const struct mos_checkpoint_shape *s,
 mos_u64 tokens,mos_u32 index)
{
 if(!index)return (struct mos_checkpoint_region){s->gdn,s->gdn_layer_bytes*s->gdn_layers,0,0,MOS_CHECKPOINT_GDN,0};
 if(index==1)return (struct mos_checkpoint_region){s->ple,s->ple_bytes,0,0,MOS_CHECKPOINT_PLE,0};
 mos_u32 layer=(index-2)/3,part=(index-2)%3;
 const struct mos_checkpoint_qsa *q=s->qsa+layer;mos_u64 row=(mos_u64)s->index_width*4;
 if(!part)return (struct mos_checkpoint_region){q->tail,(s->index_block-1)*row,0,0,MOS_CHECKPOINT_INDEX_TAIL,layer};
 if(part==1)return (struct mos_checkpoint_region){q->dead,row,0,q->pooled+(tokens/s->index_block)*row,MOS_CHECKPOINT_INDEX_DEAD,layer};
 return (struct mos_checkpoint_region){q->block_position,4,0,0,MOS_CHECKPOINT_INDEX_POSITION,layer};
}
__attribute__((used,retain,visibility("default")))
int mos_checkpoint_running_plan(const struct mos_checkpoint_shape *s,mos_u64 tokens,
 struct mos_checkpoint_region *regions,mos_u32 capacity,mos_u32 *count,mos_u64 *bytes)
{
 if(!s||!tokens||!s->gdn_layers||!s->gdn_layer_bytes||s->index_block<2||!s->index_width||
    s->qsa_layers>(~(mos_u32)0-2)/3||(!regions&&capacity)||
    !checkpoint_pointer(count,sizeof(*count))||!checkpoint_pointer(bytes,sizeof(*bytes)))return -22;
 if(s->gdn_layer_bytes>~(mos_u64)0/s->gdn_layers||
    (mos_u64)s->index_width*4>~(mos_u64)0/(s->index_block-1))return -22;
 mos_u64 qsabytes=(mos_u64)s->qsa_layers*sizeof(*s->qsa),row=(mos_u64)s->index_width*4;
 if(qsabytes&&!checkpoint_pointer(s->qsa,qsabytes))return -22;
 mos_u32 n=2+3*s->qsa_layers;
 for(mos_u32 q=0;q<s->qsa_layers;q++) {
  const struct mos_checkpoint_qsa *v=s->qsa+q;
  if(!v->pooled_rows||tokens>v->max_cells||tokens/s->index_block>=v->pooled_rows||
     row>~(mos_u64)0/v->pooled_rows||!checkpoint_extent(v->pooled,row*v->pooled_rows))return -22;
 }
 mos_u64 total=0;
 for(mos_u32 i=0;i<n;i++) {
  struct mos_checkpoint_region r=checkpoint_region(s,tokens,i);
  if(!checkpoint_extent(r.address,r.bytes)||r.bytes>~(mos_u64)0-total)return -22;
  if(r.mirror&&!checkpoint_extent(r.mirror,r.bytes))return -22;
  for(mos_u32 j=0;j<i;j++) {
   struct mos_checkpoint_region p=checkpoint_region(s,tokens,j);
   if(checkpoint_overlap(r.address,r.bytes,p.address,p.bytes)||
      checkpoint_overlap(r.mirror,r.mirror?r.bytes:0,p.address,p.bytes)||
      checkpoint_overlap(p.mirror,p.mirror?p.bytes:0,r.address,r.bytes)||
      checkpoint_overlap(r.mirror,r.mirror?r.bytes:0,p.mirror,p.mirror?p.bytes:0))return -22;
  }
  if(r.mirror&&checkpoint_overlap(r.address,r.bytes,r.mirror,r.bytes))return -22;
  total+=r.bytes;
 }
 if(regions&&capacity<n)return -28;
 mos_u64 outputs[3]={(mos_u64)(unsigned long)regions,(mos_u64)(unsigned long)count,(mos_u64)(unsigned long)bytes};
 mos_u64 sizes[3]={regions?(mos_u64)n*sizeof(*regions):0,sizeof(*count),sizeof(*bytes)};
 for(mos_u32 i=0;i<3;i++) {
  if(sizes[i]&&!checkpoint_pointer((const void *)(unsigned long)outputs[i],sizes[i]))return -22;
  if(checkpoint_overlap(outputs[i],sizes[i],(mos_u64)(unsigned long)s,sizeof(*s))||
     checkpoint_overlap(outputs[i],sizes[i],(mos_u64)(unsigned long)s->qsa,qsabytes))return -22;
  for(mos_u32 j=0;j<i;j++)if(checkpoint_overlap(outputs[i],sizes[i],outputs[j],sizes[j]))return -22;
 }
 if(regions)for(mos_u32 i=0;i<n;i++) {
  /* Total may exceed32bits, so retain the packed offset in64bits. */
  regions[i]=checkpoint_region(s,tokens,i);
  regions[i].offset=i?regions[i-1].offset+regions[i-1].bytes:0;
 }
 *count=n;*bytes=total;return 0;
}
