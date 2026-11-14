/* SPDX-License-Identifier: MIT */
#include "checkpoint-plan.h"
static int checkpoint_q8_extent(mos_u64 a,mos_u64 n)
{return a&&n&&!(a&3)&&!(n&3)&&a<(1ULL<<57)&&n<=(1ULL<<57)-a;}
static int checkpoint_q8_overlap(mos_u64 a,mos_u64 n,mos_u64 b,mos_u64 m)
{return n&&m&&a<b+m&&b<a+n;}
static int checkpoint_q8_pointer(const void *p,mos_u64 n,mos_u64 alignment)
{mos_u64 a=(mos_u64)(unsigned long)p;return a&&n&&!(a&(alignment-1))&&n<=~(mos_u64)0-a;}
__attribute__((used,retain,visibility("default")))
int mos_checkpoint_q8_plan(const struct mos_checkpoint_q8 *q,mos_u64 tokens,
 struct mos_checkpoint_region *regions,mos_u32 capacity,mos_u32 *count,mos_u64 *bytes)
{
 if(!q||!tokens||!q->page_size||!q->kv_heads||!q->head_dim||q->head_dim%64||
    !q->logical_pages||!q->physical_slots||(!regions&&capacity)||
    !checkpoint_q8_pointer(count,sizeof(*count),_Alignof(mos_u32))||
    !checkpoint_q8_pointer(bytes,sizeof(*bytes),_Alignof(mos_u64)))return -22;
 mos_u64 cells=(mos_u64)q->page_size*q->kv_heads;
 if(cells>~(mos_u64)0/q->head_dim)return -22;
 mos_u64 data=cells*q->head_dim,scale=data/32; /* 2B per64values */
 if(!data||!scale||(data&3)||(scale&3)||
    tokens>(mos_u64)q->logical_pages*q->page_size)return -22;
 mos_u64 pages=(tokens-1)/q->page_size+1;
 if(!checkpoint_q8_pointer(q->page_table,pages*sizeof(*q->page_table),_Alignof(int)))return -22;
 mos_u32 runs=0;
 for(mos_u32 i=0;i<pages;i++) {
  int slot=q->page_table[i];
  if(slot<0||(mos_u32)slot>=q->physical_slots)return -22;
  for(mos_u32 k=0;k<i;k++)if(q->page_table[k]==slot)return -22;
  if(!i||(mos_u64)q->page_table[i-1]+1!=(mos_u64)slot)runs++;
 }
 mos_u64 pool=0;
 if(q->pooled) {
  if(!q->index_width||q->index_block<2||!q->pooled_rows||
     tokens/q->index_block>q->pooled_rows)return -22;
  pool=(tokens/q->index_block)*(mos_u64)q->index_width*4;
  if(tokens/q->index_block&&pool/(tokens/q->index_block)/4!=q->index_width)return -22;
 }else if(q->index_width||q->index_block||q->pooled_rows)return -22;
 mos_u64 base[5]={q->key,q->value,q->key_scale,q->value_scale,q->pooled};
 mos_u64 page_bytes[4]={data,data,scale,scale},full[5];
 for(mos_u32 i=0;i<4;i++) {
  if(page_bytes[i]>~(mos_u64)0/q->physical_slots)return -22;
  full[i]=page_bytes[i]*q->physical_slots;
 }
 full[4]=(mos_u64)q->pooled_rows*q->index_width*4;
 if(q->pooled_rows&&full[4]/q->pooled_rows/4!=q->index_width)return -22;
 mos_u64 total=pool;
 for(mos_u32 i=0;i<5;i++) {
  if(full[i]&&!checkpoint_q8_extent(base[i],full[i]))return -22;
  for(mos_u32 k=0;k<i;k++)if(checkpoint_q8_overlap(base[i],full[i],base[k],full[k]))return -22;
  if(i<4) {
   if(page_bytes[i]>~(mos_u64)0/pages||total>~(mos_u64)0-page_bytes[i]*pages)return -22;
   total+=page_bytes[i]*pages;
  }
 }
 mos_u64 n=(mos_u64)runs*4+!!pool;
 if(n>~(mos_u32)0)return -22;
 if(regions&&capacity<n)return -28;
 mos_u64 output[3]={(mos_u64)(unsigned long)regions,(mos_u64)(unsigned long)count,(mos_u64)(unsigned long)bytes};
 mos_u64 sizes[3]={regions?n*sizeof(*regions):0,sizeof(*count),sizeof(*bytes)};
 mos_u64 alignment[3]={_Alignof(struct mos_checkpoint_region),_Alignof(mos_u32),_Alignof(mos_u64)};
 for(mos_u32 i=0;i<3;i++) {
  if(sizes[i]&&!checkpoint_q8_pointer((const void *)(unsigned long)output[i],sizes[i],alignment[i]))return -22;
  if(checkpoint_q8_overlap(output[i],sizes[i],(mos_u64)(unsigned long)q,sizeof(*q))||
     checkpoint_q8_overlap(output[i],sizes[i],(mos_u64)(unsigned long)q->page_table,pages*sizeof(*q->page_table)))return -22;
  for(mos_u32 k=0;k<i;k++)if(checkpoint_q8_overlap(output[i],sizes[i],output[k],sizes[k]))return -22;
 }
 if(regions) {
  mos_u64 offset=0;mos_u32 at=0;
  for(mos_u32 part=0;part<4;part++)for(mos_u32 first=0;first<pages;) {
   mos_u32 end=first+1;
   while(end<pages&&(mos_u64)q->page_table[end-1]+1==(mos_u64)q->page_table[end])end++;
   mos_u64 length=(end-first)*page_bytes[part];
   regions[at++]=(struct mos_checkpoint_region){base[part]+(mos_u64)q->page_table[first]*page_bytes[part],
    length,offset,0,MOS_CHECKPOINT_KEY+part,q->layer};
   offset+=length;first=end;
  }
  if(pool)regions[at++]=(struct mos_checkpoint_region){q->pooled,pool,offset,0,MOS_CHECKPOINT_INDEX_POOLED,q->layer};
 }
 *count=n;*bytes=total;return 0;
}
