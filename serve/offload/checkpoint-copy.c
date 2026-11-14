/* SPDX-License-Identifier: MIT */
#include "checkpoint-copy.h"
#include "../hw/copy-engine-batch.h"
static int checkpoint_copy_extent(mos_u64 a,mos_u64 n,mos_u64 end)
{return a&&n&&!(a&3)&&!(n&3)&&a<end&&n<=end-a;}
static int checkpoint_copy_overlap(mos_u64 a,mos_u64 n,mos_u64 b,mos_u64 m)
{return n&&m&&a<b+m&&b<a+n;}
static int checkpoint_copy_cpu(const void *p,mos_u64 n,mos_u64 alignment)
{mos_u64 a=(mos_u64)(unsigned long)p;return a&&n&&!(a&(alignment-1))&&n<=~(mos_u64)0-a;}
static int checkpoint_copy_post(struct mos_checkpoint_copy *j)
{
 int rc=mos_native_post(j->channel,j->io.push,j->words,j->io.release_cpu,j->io.value,&j->ticket);
 if(j->ticket) {
  j->phase=MOS_CHECKPOINT_COPY_POLL;
  if(rc)j->error=rc;
  return rc;
 }
 if(rc==-EBUSY||rc==-EAGAIN)return 0;
 if(!rc) {j->error=-EIO;j->phase=MOS_CHECKPOINT_COPY_UNKNOWN;return j->error;}
 j->error=rc;j->phase=MOS_CHECKPOINT_COPY_DONE;return rc;
}
__attribute__((used,retain,visibility("default")))
int mos_checkpoint_copy_start(struct mos_checkpoint_copy *j,
 struct mos_native_channel *channel,const struct mos_checkpoint_region *regions,mos_u32 count,
 mos_u64 snapshot,mos_u64 snapshot_bytes,enum mos_checkpoint_direction direction,
 const struct mos_checkpoint_copy_io *io)
{
 if(!j||!channel||!regions||!count||!io||
    (direction!=MOS_CHECKPOINT_SAVE&&direction!=MOS_CHECKPOINT_RESTORE))return -EINVAL;
 if(j->ticket||j->phase==MOS_CHECKPOINT_COPY_POST||j->phase==MOS_CHECKPOINT_COPY_POLL||
    j->phase==MOS_CHECKPOINT_COPY_UNKNOWN)return -EBUSY;
 if(!checkpoint_copy_cpu(regions,(mos_u64)count*sizeof(*regions),_Alignof(struct mos_checkpoint_region)))return -EINVAL;
 mos_u64 total=0,transferred=0,n=0;
 for(mos_u32 i=0;i<count;i++) {
  const struct mos_checkpoint_region *r=regions+i;
  if(r->offset!=total||!checkpoint_copy_extent(r->address,r->bytes,1ULL<<57)||
     r->bytes>~(mos_u64)0-total||
     (r->mirror&&!checkpoint_copy_extent(r->mirror,r->bytes,1ULL<<57)))return -EINVAL;
  /* Every running destination and restore-only mirror must be independent.
   * Saves validate the same plan so a malformed future restore isn't stored. */
  for(mos_u32 k=0;k<=i;k++) {
   const struct mos_checkpoint_region *p=regions+k;
   if((k<i&&checkpoint_copy_overlap(r->address,r->bytes,p->address,p->bytes))||
      checkpoint_copy_overlap(r->mirror,r->mirror?r->bytes:0,p->address,p->bytes)||
      (k<i&&checkpoint_copy_overlap(r->address,r->bytes,p->mirror,p->mirror?p->bytes:0))||
      (k<i&&checkpoint_copy_overlap(r->mirror,r->mirror?r->bytes:0,p->mirror,p->mirror?p->bytes:0)))return -EINVAL;
  }
  mos_u64 parts=(r->bytes-1)/(1ULL<<30)+1,mult=1+(direction==MOS_CHECKPOINT_RESTORE&&r->mirror);
  if(parts>~(mos_u64)0/mult||n>~(mos_u64)0-parts*mult||
     r->bytes>~(mos_u64)0/mult||transferred>~(mos_u64)0-r->bytes*mult)return -EINVAL;
  n+=parts*mult;transferred+=r->bytes*mult;total+=r->bytes;
 }
 if(snapshot_bytes<total||!checkpoint_copy_extent(snapshot,total,1ULL<<57)||
    n>((1U<<21)-7)/11)return -EINVAL;
 mos_u64 words=n*11+6,command_bytes=words*4;
 if(n>io->copy_capacity||words>io->command_capacity)return -ENOSPC;
 if(!checkpoint_copy_extent(io->push,command_bytes,1ULL<<40)||
    !checkpoint_copy_extent(io->release,4,1ULL<<57)||
    checkpoint_copy_overlap(io->push,command_bytes,io->release,4))return -EINVAL;
 mos_u64 output[4]={(mos_u64)(unsigned long)j,(mos_u64)(unsigned long)io->copies,
  (mos_u64)(unsigned long)io->commands,(mos_u64)(unsigned long)io->release_cpu};
 mos_u64 sizes[4]={sizeof(*j),n*sizeof(*io->copies),command_bytes,4};
 mos_u64 alignments[4]={_Alignof(struct mos_checkpoint_copy),_Alignof(struct mos_native_dma),4,4};
 for(mos_u32 i=0;i<4;i++) {
  if(!checkpoint_copy_cpu((const void *)(unsigned long)output[i],sizes[i],alignments[i])||
     checkpoint_copy_overlap(output[i],sizes[i],(mos_u64)(unsigned long)io,sizeof(*io))||
     checkpoint_copy_overlap(output[i],sizes[i],(mos_u64)(unsigned long)regions,(mos_u64)count*sizeof(*regions))||
     checkpoint_copy_overlap(output[i],sizes[i],(mos_u64)(unsigned long)channel,sizeof(*channel)))return -EINVAL;
  for(mos_u32 k=0;k<i;k++)if(checkpoint_copy_overlap(output[i],sizes[i],output[k],sizes[k]))return -EINVAL;
 }
 /* Protect the full command/release and packed backing from every transfer,
  * including mirrors and later chunks. CPU/GPU physical aliases are owned
  * separately by the caller's ObjectMemory/MMU leases. */
 if(checkpoint_copy_overlap(snapshot,total,io->push,command_bytes)||
    checkpoint_copy_overlap(snapshot,total,io->release,4))return -EINVAL;
 for(mos_u32 i=0;i<count;i++)for(mos_u32 mirror=0;mirror<2;mirror++) {
  const struct mos_checkpoint_region *r=regions+i;
  mos_u64 a=mirror?r->mirror:r->address;if(!a)continue;
  if(checkpoint_copy_overlap(a,r->bytes,snapshot,total)||
     checkpoint_copy_overlap(a,r->bytes,io->push,command_bytes)||
     checkpoint_copy_overlap(a,r->bytes,io->release,4))return -EINVAL;
 }
 mos_u64 at=0;
 for(mos_u32 i=0;i<count;i++) {
  const struct mos_checkpoint_region *r=regions+i;
  for(mos_u32 mirror=0;mirror<1U+(direction==MOS_CHECKPOINT_RESTORE&&r->mirror);mirror++)
   for(mos_u64 offset=0;offset<r->bytes;) {
    mos_u32 bytes=r->bytes-offset>(1ULL<<30)?1U<<30:(mos_u32)(r->bytes-offset);
    mos_u64 live=(mirror?r->mirror:r->address)+offset,packed=snapshot+r->offset+offset;
    io->copies[at++]=(struct mos_native_dma){direction==MOS_CHECKPOINT_SAVE?live:packed,
     direction==MOS_CHECKPOINT_SAVE?packed:live,io->release,bytes,io->value};offset+=bytes;
   }
 }
 size_t written=0;
 int rc=mos_ce_dma_batch_pushbuffer(io->copies,n,io->commands,words,&written);
 if(rc)return rc;
 *j=(struct mos_checkpoint_copy){.channel=channel,.io=*io,.payload_bytes=total,
  .transfer_bytes=transferred,.copies=n,.words=written,.phase=MOS_CHECKPOINT_COPY_POST};
 return checkpoint_copy_post(j);
}
__attribute__((used,retain,visibility("default")))
int mos_checkpoint_copy_poll(struct mos_checkpoint_copy *j)
{
 if(!j||!j->channel||j->phase==MOS_CHECKPOINT_COPY_EMPTY)return -EINVAL;
 if(j->phase==MOS_CHECKPOINT_COPY_UNKNOWN)return j->error;
 if(j->phase==MOS_CHECKPOINT_COPY_DONE)return j->error?j->error:1;
 if(j->phase==MOS_CHECKPOINT_COPY_POST) {
  if(j->cancel){j->phase=MOS_CHECKPOINT_COPY_DONE;j->error=-ECANCELED;return j->error;}
  return checkpoint_copy_post(j);
 }
 int rc=mos_native_poll(j->channel,j->ticket);
 if(rc<0){if(!j->error)j->error=rc;return rc;}
 if(!rc)return 0;
 j->ticket=0;j->completed_bytes=j->transfer_bytes;j->phase=MOS_CHECKPOINT_COPY_DONE;
 if(!j->error&&j->cancel)j->error=-ECANCELED;
 return j->error?j->error:1;
}
__attribute__((used,retain,visibility("default")))
void mos_checkpoint_copy_cancel(struct mos_checkpoint_copy *j)
{if(j)j->cancel=1;}
