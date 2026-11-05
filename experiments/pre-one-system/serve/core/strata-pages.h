/* SPDX-License-Identifier: MIT
 * Image consumer for the existing native RM allocator. All GPU bytes and
 * programs remain opaque. File references use the existing ring-0 reader and
 * canonical recorder hash; the Instance owns bounded staging buffers.
 */
#include <linux/delay.h>
#include <linux/vmalloc.h>
#include <linux/unaligned.h>
#include "strata-image.h"
#include "strata-storage.h"
#include "strata-recorded-hash.h"
#include "strata-files-data.h"
static int strata_reference(const unsigned char *source,u64 position,u32 *file,u64 *offset,u64 *hash)
{
 u64 at=position&~(1ULL<<63);
 if(at<56 || at>STATE_IMAGE_BYTES-16)return -EINVAL;
 const unsigned char *p=source+at;
 u32 kind=get_unaligned_le32(p-52);
 if((kind!=47 && kind!=48) || get_unaligned_le32(p-8) || get_unaligned_le32(p-4)!=16)return -EINVAL;
 u64 id=get_unaligned_le64(p-16);
 if(!id || id>ARRAY_SIZE(strata_files))return -EINVAL;
 *file=(u32)id;*offset=get_unaligned_le64(p);*hash=get_unaligned_le64(p+8);return 0;
}
static int strata_initial_restore(void *source,const u64 *indices,struct mos_strata_reader *reader,unsigned char *buffer)
{
 int ret;
 /* Reset exact model-owned byte ranges from the initialized checkpoint.
  * Closed-driver graph/QMD/code heaps retain their selected-window image. */
 {
  struct strata_initial_chunk {u64 allocation,offset,bytes,position,inside;};
  const struct strata_initial_chunk *chunks=(const void *)((const char *)indices+STRATA_INITIAL_OFFSET);
  u64 restored=0;
  if(STRATA_INITIAL_OFFSET>STRATA_INDEX_BYTES || STRATA_INITIAL_CHUNKS>(STRATA_INDEX_BYTES-STRATA_INITIAL_OFFSET)/sizeof(*chunks)){return -EINVAL;}
  for(u64 n=0;n<STRATA_INITIAL_CHUNKS;n++){
   const struct strata_initial_chunk *c=&chunks[n];
   if(c->allocation>=ARRAY_SIZE(state_memory) || c->offset>state_memory[c->allocation].bytes || c->bytes>state_memory[c->allocation].bytes-c->offset || c->inside>=4096 || !c->bytes || c->bytes>4096-c->inside || c->position==~0ULL){return -EINVAL;}
   void __iomem *target=(char __iomem *)state_memory[c->allocation].cpu+c->offset;
   if(c->position&(1ULL<<63)){
    u32 file;u64 start,hash;
    ret=strata_reference(source,c->position,&file,&start,&hash);if(ret)return ret;
    ret=mos_strata_file_read(reader,&strata_files[file-1],start,buffer,4096);if(ret)return ret;
    if(mos_strata_recorded_hash(buffer,4096)!=hash){return -EILSEQ;}
    memcpy_toio(target,buffer+c->inside,c->bytes);
   }else if(!c->position)memset_io(target,0,c->bytes);
   else{
    if(c->position>STATE_IMAGE_BYTES || c->inside>STATE_IMAGE_BYTES-c->position || c->bytes>STATE_IMAGE_BYTES-c->position-c->inside){return -EINVAL;}
    memcpy_toio(target,(char *)source+c->position+c->inside,c->bytes);
   }
   restored+=c->bytes;cond_resched();
  }
  if(STRATA_INITIAL_CHUNKS)pr_info("STRATA_INITIAL_RESTORE result=0 chunks=%llu bytes=%llu driver_heaps_preserved=1 cpl=0 mm=none restore_only=1\n",(u64)STRATA_INITIAL_CHUNKS,restored);
 }
 wmb();return 0;
}
static NV_STATUS state_copy_snapshot(void *source,bool keep_queues)
{
 struct mos_strata_disk *disk=NULL;
 struct mos_strata_reader reader={};
 unsigned char *buffer=NULL,*sample=NULL;
 const u64 *indices=NULL;int ret=-ENOMEM;
 u64 file_bytes=0,raw_bytes=0,zero_bytes=0,sampled=0;
 if(keep_queues)return NV_ERR_NOT_SUPPORTED;
 indices=memremap(STRATA_INDEX_PHYS,STRATA_INDEX_BYTES,MEMREMAP_WB);
 reader.capacity=8U<<20;reader.scratch=vzalloc(reader.capacity);
 buffer=vzalloc(reader.capacity);sample=vzalloc(4096);
 if(!indices || !reader.scratch || !buffer || !sample)goto out;
 for(unsigned attempt=0;attempt<300;attempt++){
  ret=mos_strata_disk_open("vda",&disk);if(!ret)break;msleep(10);
 }
 if(ret)goto out;reader.disk=disk;
 for(unsigned f=0;f<ARRAY_SIZE(strata_files);f++)if((ret=mos_strata_file_validate(&strata_files[f])))goto out;
 for(unsigned a=0;a<ARRAY_SIZE(state_allocations);a++){
  const struct strata_page_image *image=&strata_page_images[a];
  const u64 *pages=(const u64 *)((const char *)indices+image->offset);
  if(image->offset>STRATA_INDEX_BYTES || image->pages>(STRATA_INDEX_BYTES-image->offset)/8 ||
     image->pages!=DIV_ROUND_UP_ULL(state_memory[a].bytes,4096)){ret=-EINVAL;goto out;}
  for(u64 page=0;page<image->pages;){
   u64 position=pages[page],offset=page*4096;
   size_t bytes=min_t(u64,4096,state_memory[a].bytes-offset);
   void __iomem *target=(char __iomem *)state_memory[a].cpu+offset;
   if(position==~0ULL){ret=-ENODATA;goto out;}
   if(position&(1ULL<<63)){
    u32 file;u64 start,hash;
    if(bytes!=4096){ret=-EINVAL;goto out;}
    ret=strata_reference(source,position,&file,&start,&hash);if(ret)goto out;
    u64 count=1;
    while(page+count<image->pages && count<reader.capacity/4096){
     u32 next_file;u64 next_offset,next_hash;
     if(!(pages[page+count]&(1ULL<<63)) || strata_reference(source,pages[page+count],&next_file,&next_offset,&next_hash) ||
        next_file!=file || next_offset!=start+count*4096)break;
     count++;
    }
    ret=mos_strata_file_read(&reader,&strata_files[file-1],start,buffer,count*4096);if(ret)goto out;
    for(u64 n=0;n<count;n++){
     u32 f;u64 o,h;
     if((ret=strata_reference(source,pages[page+n],&f,&o,&h)))goto out;
     if(mos_strata_recorded_hash(buffer+n*4096,4096)!=h){ret=-EILSEQ;goto out;}
    }
    memcpy_toio(target,buffer,count*4096);wmb();
    /* Every file page is checked before publication; GPU/CPU alias readback
     * samples the two ends of each coalesced transfer, not every GPU byte. */
    memcpy_fromio(sample,target,4096);if(memcmp(sample,buffer,4096)){ret=-EILSEQ;goto out;}sampled++;
    if(count>1){memcpy_fromio(sample,(char __iomem *)target+(count-1)*4096,4096);
     if(memcmp(sample,buffer+(count-1)*4096,4096)){ret=-EILSEQ;goto out;}sampled++;}
    file_bytes+=count*4096;page+=count;
   }else if(!position){memset_io(target,0,bytes);zero_bytes+=bytes;page++;}
   else{
    if(position>STATE_IMAGE_BYTES || bytes>STATE_IMAGE_BYTES-position){ret=-EINVAL;goto out;}
    memcpy_toio(target,(char *)source+position,bytes);raw_bytes+=bytes;page++;
   }
   cond_resched();
  }
  pr_info("STRATA_REFERENCE_ALLOCATION allocation=%u bytes=%llu complete=1\n",a,state_memory[a].bytes);
 }
 ret=strata_initial_restore(source,indices,&reader,buffer);if(ret)goto out;
 wmb();ret=0;
out:
 pr_info("STRATA_REFERENCE_RESTORE result=%d file_bytes=%llu raw_bytes=%llu zero_bytes=%llu sampled_pages=%llu cpl=0 mm=%s no_submission=1\n",
         ret,file_bytes,raw_bytes,zero_bytes,sampled,current->mm?"present":"none");
 mos_strata_disk_close(disk);if(indices)memunmap((void *)indices);
 vfree(reader.scratch);vfree(buffer);vfree(sample);
 return ret?NV_ERR_INVALID_DATA:NV_OK;
}

static int strata_request_reset(void) __maybe_unused;
static int strata_request_reset(void)
{
 void *source=memremap(0x100000000ULL,STATE_IMAGE_BYTES,MEMREMAP_WB);
 const u64 *indices=memremap(STRATA_INDEX_PHYS,STRATA_INDEX_BYTES,MEMREMAP_WB);
 struct mos_strata_disk *disk=NULL;struct mos_strata_reader reader={};int ret=-ENOMEM;
 unsigned char *buffer=vzalloc(4096);reader.capacity=4096;reader.scratch=vzalloc(4096);
 if(!source || !indices || !buffer || !reader.scratch)goto out;
 ret=mos_strata_disk_open("vda",&disk);if(ret)goto out;reader.disk=disk;
 ret=strata_initial_restore(source,indices,&reader,buffer);
out:
 mos_strata_disk_close(disk);vfree(buffer);vfree(reader.scratch);
 if(source)memunmap(source);if(indices)memunmap((void *)indices);return ret;
}
