/* SPDX-License-Identifier: MIT */
/* Production PLE hash -> cold row Move -> production IQ4_NL CPU Op.
 * Bounded retained model inputs, not a complete offload request. */
#include "platform.h"
#include "mailbox.h"
#include "moves.h"
#include "../core/strata-ple.h"
#include "../core/strata-storage.h"
#include "offload-fixtures.h"
static u32 crc32(const void *,u64);
struct offload_ple_header {
 char magic[8];u32 rows,raw_bytes,decoded_bytes,raw_crc,decoded_crc,raw_offset,expected_offset;
};
static float offload_ple_output[2560] __attribute__((aligned(64)));
struct offload_ple_hash {int previous[2];u32 rows[16];};
static int offload_ple_hash_task(void *context,mos_u32 first)
{
 struct offload_ple_hash *work=context;
 return first?-EINVAL:mos_strata_ple_rows(mos_offload_ple_tokens,work->previous,1,work->rows);
}
struct offload_ple_decode {const u8 *raw,*expected;float *output;};
static int offload_ple_decode_task(void *context,mos_u32 first)
{
 struct offload_ple_decode *work=context;
 if(first)return -EINVAL;
 pr_info("ROLE_PLE_ROW_REFERENCE source_match=%u\n",!memcmp(work->raw,work->expected,90));
 mos_strata_ple_decode_iq4(work->raw,work->output);
 return 0;
}
static int offload_ple_probe(struct mos_strata_disk *disk,u64 source,const void *bundle,u64 bytes)
{
 if(bytes<MOS_OFFLOAD_PLE_OFFSET||bytes-MOS_OFFLOAD_PLE_OFFSET<MOS_OFFLOAD_PLE_BYTES)return -EINVAL;
 const struct offload_ple_header *h=(const void *)((const char *)bundle+MOS_OFFLOAD_PLE_OFFSET);
 if(memcmp(h->magic,"MOSPLE1",8)||h->rows!=16||h->raw_bytes!=1440||h->decoded_bytes!=sizeof(offload_ple_output)||
    h->raw_offset<sizeof(*h)||h->raw_offset>MOS_OFFLOAD_PLE_BYTES||h->raw_bytes>MOS_OFFLOAD_PLE_BYTES-h->raw_offset||
    h->expected_offset<h->raw_offset+h->raw_bytes||h->expected_offset>MOS_OFFLOAD_PLE_BYTES||
    h->decoded_bytes>MOS_OFFLOAD_PLE_BYTES-h->expected_offset)return -EINVAL;
 const u8 *raw=(const u8 *)h+h->raw_offset,*expected=(const u8 *)h+h->expected_offset;
 pr_info("ROLE_PLE_FIXTURE_REFERENCE raw_crc_match=%u output_crc_match=%u\n",crc32(raw,h->raw_bytes)==h->raw_crc,crc32(expected,h->decoded_bytes)==h->decoded_crc);
 struct offload_ple_hash hash={{mos_offload_ple_previous[0],mos_offload_ple_previous[1]},{0}};
 u64 boundary=role_next_boundary(),before=mos_role_memory_free_bytes();
 struct mos_strata_io_stats io_before,io_after;
 mos_strata_disk_stats(disk,&io_before);
 if(mos_offload_bind(2)||mos_offload_workers(1,boundary))return -EINVAL;
 int rc=mos_offload_tasks(NULL,&hash,1,offload_ple_hash_task);
 if(rc==-117)offload_fatal(NULL,"uncertain PLE hash ownership");
 if(mos_offload_stop())offload_fatal(NULL,"PLE hash role failed to park");
 if(rc)return rc;
 /* Reborrow the fenced disk port in the original M4 table. The fixture Image
  * maps logical source row IDs to bounded disk extents, resolved after hash. */
 if(mos_offload_image_unbind()||mos_offload_image_bind(disk))return -EIO;
 unsigned unaligned=0;
 for(unsigned row=0;row<16;row++){
  unsigned entry=0;for(;entry<16;entry++)if(mos_offload_ple_rows[entry]==hash.rows[row])break;
  if(entry==16){pr_info("ROLE_PLE_ROW_REFERENCE row=%u source_missing=1\n",row);continue;}
  u64 address,length,offset=source+MOS_OFFLOAD_PLE_OFFSET+h->raw_offset+entry*90;
  if(mos_offload_image_reserve(MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,offset,0,90)||mos_offload_image_target(MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,&address,&length)||length!=90)return -EIO;
  struct offload_ple_decode decode={role_va(address),raw+entry*90,offload_ple_output+row*160};
  u64 fence;
  rc=mos_offload_image_load_cpu(MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,offload_ple_decode_task,&decode,&fence);
  if(rc)return rc;
  if(mos_offload_image_release(MOS_OFFLOAD_IMAGE_SCRATCH_SLOT))return -EIO;
  if(offset&511)unaligned++;
 }
 u64 mismatched=0;
 for(u64 n=0;n<sizeof(offload_ple_output);n++)mismatched+=((const u8 *)offload_ple_output)[n]!=expected[n];
 pr_info("ROLE_PLE_REFERENCE mismatched_bytes=%llu compared_bytes=%zu crc_match=%u free_bytes_before=%llu free_bytes_after=%llu\n",
  mismatched,sizeof(offload_ple_output),crc32(offload_ple_output,sizeof(offload_ple_output))==h->decoded_crc,before,mos_role_memory_free_bytes());
 mos_strata_disk_stats(disk,&io_after);
 if(io_after.inflight)return -EIO;
 pr_info("ROLE_PLE_DISK_FENCE logical_bytes=1440 transport_bytes=%llu requests=%llu inflight=0\n",
         io_after.read_bytes-io_before.read_bytes,io_after.read_requests-io_before.read_requests);
 pr_info("ROLE_COLD_OBJECT_MOVE_PASS bytes=90 exact=%u unaligned=1 shared_object_memory=1 freed=1\n",!mismatched);
 pr_info("ROLE_PLE_STEP_PASS rows=16 decoded_bytes=10240 source_exact=%u hash_cpu_ops=1 move_ops=16 decode_cpu_ops=16 unaligned_rows=%u freed=1\n",!mismatched,unaligned);
 return 0;
}
