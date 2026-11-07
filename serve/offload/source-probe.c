/* SPDX-License-Identifier: MIT */
/* Model-object reads from the original immutable timing pack, through the
 * same Move/CPU port used at boot. The fixture's source-engine bytes are the
 * oracle; neither this catalog nor a successful row probe is a full forward. */
#include "catalog.h"
static const struct mos_source_catalog *offload_source;
static const struct offload_ple_header *offload_source_ple;
static int offload_source_metadata(const void *bundle,u64 bytes)
{
 if(!MOS_OFFLOAD_CATALOG_BYTES)return 0;
 if(MOS_OFFLOAD_CATALOG_OFFSET>bytes||MOS_OFFLOAD_CATALOG_BYTES>bytes-MOS_OFFLOAD_CATALOG_OFFSET)return -EINVAL;
 const void *catalog=(const u8 *)bundle+MOS_OFFLOAD_CATALOG_OFFSET;
 int rc=mos_source_catalog_validate(catalog,MOS_OFFLOAD_CATALOG_BYTES,&offload_source);
 if(rc)return rc;
 offload_source_ple=(const void *)((const u8 *)bundle+MOS_OFFLOAD_PLE_OFFSET);
 pr_info("ROLE_OBJECT_SOURCE_CATALOG objects=%u extents=%u logical_bytes=%llu raw_bytes=%llu model_forward=0\n",
         offload_source->objects,offload_source->extents,offload_source->logical_bytes,offload_source->capacity);
 return 0;
}
/* Called only after the metadata port and overlapping GPU payload prefetch
 * fence. This borrows the sole serialized device, then closes it before the
 * serving owner starts. Future cold object Steps use this same admitted view. */
int role_offload_source_probe(bool timing_adapter)
{
 if(!timing_adapter)return 0;
 if(!offload_source)return -ENODATA;
 int rc=role_gpu_image_wait();if(rc)return rc;
 struct mos_strata_disk *disk;
 rc=mos_strata_disk_open("vda",&disk);if(rc)return rc;
 u64 capacity=mos_strata_disk_bytes(disk);
 /* The existing CPU/UEFI selector fixture deliberately carries4096 zero
  * bytes. It validates two-device selection, not a production model source. */
 if(capacity==4096){mos_strata_disk_close(disk);return 0;}
 if(capacity!=offload_source->capacity){mos_strata_disk_close(disk);return -EINVAL;}
 const struct mos_source_object *ple=mos_source_object_find(offload_source,mos_offload_ple_source_key);
 if(!ple||ple->kind!=1||ple->dtype!=20||ple->shape[0]!=160||ple->shape[2]||ple->shape[3]){
  mos_strata_disk_close(disk);return -EINVAL;
 }
 const struct mos_disk_extent *extents=(const void *)((const u8 *)offload_source+offload_source->extents_offset);
 rc=mos_offload_image_bind_view(disk,1,offload_source->disk_sha256,extents,offload_source->extents);
 if(rc){mos_strata_disk_close(disk);return rc;}
 const struct offload_ple_header *h=offload_source_ple;
 const u8 *raw=(const u8 *)h+h->raw_offset,*expected=(const u8 *)h+h->expected_offset;
 struct offload_ple_hash hash={{mos_offload_ple_previous[0],mos_offload_ple_previous[1]},{0}};
 u64 before=mos_role_memory_free_bytes(),boundary=role_next_boundary();
 if(mos_offload_bind(2)||mos_offload_workers(1,boundary))return -EINVAL;
 rc=mos_offload_tasks(NULL,&hash,1,offload_ple_hash_task);
 if(rc==-117)offload_fatal(NULL,"uncertain source hash ownership");
 if(mos_offload_stop())offload_fatal(NULL,"source hash failed to park");
 if(rc)return rc;
 struct mos_strata_io_stats begin,end;mos_strata_disk_stats(disk,&begin);
 for(unsigned row=0;row<16;row++){
  unsigned entry=0;for(;entry<16;entry++)if(mos_offload_ple_rows[entry]==hash.rows[row])break;
  if(entry==16||hash.rows[row]>=ple->shape[1])return -ENODATA;
  u64 offset=ple->logical+(u64)hash.rows[row]*90,address,length;
  if(mos_offload_image_reserve_typed(7,offset,0,90,0)||mos_offload_image_target(7,&address,&length)||length!=90)return -EIO;
  struct offload_ple_decode decode={role_va(address),raw+entry*90,offload_ple_output+row*160};
  u64 fence;rc=mos_offload_image_load_cpu(7,offload_ple_decode_task,&decode,&fence);
  if(rc)return rc;
  if(mos_offload_image_release(7))return -EIO;
 }
 if(memcmp(offload_ple_output,expected,sizeof(offload_ple_output))||mos_role_memory_free_bytes()!=before)return -EILSEQ;
 mos_strata_disk_stats(disk,&end);
 if(end.inflight||end.read_requests-begin.read_requests<16||end.read_bytes-begin.read_bytes<1440)return -EIO;
 rc=mos_offload_image_unbind();if(rc)return rc;
 mos_strata_disk_close(disk);
 pr_info("ROLE_OFFLOAD_SOURCE_PASS raw_bytes=%llu rows=16 source_bytes=1440 decoded_bytes=10240 source_exact=1 "
         "hash_cpu_ops=1 move_ops=16 decode_cpu_ops=16 freed=1 model_forward=0\n",capacity);
 return 0;
}
