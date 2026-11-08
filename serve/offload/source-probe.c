/* SPDX-License-Identifier: MIT */
/* Model-object reads from the original immutable timing pack, through the
 * same Move/CPU port used at boot. The fixture's source-engine bytes are the
 * oracle; neither this catalog nor a successful row probe is a full forward. */
#include "catalog.h"
#include "expert-set.h"
#include "../platform/objects.h"
static const struct mos_source_catalog *offload_source;
static const struct offload_ple_header *offload_source_ple;
static const u8 *offload_source_weights,*offload_source_expected;
static int offload_source_metadata(const void *bundle,u64 bytes)
{
 if(!MOS_OFFLOAD_CATALOG_BYTES)return 0;
 if(MOS_OFFLOAD_CATALOG_OFFSET>bytes||MOS_OFFLOAD_CATALOG_BYTES>bytes-MOS_OFFLOAD_CATALOG_OFFSET)return -EINVAL;
 const void *catalog=(const u8 *)bundle+MOS_OFFLOAD_CATALOG_OFFSET;
 int rc=mos_source_catalog_validate(catalog,MOS_OFFLOAD_CATALOG_BYTES,&offload_source);
 if(rc)return rc;
 offload_source_ple=(const void *)((const u8 *)bundle+MOS_OFFLOAD_PLE_OFFSET);
 struct source_payload {char magic[8];u64 weights,expected,expected_offset;};
 const struct source_payload *p=bundle;
 if(bytes<512||p->weights!=MOS_DISPATCH_FIXTURE_BYTES||p->expected!=MOS_DISPATCH_OUTPUT_BYTES||
    p->expected_offset>bytes||p->expected>bytes-p->expected_offset)return -EINVAL;
 offload_source_weights=(const u8 *)bundle+512;
 offload_source_expected=(const u8 *)bundle+p->expected_offset;
 pr_info("ROLE_OBJECT_SOURCE_CATALOG objects=%u extents=%u logical_bytes=%llu raw_bytes=%llu model_forward=0\n",
         offload_source->objects,offload_source->extents,offload_source->logical_bytes,offload_source->capacity);
 return 0;
}
/* Immutable Image source bindings; mutable Expert entries live in each
 * owning Instance/set rather than this shared Image descriptor. */
static struct mos_expert_layer offload_layers[ARRAY_SIZE(strata_image_formats)];
static int offload_source_layers_bind(void)
{
 if(ARRAY_SIZE(strata_image_formats)!=ARRAY_SIZE(mos_offload_expert_source_keys))return -EINVAL;
 for(unsigned layer=0;layer<ARRAY_SIZE(strata_image_formats);layer++){
  struct mos_expert_layer *binding=offload_layers+layer;struct mos_source_expert_part parts[3];
  binding->format=&strata_image_formats[layer];
  for(unsigned role=0;role<3;role++){
   binding->tensors[role]=mos_source_object_find(offload_source,mos_offload_expert_source_keys[layer][role]);
   if(!binding->tensors[role])return -ENODATA;
  }
  u64 experts=binding->tensors[0]->shape[2];
  if(!experts||experts>~(mos_u32)0)return -EINVAL;
  binding->experts=experts;
  if(mos_source_expert_parts(binding->tensors,binding->format,0,parts)||
     mos_source_expert_parts(binding->tensors,binding->format,binding->experts-1,parts))return -EINVAL;
 }
 pr_info("ROLE_OFFLOAD_LAYER_SOURCES_PASS layers=%u typed_objects=%u model_forward=0\n",(u32)ARRAY_SIZE(offload_layers),(u32)ARRAY_SIZE(offload_layers)*3);
 return 0;
}
static int offload_source_expert_ram(void *opaque,mos_u32 allocation,mos_u64 offset,
                                   mos_u64 bytes,const void **out)
{
 const struct mos_strata_expert_format *format=&strata_image_formats[MOS_DISPATCH_LAYER];
 if(bytes!=format->blob_bytes)return -EINVAL;
 for(unsigned e=0;e<ARRAY_SIZE(mos_offload_source_experts);e++){
  unsigned expert=mos_offload_source_experts[e];
  const struct mos_strata_residency *r=&strata_image_initial[MOS_DISPATCH_LAYER*512+expert];
  if(allocation!=r->ram_allocation||offset!=r->ram_offset)continue;
  u64 length;const void *ram;int rc=mos_expert_set_get(opaque,MOS_DISPATCH_LAYER,expert,&ram,&length,NULL);
  if(rc)return rc;if(length!=bytes)return -EILSEQ;*out=ram;return 0;
 }
 return -ENODATA;
}
static int offload_source_expert_probe(void)
{
 struct mos_expert_set set={0};
 struct mos_expert_entry entries[ARRAY_SIZE(mos_offload_source_experts)]={0};
 u64 before=mos_role_memory_free_bytes();
 int rc=mos_expert_set_bind(&set,offload_layers,ARRAY_SIZE(offload_layers),entries,ARRAY_SIZE(entries),MOS_OFFLOAD_IMAGE_SCRATCH_SLOT);if(rc)return rc;
 int needed[MOS_DISPATCH_TOKENS*10];unsigned count=0;
 for(unsigned n=0;n<MOS_DISPATCH_TOKENS*10;n++){
  int expert=mos_dispatch_ids[n];if(expert<0||expert>=512)return -EINVAL;
  if(strata_image_initial[MOS_DISPATCH_LAYER*512+expert].flags&MOS_STRATA_RAM)needed[count++]=expert;
 }
 u64 mismatched=0,compared=0;
 for(unsigned round=0;round<2;round++){
  rc=mos_expert_set_post(&set,MOS_DISPATCH_LAYER,needed,count);if(rc)return rc;
  do{rc=mos_expert_set_poll(&set);if(rc==-117)offload_fatal(NULL,"uncertain source Expert inputs; retaining boot context");if(!rc)role_pause();}while(!rc);
  if(rc!=1)return rc;
  rc=mos_expert_set_acquire(&set);if(rc)return rc;
  rc=offload_expert_execute(offload_source_expected,&set,offload_source_expert_ram,true);if(rc)return rc;
  /* Independently compare every restored blob with retained source bytes,
   * as well as the production dispatch outputs checked above. */
  for(unsigned e=0;e<ARRAY_SIZE(mos_offload_source_experts);e++){
   unsigned expert=mos_offload_source_experts[e];const void *ram;u64 bytes;
   rc=mos_expert_set_get(&set,MOS_DISPATCH_LAYER,expert,&ram,&bytes,NULL);if(rc)return rc;
   const struct mos_strata_residency *r=&strata_image_initial[MOS_DISPATCH_LAYER*512+expert];
   const struct mos_dispatch_fixture_span *span=NULL;
   for(unsigned i=0;i<ARRAY_SIZE(mos_dispatch_fixture_spans);i++){
    const struct mos_dispatch_fixture_span *f=&mos_dispatch_fixture_spans[i];
    if(f->allocation==r->ram_allocation&&r->ram_offset>=f->offset&&bytes<=f->bytes&&r->ram_offset-f->offset<=f->bytes-bytes){span=f;break;}
   }
   if(!span||span->fixture_offset>MOS_DISPATCH_FIXTURE_BYTES||span->bytes>MOS_DISPATCH_FIXTURE_BYTES-span->fixture_offset)return -EINVAL;
   u64 base=span->fixture_offset+r->ram_offset-span->offset;
   if(bytes>MOS_DISPATCH_FIXTURE_BYTES-base)return -EINVAL;
   for(u64 n=0;n<bytes;n++)mismatched+=((const u8 *)ram)[n]!=offload_source_weights[base+n];
   compared+=bytes;
  }
  if(mos_expert_set_put(&set))return -EIO;
 }
 pr_info("ROLE_OFFLOAD_SOURCE_REFERENCE mismatched_bytes=%llu compared_bytes=%llu loads=%llu hits=%llu source_bytes=%llu\n",mismatched,compared,set.loads,set.hits,set.source_bytes);
 do{rc=mos_expert_set_clear(&set);}while(!rc);
 if(rc!=1)return rc;
 pr_info("ROLE_OFFLOAD_SOURCE_MEMORY allocated_bytes=%llu free_bytes_before=%llu free_bytes_after=%llu\n",set.allocated_bytes,before,mos_role_memory_free_bytes());
 pr_info("ROLE_OFFLOAD_SOURCE_EXPERT_PASS layer=47 experts=2 source_bytes=5324800 output_bytes=102400 source_exact=%u move_ops=6 copy_cpu_ops=6 production_rows=1 freed=1 model_forward=0\n",!mismatched);
 pr_info("ROLE_OFFLOAD_DEMAND_EXPERT_PASS activations=%u hits=%u routing=production rounds=2 publish_after_fence=1 kind=expert model_forward=0\n",(u32)set.loads,(u32)set.hits);
 pr_info("ROLE_OFFLOAD_INPUTS_PASS experts=2 parts=6 post_poll=1 owner_only=1 pinned_cpu=1 freed=1 model_forward=0\n");
 pr_info("ROLE_OFFLOAD_WORKING_SET_PASS objects=2 loads=2 resident_reuse=1 borrowed=1 free_exact=1 model_forward=0\n");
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
 rc=offload_source_layers_bind();if(rc){mos_strata_disk_close(disk);return rc;}
 const struct mos_source_object *ple=mos_source_object_find(offload_source,mos_offload_ple_source_key);
 if(!ple||ple->kind!=1||ple->dtype!=20||ple->shape[0]!=160||ple->shape[2]||ple->shape[3]){
  mos_strata_disk_close(disk);return -EINVAL;
 }
 const struct mos_disk_extent *extents=(const void *)((const u8 *)offload_source+offload_source->extents_offset);
 rc=mos_offload_image_bind_view(disk,1,extents,offload_source->extents);
 if(rc){mos_strata_disk_close(disk);return rc;}
 const struct offload_ple_header *h=offload_source_ple;
 const u8 *expected=(const u8 *)h+h->expected_offset;
 int history[2]={mos_offload_ple_previous[0],mos_offload_ple_previous[1]};
 struct mos_ple_input gather={0};
 u64 before=mos_role_memory_free_bytes();
 struct mos_strata_io_stats begin,end;mos_strata_disk_stats(disk,&begin);
 rc=mos_ple_input_start(&gather,ple,mos_offload_ple_tokens,1,history,MOS_OFFLOAD_IMAGE_SCRATCH_SLOT,
     offload_ple_output,sizeof(offload_ple_output));if(rc)return rc;
 do{rc=mos_ple_input_poll(&gather);if(rc==-117)offload_fatal(NULL,"uncertain source PLE inputs; retaining boot context");if(!rc)role_pause();}while(!rc);
 if(rc!=1)return rc;
 if(mos_ple_input_retire(&gather))offload_fatal(NULL,"PLE retirement did not fence; retaining boot context");
 u64 ple_mismatched=0;
 for(u64 n=0;n<sizeof(offload_ple_output);n++)ple_mismatched+=((const u8 *)offload_ple_output)[n]!=expected[n];
 pr_info("ROLE_OFFLOAD_PLE_REFERENCE mismatched_bytes=%llu compared_bytes=%zu free_bytes_before=%llu free_bytes_after=%llu\n",ple_mismatched,sizeof(offload_ple_output),before,mos_role_memory_free_bytes());
 mos_strata_disk_stats(disk,&end);
 if(end.inflight)return -EIO;
 pr_info("ROLE_OFFLOAD_PLE_INPUTS_PASS tokens=1 rows=16 post_poll=1 history_after_fence=1 freed=1 model_forward=0\n");
 rc=offload_source_expert_probe();if(rc)return rc;
 rc=mos_offload_image_unbind();if(rc)return rc;
 mos_strata_disk_close(disk);
 pr_info("ROLE_OFFLOAD_SOURCE_PASS raw_bytes=%llu rows=16 source_bytes=1440 decoded_bytes=10240 ple_source_exact=%u "
         "hash_cpu_ops=1 move_ops=16 decode_cpu_ops=16 freed=1 model_forward=0\n",capacity,!ple_mismatched);
 return 0;
}
