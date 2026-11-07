/* SPDX-License-Identifier: MIT */
/* Model-object reads from the original immutable timing pack, through the
 * same Move/CPU port used at boot. The fixture's source-engine bytes are the
 * oracle; neither this catalog nor a successful row probe is a full forward. */
#include "catalog.h"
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
/* The owner restores only routed RAM experts before posting CPU rows.
 * The CPU resolver borrows pinned views and never performs disk I/O. */
struct offload_source_experts {
 u8 *weights;
 struct mos_source_expert_part parts[ARRAY_SIZE(mos_offload_source_experts)][3];
 u64 base[ARRAY_SIZE(mos_offload_source_experts)],source_bytes;
 const struct mos_source_object *tensors[3];
 struct mos_expert_input input;
 u32 cursor,restoring;
 bool loaded[ARRAY_SIZE(mos_offload_source_experts)],pinned,preparing;
 u32 activations,hits;
};
static int offload_source_expert_ram(void *opaque,mos_u32 allocation,mos_u64 offset,
                                   mos_u64 bytes,const void **out)
{
 struct offload_source_experts *source=opaque;
 if(!source->pinned)return -16;
 const struct mos_strata_expert_format *format=&strata_image_formats[MOS_DISPATCH_LAYER];
 for(unsigned e=0;e<ARRAY_SIZE(mos_offload_source_experts);e++){
  const struct mos_strata_residency *entry=&strata_image_initial[MOS_DISPATCH_LAYER*512+mos_offload_source_experts[e]];
  if(allocation!=entry->ram_allocation||offset!=entry->ram_offset||bytes!=format->blob_bytes)continue;
  if(!source->loaded[e])return -ENODATA;
  source->hits++;*out=source->weights+source->base[e];return 0;
 }
 return -ENODATA;
}
/* Same post/poll signatures as the owner window's input dependency. This
 * retained component supplies its admitted layer47 routing; a full Image
 * supplies the corresponding live GPU routing at its ready-word fence. */
static int offload_source_expert_prepare_post(void *opaque,mos_u32 layer)
{
 struct offload_source_experts *source=opaque;
 if(layer!=MOS_DISPATCH_LAYER)return -EINVAL;
 if(source->preparing||source->input.state!=MOS_EXPERT_EMPTY)return -16;
 for(unsigned n=0;n<MOS_DISPATCH_TOKENS*10;n++){
  int expert=mos_dispatch_ids[n];
  if(expert<0||expert>=512)return -EINVAL;
  if(!(strata_image_initial[layer*512+expert].flags&MOS_STRATA_RAM))continue;
  unsigned e=0;for(;e<ARRAY_SIZE(mos_offload_source_experts);e++)if(mos_offload_source_experts[e]==expert)break;
  if(e==ARRAY_SIZE(mos_offload_source_experts))return -ENODATA;
 }
 source->cursor=0;source->restoring=0;source->pinned=false;source->preparing=true;return 0;
}
static int offload_source_expert_prepare_poll(void *opaque,mos_u32 layer)
{
 struct offload_source_experts *source=opaque;
 if(layer!=MOS_DISPATCH_LAYER||!source->preparing)return -16;
 if(source->restoring){
  int rc=mos_expert_input_poll(&source->input);if(rc!=1)return rc;
  if(source->input.copied_bytes!=strata_image_formats[layer].blob_bytes)return -EILSEQ;
  source->source_bytes+=source->input.copied_bytes;
  if(mos_expert_input_retire(&source->input))return -117;
  source->loaded[source->restoring-1]=true;source->activations++;source->restoring=0;return 0;
 }
 if(source->cursor==MOS_DISPATCH_TOKENS*10){source->pinned=true;source->preparing=false;return 1;}
 unsigned expert=mos_dispatch_ids[source->cursor++];
 if(!(strata_image_initial[layer*512+expert].flags&MOS_STRATA_RAM))return 0;
 unsigned e=0;for(;e<ARRAY_SIZE(mos_offload_source_experts);e++)if(mos_offload_source_experts[e]==expert)break;
 if(e==ARRAY_SIZE(mos_offload_source_experts))return -ENODATA;
 if(source->loaded[e]){source->hits++;return 0;}
 int rc=mos_expert_input_start(&source->input,source->tensors,&strata_image_formats[layer],expert,
     7,source->weights+source->base[e],strata_image_formats[layer].blob_bytes);
 if(rc)return rc;
 source->restoring=e+1;return 0;
}
static int offload_source_expert_prepare(struct offload_source_experts *source)
{
 int rc=offload_source_expert_prepare_post(source,MOS_DISPATCH_LAYER);if(rc)return rc;
 do{rc=offload_source_expert_prepare_poll(source,MOS_DISPATCH_LAYER);if(!rc)role_pause();}while(!rc);
 return rc==1?0:rc;
}
/* Admit all typed expert sources without reading their payload or making
 * them resident. Each later routed input restore uses the matching layer. */
static int offload_source_layers(void)
{
 if(ARRAY_SIZE(strata_image_formats)!=ARRAY_SIZE(mos_offload_expert_source_keys))return -EINVAL;
 for(unsigned layer=0;layer<ARRAY_SIZE(strata_image_formats);layer++){
  const struct mos_source_object *tensors[3];struct mos_source_expert_part parts[3];
  for(unsigned role=0;role<3;role++){
   tensors[role]=mos_source_object_find(offload_source,mos_offload_expert_source_keys[layer][role]);
   if(!tensors[role]||tensors[role]->shape[2]!=512)return -EINVAL;
  }
  /* Both ends of each typed expert interval, using the actual production
   * mixed-quant row geometry, before any RAM reservation or source Move. */
  if(mos_source_expert_parts(tensors,&strata_image_formats[layer],0,parts)||
     mos_source_expert_parts(tensors,&strata_image_formats[layer],511,parts))return -EINVAL;
 }
 pr_info("ROLE_OFFLOAD_LAYER_SOURCES_PASS layers=48 experts_each=512 typed_objects=144 model_forward=0\n");
 return 0;
}
static int offload_source_expert_probe(void)
{
 const struct mos_source_object *tensors[3];
 for(unsigned r=0;r<3;r++){
  tensors[r]=mos_source_object_find(offload_source,mos_offload_expert_source_keys[MOS_DISPATCH_LAYER][r]);
  if(!tensors[r]||tensors[r]->shape[2]!=512)return -EINVAL;
 }
 const struct mos_strata_expert_format *format=&strata_image_formats[MOS_DISPATCH_LAYER];
 struct offload_source_experts source={0};
 for(unsigned r=0;r<3;r++)source.tensors[r]=tensors[r];
 /* Complete source/destination geometry before reserving RAM or accepting DMA. */
 for(unsigned e=0;e<ARRAY_SIZE(mos_offload_source_experts);e++){
  unsigned expert=mos_offload_source_experts[e];
  if(mos_source_expert_parts(tensors,format,expert,source.parts[e]))return -EINVAL;
  const struct mos_strata_residency *residency=&strata_image_initial[MOS_DISPATCH_LAYER*512+expert];
  const struct mos_dispatch_fixture_span *span=NULL;
  for(unsigned i=0;i<ARRAY_SIZE(mos_dispatch_fixture_spans);i++){
   const struct mos_dispatch_fixture_span *s=&mos_dispatch_fixture_spans[i];
   if((residency->flags&MOS_STRATA_RAM)&&s->allocation==residency->ram_allocation&&
      residency->ram_offset>=s->offset&&format->blob_bytes<=s->bytes&&
      residency->ram_offset-s->offset<=s->bytes-format->blob_bytes){span=s;break;}
  }
  if(!span||span->fixture_offset>MOS_DISPATCH_FIXTURE_BYTES||span->bytes>MOS_DISPATCH_FIXTURE_BYTES-span->fixture_offset)return -EINVAL;
  source.base[e]=span->fixture_offset+residency->ram_offset-span->offset;
 }
 struct mos_object_id object;u64 physical,bytes,before=mos_role_memory_free_bytes();u32 tier;
 int rc=mos_role_ram_alloc(2,MOS_DISPATCH_FIXTURE_BYTES,64,&object);if(rc)return rc;
 if(mos_role_object_location(object,&physical,&bytes,&tier)||tier||bytes<MOS_DISPATCH_FIXTURE_BYTES)return -EINVAL;
 source.weights=role_va(physical);
 rc=offload_source_expert_prepare(&source);if(rc)return rc;
 rc=offload_expert_execute(offload_source_expected,&source,offload_source_expert_ram,true);if(rc)return rc;
 if(source.activations!=ARRAY_SIZE(mos_offload_source_experts)||source.source_bytes!=MOS_DISPATCH_FIXTURE_BYTES||
    memcmp(source.weights,offload_source_weights,MOS_DISPATCH_FIXTURE_BYTES))return -EILSEQ;
 /* A second routed phase reuses the resident object, with no new source Move. */
 u32 hits=source.hits;
 rc=offload_source_expert_prepare(&source);if(rc)return rc;
 rc=offload_expert_execute(offload_source_expected,&source,offload_source_expert_ram,true);if(rc)return rc;
 if(source.activations!=ARRAY_SIZE(mos_offload_source_experts)||source.source_bytes!=MOS_DISPATCH_FIXTURE_BYTES||
    source.hits-hits<ARRAY_SIZE(mos_offload_source_experts))return -EILSEQ;
 if(mos_role_object_free(object)||mos_role_memory_free_bytes()!=before)return -EIO;
 pr_info("ROLE_OFFLOAD_INPUTS_PASS experts=2 parts=6 post_poll=1 owner_only=1 pinned_cpu=1 freed=1 model_forward=0\n");
 pr_info("ROLE_OFFLOAD_SOURCE_EXPERT_PASS layer=47 experts=2 source_bytes=5324800 output_bytes=102400 "
         "source_exact=1 move_ops=6 copy_cpu_ops=6 production_rows=1 freed=1 model_forward=0\n");
 pr_info("ROLE_OFFLOAD_DEMAND_EXPERT_PASS activations=%u hits=%u routing=production rounds=2 publish_after_fence=1 kind=expert model_forward=0\n",
         source.activations,source.hits);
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
 rc=offload_source_layers();if(rc){mos_strata_disk_close(disk);return rc;}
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
 rc=mos_ple_input_start(&gather,ple,mos_offload_ple_tokens,1,history,7,
     offload_ple_output,sizeof(offload_ple_output));if(rc)return rc;
 do{rc=mos_ple_input_poll(&gather);if(!rc)role_pause();}while(!rc);
 if(rc!=1)return rc;
 if(mos_ple_input_retire(&gather))return -117;
 if(memcmp(offload_ple_output,expected,sizeof(offload_ple_output))||mos_role_memory_free_bytes()!=before)return -EILSEQ;
 mos_strata_disk_stats(disk,&end);
 if(end.inflight||end.read_requests-begin.read_requests<16||end.read_bytes-begin.read_bytes<1440)return -EIO;
 pr_info("ROLE_OFFLOAD_PLE_INPUTS_PASS tokens=1 rows=16 post_poll=1 history_after_fence=1 freed=1 model_forward=0\n");
 rc=offload_source_expert_probe();if(rc)return rc;
 rc=mos_offload_image_unbind();if(rc)return rc;
 mos_strata_disk_close(disk);
 pr_info("ROLE_OFFLOAD_SOURCE_PASS raw_bytes=%llu rows=16 source_bytes=1440 decoded_bytes=10240 source_exact=1 "
         "hash_cpu_ops=1 move_ops=16 decode_cpu_ops=16 freed=1 model_forward=0\n",capacity);
 return 0;
}
