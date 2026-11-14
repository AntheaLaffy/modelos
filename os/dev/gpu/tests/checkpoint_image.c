/* SPDX-License-Identifier: MIT */
/* Reuse the real encoder/channel fixture; this part checks actual Data Image
 * ownership/retirement with CPU ObjectMemory ports, no device execution. */
#define CHECKPOINT_SLOT_FIXTURE
#define main checkpoint_copy_fixture_main
#include "checkpoint.c"
#undef main
#include "../../../../serve/offload/data-image.c"
#include "../../../image/checkpoint.h"
static u8 bank_bytes[0x70000];static unsigned generation=7,unmaps,frees,returns;
static struct mos_data_image image;static unsigned resident_tier;
void *mos_owner_ram_address(struct mos_object_id id,mos_u64 bytes)
{return !resident_tier&&id.namespace==123&&id.slot==3&&id.generation==generation&&bytes<=sizeof(bank_bytes)?bank_bytes:NULL;}
int mos_role_object_location(struct mos_object_id id,u64 *physical,u64 *bytes,u32 *tier)
{const u32 extra[]={31,47,61,73,89};
 if(id.namespace!=123||id.slot<3||id.slot>8||id.generation!=(id.slot==3?generation:extra[id.slot-4]))return -EINVAL;
 *physical=0x800000+(id.slot-3)*0x100000;*bytes=sizeof(bank_bytes);*tier=resident_tier;return 0;}
int mos_role_ram_alloc(u32 kind,u64 bytes,u64 align,struct mos_object_id *id)
{(void)kind;(void)bytes;(void)align;(void)id;return -EOPNOTSUPP;}
int mos_role_object_free(struct mos_object_id id)
{assert(!image.pins&&id.namespace==123&&id.slot==3&&id.generation==generation);frees++;generation++;return 0;}
int mos_role_gpu_va_acquire_at(u64 va,u64 bytes,u64 *ticket)
{(void)va;(void)bytes;(void)ticket;return -EOPNOTSUPP;}
int mos_role_gpu_map(struct mos_object_id id,u64 va,u64 *ticket)
{(void)id;(void)va;(void)ticket;return -EOPNOTSUPP;}
int mos_role_gpu_unmap(u64 ticket)
{assert(ticket==99&&!image.pins);unmaps++;return 0;}
int mos_role_gpu_poll(u64 ticket)
{assert(ticket==99);return 1;}
int mos_role_gpu_va_release(u64 lease)
{assert(lease==100&&!image.pins);returns++;return 0;}
int mos_data_input_start(struct mos_data_input *i,const struct mos_data_span *s,mos_u32 count,
 void *dest,mos_u64 bytes,const void *raw,mos_u64 raw_bytes,mos_u64 pack,mos_u32 slot)
{(void)i;(void)s;(void)count;(void)dest;(void)bytes;(void)raw;(void)raw_bytes;(void)pack;(void)slot;return -EOPNOTSUPP;}
int mos_data_input_poll(struct mos_data_input *i)
{(void)i;return -EOPNOTSUPP;}
int mos_data_input_retire(struct mos_data_input *i)
{(void)i;return 0;}
struct owner_test {struct mos_checkpoint_state_input *input;struct mos_committed_version *target;
 u32 kind,gets,puts,notifications,busy;};
static int owner_acquire(void *context){struct owner_test *t=context;t->gets++;if(t->busy){t->busy--;return -EBUSY;}return 0;}
static int owner_release(void *context){struct owner_test *t=context;t->puts++;assert(!image.pins);return 0;}
static int owner_prepare(void *context,struct mos_checkpoint_state_input *input,struct mos_checkpoint_publication *out){
 struct owner_test *t=context;*input=*t->input;*out=(struct mos_checkpoint_publication){t->target,t->kind};return 0;
}
static int owner_notify(void *context,u32 kind,const struct mos_committed_version *version,u64 bytes){
 struct owner_test *t=context;assert(kind==t->kind&&bytes&&t->target->valid&&!image.pins);
 assert(t->target->position==(kind==2?0:version->position));t->notifications++;return 0;
}
static const struct mos_checkpoint_owner_ports owner_ports={owner_acquire,owner_release,owner_prepare,owner_notify};
#ifndef CHECKPOINT_IMAGE_MAIN
#define CHECKPOINT_IMAGE_MAIN main
#endif
int CHECKPOINT_IMAGE_MAIN(void)
{
 struct mos_data_bank bank={.bytes=sizeof(bank_bytes)};
 struct mos_program_alias alias={.bank=0,.va=0x10000};
 struct mos_data_source source={.banks=&bank,.aliases=&alias,.count=1,.maps=1};
 struct mos_program_resident resident={.object={123,3,7},.allocated=1};
 struct mos_program_mapping mapping={.lease=100,.ticket=99};
 image=(struct mos_data_image){.source=&source,.banks=&resident,.maps=&mapping,.phase=MOS_DATA_IMAGE_READY};
 struct mos_data_pin first={0},second={0};
 assert(!mos_data_image_pin(&image,&first)&&!mos_data_image_pin(&image,&second));
 struct mos_data_pin copied=first;
 assert(mos_data_image_unpin(&copied)==-EINVAL&&image.pins==&second);
 assert(mos_data_image_retire(&image)==-EBUSY&&image.phase==MOS_DATA_IMAGE_READY&&!unmaps&&!frees);
 assert(mos_data_image_pin(&image,&first)==-EBUSY);
 assert(!mos_data_image_unpin(&first)&&image.pins==&second&&!second.next);
 assert(mos_data_image_unpin(&first)==-EINVAL);
 assert(!mos_data_image_unpin(&second)&&!image.pins);
 /* Restore initial state through the SAME save/restore transport. Only
  * running state and its moving pooled spare change; unrelated cells stay. */
 /* The actual activation first Moves state to VRAM. CPU view must fail,
  * but the generation-bearing mapped region remains a valid CE operand. */
 resident_tier=1;resident.tier=1;
 struct mos_data_view gpu_region;
 assert(mos_data_image_view(&image,0x10000,16,&gpu_region)==-EINVAL);
 assert(!mos_data_image_region(&image,0x10000,16,&gpu_region)&&!gpu_region.cpu);
 struct mos_checkpoint_image_copy initial={0};reset();
 assert(!mos_checkpoint_running_plan(&shape,0,regions,32,&region_count,&payload));
 assert(!mos_checkpoint_image_copy_start(&initial,&image,&channel,regions,region_count,
  0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io));
 job=initial.copy;complete();assert(mos_checkpoint_image_copy_poll(&initial)==1&&!image.pins);
 gdn[0]=99;dead[0]=11;pooled[0]=33;pooled[2]=29;
 assert(!mos_checkpoint_image_copy_start(&initial,&image,&channel,regions,region_count,
  0x20000,sizeof(packed),MOS_CHECKPOINT_RESTORE,&io));
 job=initial.copy;complete();assert(mos_checkpoint_image_copy_poll(&initial)==1&&!image.pins);
 assert(!gdn[0]&&!dead[0]&&!pooled[0]&&pooled[2]==29);
 reset();
 assert(!mos_checkpoint_running_plan(&shape,0,regions,32,&region_count,&payload));
 assert(regions[3].mirror==q.pooled); /* version0 moving spare */
 assert(!mos_checkpoint_running_plan(&shape,9,regions,32,&region_count,&payload));
 struct mos_checkpoint_image_copy copy={0};reset();
 resident.object.generation=6;
 assert(mos_checkpoint_image_copy_start(&copy,&image,&channel,regions,region_count,0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io)==-EINVAL);
 assert(!image.pins&&!copy.pin.image&&!posts);resident.object.generation=7;
 assert(!mos_checkpoint_image_copy_start(&copy,&image,&channel,regions,region_count,0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io));
 assert(image.pins==&copy.pin&&copy.copy.ticket==1&&!mos_checkpoint_image_copy_poll(&copy));
 assert(mos_data_image_retire(&image)==-EBUSY&&!unmaps&&!frees);
 mos_checkpoint_image_copy_cancel(&copy);
 assert(!mos_checkpoint_image_copy_poll(&copy)&&image.pins==&copy.pin);
 release_word=io.value;
 assert(mos_checkpoint_image_copy_poll(&copy)==-ECANCELED&&!copy.pin.image&&!image.pins);
 reset();post_error=2;
 assert(mos_checkpoint_image_copy_start(&copy,&image,&channel,regions,region_count,0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io)==-EIO);
 assert(copy.copy.ticket==1&&image.pins==&copy.pin&&mos_data_image_retire(&image)==-EBUSY);
 release_word=io.value;assert(mos_checkpoint_image_copy_poll(&copy)==-EIO&&!image.pins);
 reset();u64 original=regions[0].offset;regions[0].offset=4;
 assert(mos_checkpoint_image_copy_start(&copy,&image,&channel,regions,region_count,0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io)==-EINVAL);
 assert(!posts&&!image.pins);regions[0].offset=original;
 assert(!mos_checkpoint_image_copy_start(&copy,&image,&channel,regions,region_count,0x20000,sizeof(packed),MOS_CHECKPOINT_SAVE,&io));
 poll_error=1;assert(mos_checkpoint_image_copy_poll(&copy)==-EIO&&image.pins==&copy.pin);
 poll_error=0;release_word=io.value;assert(mos_checkpoint_image_copy_poll(&copy)==-EIO&&!image.pins);

 /* The versioned state transaction refreshes BOTH current tables with the
  * existing child before copying the complete logical main/draft payload. */
 struct mos_checkpoint_q8 pools[2]={
  {0x40000,0x50000,0x60000,0x70000,0x15000,NULL,3,4,4,2,64,2,4,9,0,0x16000},
  {0x22000,0x23000,0x24000,0x25000,0,NULL,3,4,4,2,64,0,0,0,1,0x17000}};
 struct mos_checkpoint_layout layout={shape,pools,2};
 struct mos_committed_version version={4,9,{5,6},1,0};
 struct mos_checkpoint_state_copy state={0};
 /* Same per-version layout/bind used by the provider: metadata, current maps,
  * descriptors, commands, release and complete payload in ONE mapped Object. */
 struct mos_checkpoint_schema_workspace space={0,2*sizeof(struct mos_checkpoint_q8),
  2*sizeof(struct mos_checkpoint_q8)+32*sizeof(struct mos_checkpoint_region),32,2,24,6488};
 struct mos_checkpoint_frame_layout frame;
 assert(sizeof(frame)==104&&!mos_checkpoint_frame_layout(&space,&frame));
 assert(frame.bytes==sizeof(frame_ram)&&frame.copy_capacity>=64);
 struct mos_checkpoint_state_input input;
 assert(!mos_checkpoint_frame_bind(&frame,frame_ram,0xb0000,sizeof(frame_ram),&input));
 struct mos_checkpoint_state_input before_input=input;
 assert(mos_checkpoint_frame_bind(&frame,frame_ram,0xb0000,frame.bytes-1,&input)==-EINVAL);
 assert(mos_checkpoint_frame_bind(&frame,frame_ram,1ULL<<40,frame.bytes,&input)==-EINVAL);
 assert(mos_checkpoint_frame_bind(&frame,frame_ram+1,0xb0000,frame.bytes,&input)==-EINVAL);
 assert(!memcmp(&input,&before_input,sizeof(input)));
 struct mos_checkpoint_frame_layout before_frame=frame;
 space.bytes++;assert(mos_checkpoint_frame_layout(&space,&frame)==-EINVAL);
 assert(!memcmp(&frame,&before_frame,sizeof(frame)));space.bytes--;
 space.payload_bytes=UINT64_MAX-3;assert(mos_checkpoint_frame_layout(&space,&frame)<0);
 assert(!memcmp(&frame,&before_frame,sizeof(frame)));space.payload_bytes=6488;
 /* Actual 8K Image's worst-fragmented prefix needs more metadata runs
  * than one 21-bit native packet. Querying its RAM envelope must still work;
  * the actual coalesced plan determines whether a copy fits that packet. */
 struct mos_checkpoint_schema_workspace maximum={0,13*sizeof(struct mos_checkpoint_q8),
  13*sizeof(struct mos_checkpoint_q8)+106510*sizeof(struct mos_checkpoint_region),106510,13,106496,268435456};
 struct mos_checkpoint_frame_layout largest;
 assert(!mos_checkpoint_frame_layout(&maximum,&largest));
 assert(largest.space.region_capacity==106510&&largest.copy_capacity<2*106510);
 assert(largest.command_capacity<(1U<<21)&&largest.bytes>maximum.payload_bytes);
 input.image=&image;input.channel=&channel;input.layout=layout;input.version=&version;
 input.direction=MOS_CHECKPOINT_SAVE;
 reset();
 for(unsigned i=0;i<sizeof(key);i++) {key[i]=i%251;value[i]=i%239;draft_key[i]=i%233;draft_value[i]=i%229;}
 for(unsigned i=0;i<sizeof(key_scale);i++){key_scale[i]=i;value_scale[i]=i+99;draft_ks[i]=i+11;draft_vs[i]=i+19;}
 u8 saved_key[2048],saved_value[2048],saved_draft_key[2048],saved_draft_value[2048];
 u8 saved_ks[64],saved_vs[64],saved_draft_ks[64],saved_draft_vs[64];
 memcpy(saved_ks,key_scale,sizeof(saved_ks));memcpy(saved_vs,value_scale,sizeof(saved_vs));
 memcpy(saved_draft_ks,draft_ks,sizeof(saved_draft_ks));memcpy(saved_draft_vs,draft_vs,sizeof(saved_draft_vs));
 memcpy(saved_key,key,sizeof(key));memcpy(saved_value,value,sizeof(value));
 memcpy(saved_draft_key,draft_key,sizeof(draft_key));memcpy(saved_draft_value,draft_value,sizeof(draft_value));
 int main_before[3],draft_before[3];
 memcpy(main_before,gpu_pages,sizeof(main_before));memcpy(draft_before,gpu_draft_pages,sizeof(draft_before));
 assert(!mos_checkpoint_state_copy_start(&state,&input)&&state.phase==1&&image.pins);
 assert(!mos_checkpoint_state_copy_poll(&state)&&posts==1);
 assert(mos_data_image_retire(&image)==-EBUSY);
 job=state.transfer.copy;complete();
 assert(!mos_checkpoint_state_copy_poll(&state)&&state.phase==2&&posts==2&&image.pins);
 assert(!memcmp(input.maps_cpu,gpu_pages,sizeof(gpu_pages)));
 assert(state.layout.positional[0].page_table==input.maps_cpu&&state.version.position==9);
 assert(mos_data_image_retire(&image)==-EBUSY);
 job=state.transfer.copy;complete();
 assert(mos_checkpoint_state_copy_poll(&state)==1&&!image.pins&&state.payload_bytes==6488);
 assert(mos_checkpoint_state_copy_poll(&state)==1);
 /* Restore scatters into the destination's NEW maps, including draft,
  * instead of reusing either activation maps or the SAVE map readback. */
 gpu_pages[0]=1;gpu_pages[1]=3;gpu_pages[2]=0;
 gpu_draft_pages[0]=2;gpu_draft_pages[1]=0;gpu_draft_pages[2]=3;
 memset(key,0xa5,sizeof(key));memset(value,0xa5,sizeof(value));
 memset(draft_key,0xa5,sizeof(draft_key));memset(draft_value,0xa5,sizeof(draft_value));
 input.direction=MOS_CHECKPOINT_RESTORE;
 assert(!mos_checkpoint_state_copy_start(&state,&input)&&state.phase==1);
 job=state.transfer.copy;complete();assert(!mos_checkpoint_state_copy_poll(&state)&&state.phase==2);
 job=state.transfer.copy;complete();assert(mos_checkpoint_state_copy_poll(&state)==1&&!image.pins);
 for(unsigned i=0;i<3;i++) {
  assert(!memcmp(key+gpu_pages[i]*512,saved_key+main_before[i]*512,512));
  assert(!memcmp(value+gpu_pages[i]*512,saved_value+main_before[i]*512,512));
  assert(!memcmp(draft_key+gpu_draft_pages[i]*512,saved_draft_key+draft_before[i]*512,512));
  assert(!memcmp(draft_value+gpu_draft_pages[i]*512,saved_draft_value+draft_before[i]*512,512));
  assert(!memcmp(key_scale+gpu_pages[i]*16,saved_ks+main_before[i]*16,16));
  assert(!memcmp(value_scale+gpu_pages[i]*16,saved_vs+main_before[i]*16,16));
  assert(!memcmp(draft_ks+gpu_draft_pages[i]*16,saved_draft_ks+draft_before[i]*16,16));
  assert(!memcmp(draft_vs+gpu_draft_pages[i]*16,saved_draft_vs+draft_before[i]*16,16));
 }
 /* Source Commit changes and cancellation never start/publish payload. */
 reset();state=(struct mos_checkpoint_state_copy){0};input.direction=MOS_CHECKPOINT_SAVE;
 assert(!mos_checkpoint_state_copy_start(&state,&input));
 version.epoch++;job=state.transfer.copy;complete();
 assert(mos_checkpoint_state_copy_poll(&state)==-ESTALE&&!image.pins&&posts==1);
 reset();state=(struct mos_checkpoint_state_copy){0};
 assert(!mos_checkpoint_state_copy_start(&state,&input));
 mos_checkpoint_state_copy_cancel(&state);assert(!mos_checkpoint_state_copy_poll(&state)&&image.pins);
 job=state.transfer.copy;complete();
 assert(mos_checkpoint_state_copy_poll(&state)==-ECANCELED&&!image.pins&&posts==1);
 reset();state=(struct mos_checkpoint_state_copy){0};
 assert(!mos_checkpoint_state_copy_start(&state,&input));
 job=state.transfer.copy;complete();assert(!mos_checkpoint_state_copy_poll(&state)&&state.phase==2);
 version.history[1]++;job=state.transfer.copy;complete();
 assert(mos_checkpoint_state_copy_poll(&state)==-ESTALE&&!image.pins&&posts==2);
 reset();state=(struct mos_checkpoint_state_copy){0};
 version.valid=0;assert(mos_checkpoint_state_copy_start(&state,&input)==-EINVAL&&!posts);
 version.valid=1;version.history[0]=-1;
 assert(mos_checkpoint_state_copy_start(&state,&input)==-EINVAL&&!posts);
 version.history[0]=5;
 /* Version zero restores use this SAME transaction without positional cells. */
 version.position=0;version.history[0]=version.history[1]=-1;
 input.snapshot=0x20000;input.snapshot_bytes=sizeof(packed);input.direction=MOS_CHECKPOINT_RESTORE;
 assert(!mos_checkpoint_state_copy_start(&state,&input)&&state.phase==2&&posts==1);
 job=state.transfer.copy;complete();
 assert(mos_checkpoint_state_copy_poll(&state)==1&&state.payload_bytes==136&&!image.pins);

 /* The production Rust owner, not a second host loop: actual channel and
  * Copy child fences precede all SAVE/RESTORE/initialized Commit publication. */
 struct mos_checkpoint_publication publication={0};u32 owner_phase=1;int owner_error=0;
 struct mos_committed_version owner_version={3,11,{8,9},1,0};
 struct owner_test owner={.input=&input,.target=&owner_version,.kind=2,.busy=1};
 reset();state=(struct mos_checkpoint_state_copy){0};
 assert(!mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0)&&owner_phase==1&&!posts);
 assert(!mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0)&&owner_phase==2);
 assert(!mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0)&&owner_phase==3&&posts==1);
 assert(owner_version.position==11&&!owner.notifications&&!owner.puts);
 assert(!mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0));
 job=state.transfer.copy;complete();
 assert(mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0)==1);
 assert(!owner_phase&&!owner_error&&owner_version.epoch==4&&!owner_version.position&&owner.notifications==1&&owner.puts==1);
 assert(mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,1)==1&&owner.notifications==1);
 // Positive SAVE publication needs BOTH map and payload fences.
 reset();state=(struct mos_checkpoint_state_copy){0};owner_phase=1;
 assert(!mos_checkpoint_frame_bind(&frame,frame_ram,0xb0000,sizeof(frame_ram),&input));
 version=(struct mos_committed_version){31,9,{5,6},1,0};
 input.image=&image;input.channel=&channel;input.layout=layout;input.version=&version;input.direction=MOS_CHECKPOINT_SAVE;
 owner_version=(struct mos_committed_version){0};owner=(struct owner_test){.input=&input,.target=&owner_version,.kind=0};
 assert(!mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0));
 assert(!mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0)&&posts==1);
 assert(!owner_version.valid&&!owner.notifications);
 job=state.transfer.copy;complete();
 assert(!mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0)&&posts==2);
 assert(!owner_version.valid&&!owner.notifications&&!owner.puts);
 job=state.transfer.copy;complete();
 assert(mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0)==1);
 assert(!memcmp(&owner_version,&version,sizeof(version))&&owner.notifications==1&&owner.puts==1);
 // Stale source and inconsistent publication operands retain the owner;
 // no release/notification or mutation of a previously published Version.
 struct mos_committed_version previous_publication=owner_version;
 reset();state=(struct mos_checkpoint_state_copy){0};owner_phase=1;owner.gets=owner.puts=owner.notifications=0;
 assert(!mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0));
 assert(!mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0));
 version.epoch++;job=state.transfer.copy;complete();
 assert(mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0)==-ESTALE);
 assert(owner_phase==3&&owner_error==-ESTALE&&!owner.notifications&&!owner.puts&&!memcmp(&owner_version,&previous_publication,sizeof(owner_version)));
 reset();state=(struct mos_checkpoint_state_copy){0};owner_phase=1;owner_error=0;owner.kind=2;
 assert(!mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0));
 assert(mos_checkpoint_state_owner_poll(&state,&publication,&owner_phase,&owner_error,&owner,&owner_ports,0)==-EINVAL&&!posts);

 /* Typed bank projection: two independent address deltas, distinct real
  * Data Image Object generations, main+draft PTEs and full KV/scales. */
 struct mos_data_image original_image=image;
 struct mos_data_bank slot_banks[6];struct mos_program_alias slot_aliases[6];
 struct mos_program_resident slot_residents[6];struct mos_program_mapping slot_maps[6];
 const u64 slot_va[6]={0x10000,0x20000,0x1000000,0x1400000,0x2000000,0x2800000};
 const u32 slot_gen[6]={7,31,47,61,73,89};
 for(unsigned i=0;i<6;i++) {
  slot_banks[i]=(struct mos_data_bank){.bytes=i%2?0x60000:0x10000};
  slot_aliases[i]=(struct mos_program_alias){.bank=i,.va=slot_va[i]};
  slot_residents[i]=(struct mos_program_resident){.object={123,3+i,slot_gen[i]},.allocated=1,.tier=1};
  slot_maps[i]=(struct mos_program_mapping){.lease=100+i,.ticket=99+i};
 }
 struct mos_data_source slot_source={.banks=slot_banks,.aliases=slot_aliases,.count=6,.maps=6};
 image=(struct mos_data_image){.source=&slot_source,.banks=slot_residents,.maps=slot_maps,.phase=MOS_DATA_IMAGE_READY};
 u64 slot_rows[]={0x10000,0x10000,0x1000000,0x2000000,0x60000,0x20000,0x1400000,0x2800000};
 struct mos_checkpoint_bank selected={slot_rows,sizeof(slot_rows),3,2,1,0};
 for(unsigned i=0;i<sizeof(slot_bytes[0]);i++)slot_bytes[0][i]=i%251;
 memset(slot_bytes[1],0xa5,sizeof(slot_bytes[1]));
 const int src_main[]={2,0,1},src_draft[]={1,2,0},dest_main[]={1,3,0},dest_draft[]={2,0,3};
 memcpy(slot_bytes[0]+0x6000,src_main,sizeof(src_main));memcpy(slot_bytes[0]+0x7000,src_draft,sizeof(src_draft));
 memcpy(slot_bytes[1]+0x6000,dest_main,sizeof(dest_main));memcpy(slot_bytes[1]+0x7000,dest_draft,sizeof(dest_draft));
 static u8 saved_slot[sizeof(slot_bytes[0])];memcpy(saved_slot,slot_bytes[0],sizeof(saved_slot));
 version=(struct mos_committed_version){19,9,{5,6},1,0};reset();state=(struct mos_checkpoint_state_copy){0};
 assert(!mos_checkpoint_frame_bind(&frame,frame_ram,0xb0000,sizeof(frame_ram),&input));
 input.image=&image;input.channel=&channel;input.layout=layout;input.version=&version;input.direction=MOS_CHECKPOINT_SAVE;input.bank=selected;
 canonical_accesses=0;
 assert(!mos_checkpoint_state_copy_start(&state,&input)&&image.pins&&state.phase==1);
 assert(mos_data_image_retire(&image)==-EBUSY);
 job=state.transfer.copy;complete();assert(!mos_checkpoint_state_copy_poll(&state)&&state.phase==2);
 assert(!memcmp(input.maps_cpu,src_main,sizeof(src_main))&&!memcmp((u8 *)input.maps_cpu+sizeof(src_main),src_draft,sizeof(src_draft)));
 job=state.transfer.copy;complete();assert(mos_checkpoint_state_copy_poll(&state)==1&&!image.pins&&state.payload_bytes==6488);
 selected.selected=2;input.bank=selected;input.direction=MOS_CHECKPOINT_RESTORE;
 assert(!mos_checkpoint_state_copy_start(&state,&input)&&state.phase==1);
 job=state.transfer.copy;complete();assert(!mos_checkpoint_state_copy_poll(&state)&&state.phase==2);
 assert(!memcmp(input.maps_cpu,dest_main,sizeof(dest_main))&&!memcmp((u8 *)input.maps_cpu+sizeof(dest_main),dest_draft,sizeof(dest_draft)));
 job=state.transfer.copy;complete();assert(mos_checkpoint_state_copy_poll(&state)==1&&!image.pins);
 struct mos_checkpoint_region expected[32];u32 expected_n=0;u64 expected_bytes=0;
 assert(!mos_checkpoint_state_plan(&state.layout,version.position,expected,32,&expected_n,&expected_bytes));
 assert(!mos_checkpoint_bank_project(&selected,expected,expected_n));
 for(unsigned i=0;i<expected_n;i++) {
  const struct mos_checkpoint_region *r=expected+i;
  assert(!memcmp(mapped(r->address,r->bytes),frame_ram+frame.payload+r->offset,r->bytes));
  if(r->mirror)assert(!memcmp(mapped(r->mirror,r->bytes),frame_ram+frame.payload+r->offset,r->bytes));
 }
 assert(!memcmp(slot_bytes[0],saved_slot,sizeof(saved_slot))&&!canonical_accesses);
 // A stale selected Object generation after readback must never post payload.
 reset();state=(struct mos_checkpoint_state_copy){0};input.direction=MOS_CHECKPOINT_SAVE;input.bank.selected=1;
 assert(!mos_checkpoint_state_copy_start(&state,&input));slot_residents[3].object.generation--;
 job=state.transfer.copy;complete();assert(mos_checkpoint_state_copy_poll(&state)==-EINVAL&&posts==1&&!image.pins);
 slot_residents[3].object.generation++;
 reset();state=(struct mos_checkpoint_state_copy){0};input.bank.selected=3;
 assert(mos_checkpoint_state_copy_start(&state,&input)==-EINVAL&&!posts&&!image.pins);
 image=original_image;input.bank=(struct mos_checkpoint_bank){0};

 /* Only after the exact data fence can normal unmap/MMU/lease/free run. */
 int rc=0;for(unsigned n=0;n<16&&!rc;n++)rc=mos_data_image_retire(&image);
 assert(rc==1&&unmaps==1&&returns==1&&frees==1&&generation==8&&!image.phase);
 struct mos_data_pin empty={0};assert(mos_data_image_pin(&image,&empty)==-EBUSY);
 /* Unknown publication with no ticket retains the parent's real generation
  * indefinitely for recovery, rather than permitting a free/reuse. */
 resident=(struct mos_program_resident){.object={123,3,8},.allocated=1};
 mapping=(struct mos_program_mapping){.lease=100,.ticket=99};
 image=(struct mos_data_image){.source=&source,.banks=&resident,.maps=&mapping,.phase=MOS_DATA_IMAGE_READY};
 state=(struct mos_checkpoint_state_copy){0};reset();unknown_post=1;
 version=(struct mos_committed_version){9,9,{5,6},1,0};
 input.snapshot=0x90000;input.snapshot_bytes=sizeof(state_snapshot);input.direction=MOS_CHECKPOINT_SAVE;
 assert(mos_checkpoint_state_copy_start(&state,&input)==-EIO);
 assert(state.transfer.copy.phase==MOS_CHECKPOINT_COPY_UNKNOWN&&image.pins==&state.transfer.pin);
 assert(mos_checkpoint_state_copy_poll(&state)==-EIO&&mos_data_image_retire(&image)==-EBUSY&&frees==1);
 return 0;
}
