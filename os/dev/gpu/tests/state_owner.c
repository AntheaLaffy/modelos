/* SPDX-License-Identifier: MIT */
/* Native transport/Data Image fixture plus the ACTUAL model adapter bodies.
 * Only model-field storage/channel admission is emulated. No second owner loop. */
#define CHECKPOINT_IMAGE_MAIN image_fixture_main
#include "checkpoint_image.c"
#undef CHECKPOINT_IMAGE_MAIN
#include "../../../../serve/offload/model.h"
struct joint_owner {
 struct {struct mos_committed_version version;} instance;
 struct mos_strata_checkpoint *state_target;
 struct mos_committed_version state_initial_version;
 struct mos_checkpoint_q8 *state_q8;u32 state_q8_capacity;
 struct mos_checkpoint_region *state_regions;u32 state_regions_capacity;
 struct {u64 va,bytes;} state_base;
 struct mos_checkpoint_layout state_layout;struct mos_data_image *load_data;
 struct mos_native_channel channel;struct mos_checkpoint_state_copy state_move;
 struct mos_checkpoint_publication state_publication;
 u32 state_phase;int state_error;bool state_initial,context_current;
 struct {bool slot_windows;} policy;u64 state_epoch;
 u32 channel_busy,channel_gets,channel_puts;
};
static int joint_channel_get(struct joint_owner *o){o->channel_gets++;if(o->channel_busy){o->channel_busy--;return -EBUSY;}return 0;}
static int joint_channel_put(struct joint_owner *o){o->channel_puts++;assert(!image.pins);return 0;}
static struct mos_checkpoint_copy_io joint_state_copy_io(struct joint_owner *o){(void)o;return io;}
#define FLASH_API
static void fixture_log(const char *format,...){(void)format;}
#define pr_info(...) fixture_log(__VA_ARGS__)
/* ACTUAL_MODEL_ADAPTER */
int main(void){
 struct mos_data_bank bank={.bytes=sizeof(bank_bytes)};
 struct mos_program_alias alias={.bank=0,.va=0x10000};
 struct mos_data_source source={.banks=&bank,.aliases=&alias,.count=1,.maps=1};
 struct mos_program_resident resident={.object={123,3,7},.allocated=1,.tier=1};
 struct mos_program_mapping mapping={.lease=100,.ticket=99};resident_tier=1;
 image=(struct mos_data_image){.source=&source,.banks=&resident,.maps=&mapping,.phase=MOS_DATA_IMAGE_READY};
 reset();struct mos_checkpoint_image_copy initial={0};
 assert(!mos_checkpoint_running_plan(&shape,0,regions,32,&region_count,&payload));
 assert(!mos_checkpoint_image_copy_start(&initial,&image,&channel,regions,region_count,0x20000,sizeof(packed),0,&io));
 job=initial.copy;complete();assert(mos_checkpoint_image_copy_poll(&initial)==1);
 reset();struct joint_owner o={.instance.version={3,11,{8,9},1,0},.state_initial_version={1,0,{-1,-1},1,0},
  .state_regions=regions,.state_regions_capacity=32,.state_base={0x20000,sizeof(packed)},
  .state_layout={shape,NULL,0},.load_data=&image,.channel=channel,.state_phase=1,.state_epoch=8,.channel_busy=1};
 assert(mos_strata_model_state_poll(NULL)==-EINVAL);
 assert(!mos_strata_model_state_poll(&o)&&o.state_phase==1&&!posts);
 assert(!mos_strata_model_state_poll(&o)&&o.state_phase==2);
 assert(!mos_strata_model_state_poll(&o)&&o.state_phase==3&&posts==1);
 assert(o.instance.version.epoch==3&&o.instance.version.position==11&&!o.state_initial&&!o.channel_puts);
 job=o.state_move.transfer.copy;complete();assert(mos_strata_model_state_poll(&o)==1);
 assert(o.instance.version.epoch==4&&!o.instance.version.position&&o.state_initial&&o.state_epoch==9&&o.channel_puts==1);
 assert(mos_strata_model_state_poll(&o)==1&&o.channel_puts==1);
 // Save publishes exactly the frozen actual source record after the fence.
 struct mos_strata_checkpoint target={.copy={.snapshot=0x20000,.snapshot_bytes=sizeof(packed),.regions=regions,.region_capacity=32,.io=io,.direction=0}};
 reset();o.channel=channel;o.state_move=(struct mos_checkpoint_state_copy){0};o.state_target=&target;o.state_phase=1;o.state_error=0;
 assert(!mos_strata_model_state_poll(&o));assert(!mos_strata_model_state_poll(&o)&&posts==1&&!target.version.valid);
 job=o.state_move.transfer.copy;complete();assert(mos_strata_model_state_poll(&o)==1);
 assert(!memcmp(&target.version,&o.instance.version,sizeof(target.version)));
 // Restore consumes saved version; only the destination epoch changes.
 reset();o.channel=channel;o.state_move=(struct mos_checkpoint_state_copy){0};o.state_phase=1;
 o.instance.version.epoch=20;o.instance.version.position=7;o.instance.version.history[0]=11;o.instance.version.history[1]=12;
 o.context_current=true;o.policy.slot_windows=true;target.copy.direction=1;
 struct mos_committed_version frozen=target.version;
 assert(!mos_strata_model_state_poll(&o));assert(!mos_strata_model_state_poll(&o)&&posts==1&&o.instance.version.position==7);
 job=o.state_move.transfer.copy;complete();assert(mos_strata_model_state_poll(&o)==1);
 assert(o.instance.version.epoch==21&&!o.instance.version.position&&!o.context_current&&!o.state_initial&&!o.policy.slot_windows);
 assert(!memcmp(&target.version,&frozen,sizeof(frozen)));
 // A stale source never publishes saved bytes or releases the owner.
 reset();o.channel=channel;o.state_move=(struct mos_checkpoint_state_copy){0};o.state_phase=1;target.copy.direction=0;
 u32 puts=o.channel_puts;assert(!mos_strata_model_state_poll(&o));assert(!mos_strata_model_state_poll(&o));
 o.instance.version.epoch++;job=o.state_move.transfer.copy;complete();
 assert(mos_strata_model_state_poll(&o)==-ESTALE&&o.state_error==-ESTALE&&o.state_phase==3&&o.channel_puts==puts);
 assert(!memcmp(&target.version,&frozen,sizeof(frozen)));
 return 0;
}
