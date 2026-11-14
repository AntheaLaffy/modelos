/* SPDX-License-Identifier: MIT */
/* Actual model adapters + Rust snapshot/mapping/frame. Only model copy fences
 * and physical RAM/MMU/Disk transport are emulated; no second provider loop. */
#include <assert.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <errno.h>
#include <stdarg.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "serve/offload/model.h"
struct joint_owner {u32 load_phase,state_phase;struct {u32 phase;} execution;
 struct {struct mos_committed_version version;} instance;
 const void *load_raw;u64 load_raw_bytes;struct mos_strata_checkpoint *state_target;bool busy;};
static bool joint_drafting(const struct joint_owner *o){(void)o;return false;}
static void log_sink(const char *format,...){(void)format;}
#define pr_info(...) log_sink(__VA_ARGS__)
int mos_image_directory_state(const void *raw,u64 n,struct mos_image_text_source *out){
 assert(raw&&n);*out=(struct mos_image_text_source){.offset=0,.bytes=n};return 0;
}
static u8 *ram,*disk_frame;static u64 extent;static int reply,maps,unmaps,frees,leases,tier,move_reply,move_target,copy_reply,posts;
int mos_role_ram_alloc(u32 kind,u64 n,u64 align,struct mos_object_id *id){assert(kind==4&&align==4096&&!ram);ram=aligned_alloc(4096,n);assert(ram);extent=n;*id=(struct mos_object_id){9,3,7};return 0;}
void *mos_owner_ram_address(struct mos_object_id id,u64 n){assert(id.generation==7&&n==extent);return ram;}
int mos_role_object_location(struct mos_object_id id,u64 *p,u64 *n,u32 *out_tier){assert(id.generation==7);*p=(uintptr_t)ram;*n=extent;*out_tier=ram?0:2;return 0;}
int mos_role_object_free(struct mos_object_id id){assert(id.generation==7);frees++;free(ram);ram=NULL;return 0;}
int mos_role_gpu_va_acquire(u64 n,u64 align,u64 *lease,u64 *va){assert(n==extent&&align==4096);*lease=++leases;*va=0x10000000ULL*leases;return 0;}
int mos_role_gpu_va_release(u64 lease){assert(lease==(u64)leases);return 0;}
int mos_role_gpu_map(struct mos_object_id id,u64 va,u64 *ticket){assert(id.generation==7&&va==0x10000000ULL*leases);*ticket=91;maps++;return 0;}
int mos_role_gpu_unmap(u64 ticket){assert(ticket==91);unmaps++;reply=0;return 0;}
int mos_role_gpu_poll(u64 ticket){assert(ticket==91);return reply;}
int mos_role_cache_move_post(struct mos_object_id id,u32 target,u64 *ticket){assert(id.generation==7&&target!=(u32)tier);move_target=target;move_reply=0;*ticket=73;return 0;}
int mos_role_cache_move_poll(u64 ticket,int *result){
 assert(ticket==73);if(!move_reply)return 0;
 if(move_target==2){assert(ram);disk_frame=malloc(extent);assert(disk_frame);memcpy(disk_frame,ram,extent);free(ram);ram=NULL;tier=2;}
 else{assert(disk_frame&&!ram);ram=aligned_alloc(4096,extent);assert(ram);memcpy(ram,disk_frame,extent);free(disk_frame);disk_frame=NULL;tier=0;}
 *result=0;return 1;
}
int mos_strata_model_checkpoint_describe(void *model,struct mos_committed_version *v,struct mos_checkpoint_schema_workspace *space){
 struct joint_owner *o=model;*v=o->instance.version;return mos_checkpoint_schema_workspace(o->load_raw,o->load_raw_bytes,0,v->position,space);
}
int mos_strata_model_checkpoint_post(void *model,struct mos_strata_checkpoint *target){
 struct joint_owner *o=model;if(o->busy)return -EBUSY;assert(!o->state_phase);o->state_target=target;o->state_phase=1;posts++;return 0;
}
int mos_strata_model_state_poll(void *model){
 struct joint_owner *o=model;assert(o->state_phase);if(copy_reply!=1)return copy_reply;
 struct mos_strata_checkpoint *cp=o->state_target;
 if(!cp->copy.direction)memset(ram+cp->copy.snapshot-0x10000000ULL*leases,0x5a,cp->copy.snapshot_bytes);
 o->state_phase=0;return 1;
}
/* ACTUAL_MODEL_ADAPTERS */
static u8 *read_file(const char *path,u64 *n){FILE*f=fopen(path,"rb");assert(f);assert(!fseek(f,0,SEEK_END));*n=ftell(f);rewind(f);u8 *p=malloc(*n);assert(p&&fread(p,*n,1,f)==1);fclose(f);return p;}
int main(int argc,char **argv){
 assert(argc==2);u64 n;u8 *schema=read_file(argv[1],&n);
 assert(!mos_snapshot_provider_bytes(0)&&!mos_snapshot_provider_bytes(UINT64_MAX));
 u64 descriptor_bytes=mos_snapshot_provider_bytes(sizeof(struct mos_strata_checkpoint));assert(descriptor_bytes>sizeof(struct mos_strata_checkpoint));
 void *snap=calloc(1,descriptor_bytes);assert(snap);
 struct joint_owner old={.load_phase=10,.load_raw=schema,.load_raw_bytes=n,.instance.version={4,9,{5,6},1,0}};
 assert(!snapshot_post_port(&old,snap));struct mos_prefix_snapshot_info info;
 assert(mos_snapshot_provider_info(snap,&info)==-EINVAL&&maps==1);
 assert(!mos_snapshot_provider_poll(&old,snap)&&posts==0);
 old.instance.version.epoch++;reply=1;assert(mos_snapshot_provider_poll(&old,snap)==-ESTALE&&posts==0&&!frees);
 old.instance.version.epoch--;assert(mos_snapshot_provider_poll(&old,snap)==-ESTALE);
 assert(!mos_snapshot_provider_retire(&old,snap)&&!frees);reply=1;
 for(int i=0;i<8&&!frees;i++)assert(mos_snapshot_provider_retire(&old,snap)>=0);
 assert(frees==1);free(snap);snap=calloc(1,descriptor_bytes);assert(snap);
 assert(!snapshot_post_port(&old,snap));reply=1;old.busy=true;
 assert(!mos_snapshot_provider_poll(&old,snap)&&posts==0);old.busy=false;
 assert(!mos_snapshot_provider_poll(&old,snap)&&posts==1&&old.state_phase==1);
 assert(!mos_snapshot_provider_poll(&old,snap)&&mos_snapshot_provider_info(snap,&info)==-EINVAL);
 copy_reply=1;assert(mos_snapshot_provider_poll(&old,snap)==1&&!mos_snapshot_provider_info(snap,&info));
 assert(info.consumed==9&&info.backing_bytes==extent&&info.payload_bytes);
 struct mos_strata_checkpoint *cp=old.state_target;struct mos_committed_version saved=cp->version;
 u64 old_snapshot=cp->copy.snapshot,old_push=cp->copy.io.push;
 old.execution.phase=1;int unmaps_before=unmaps;assert(mos_snapshot_provider_suspend(&old,snap,0)==-EBUSY&&unmaps==unmaps_before);old.execution.phase=0;
 assert(!mos_snapshot_provider_suspend(&old,snap,0));assert(!mos_snapshot_provider_suspend(&old,snap,0)&&ram&&frees==1);reply=1;
 int rc=0;for(int i=0;i<8&&rc==0;i++)rc=mos_snapshot_provider_suspend(&old,snap,0);assert(rc==1&&ram&&frees==1);
 memset(&old,0xa5,sizeof(old));struct joint_owner replacement={.load_phase=10,.load_raw=schema,.load_raw_bytes=n,.instance.version={30,2,{1,2},1,0}};
 int before=maps;schema[n-1]^=1;assert(mos_snapshot_provider_resume(&replacement,snap)==-ESTALE&&maps==before);schema[n-1]^=1;
 reply=0;assert(!mos_snapshot_provider_resume(&replacement,snap)&&maps==before+1&&cp->copy.snapshot==old_snapshot);
 assert(!mos_snapshot_provider_resume(&replacement,snap)&&mos_snapshot_provider_info(snap,&info)==-EINVAL);reply=1;
 assert(mos_snapshot_provider_resume(&replacement,snap)==1);
 assert(!mos_snapshot_provider_restore(&replacement,snap)&&cp->copy.snapshot!=old_snapshot&&cp->copy.io.push!=old_push);
 assert(!memcmp(&saved,&cp->version,sizeof(saved)));copy_reply=0;
 assert(!mos_snapshot_provider_poll(&replacement,snap)&&mos_snapshot_provider_retire(&replacement,snap)==-EBUSY&&frees==1);
 copy_reply=1;assert(mos_snapshot_provider_poll(&replacement,snap)==1);
 for(u64 i=0;i<cp->copy.snapshot_bytes;i++)assert(ram[cp->copy.snapshot-0x10000000ULL*leases+i]==0x5a);
 assert(!mos_snapshot_provider_suspend(&replacement,snap,2));reply=1;rc=0;
 for(int i=0;i<8&&move_target!=2;i++)assert(!mos_snapshot_provider_suspend(&replacement,snap,2));
 assert(move_target==2&&ram&&mos_snapshot_provider_retire(&replacement,snap)==-EBUSY);
 assert(!mos_snapshot_provider_suspend(&replacement,snap,2));move_reply=1;assert(mos_snapshot_provider_suspend(&replacement,snap,2)==1&&!ram);
 assert(!memcmp(&saved,&cp->version,sizeof(saved)));
 assert(!mos_snapshot_provider_resume(&replacement,snap)&&move_target==0&&!ram);
 assert(!mos_snapshot_provider_resume(&replacement,snap)&&!ram);move_reply=1;reply=0;
 assert(!mos_snapshot_provider_resume(&replacement,snap)&&ram);reply=1;assert(mos_snapshot_provider_resume(&replacement,snap)==1);
 assert(!mos_snapshot_provider_restore(&replacement,snap));assert(mos_snapshot_provider_poll(&replacement,snap)==1);
 assert(!memcmp(&saved,&cp->version,sizeof(saved)));
 for(u64 i=0;i<cp->copy.snapshot_bytes;i++)assert(ram[cp->copy.snapshot-0x10000000ULL*leases+i]==0x5a);
 assert(!mos_snapshot_provider_retire(&replacement,snap)&&frees==1);reply=1;rc=0;
 for(int i=0;i<8&&rc==0;i++)rc=mos_snapshot_provider_retire(&replacement,snap);assert(rc==1&&frees==2&&!ram);
 free(snap);free(schema);return 0;
}
