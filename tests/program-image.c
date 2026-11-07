/* SPDX-License-Identifier: MIT */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
typedef uint64_t u64;typedef uint32_t u32;
#include "serve/offload/program-image.c"
static unsigned char source[8192],object[2][4096];
static unsigned allocations,freed,put,released,leases,unmapped,source_ready,ready,fail_map,uncertain;
int role_image_source_restore_post(u32 slot){assert(slot==6);return 0;}
int role_image_source_restore_poll(u32 slot){assert(slot==6);return source_ready?1:0;}
int mos_offload_image_location(u32 slot,u64 *a,u64 *b){assert(slot==6);*a=0;*b=8192;return -16;}
int role_image_source_acquire(u32 slot,struct mos_object_id *id,u64 *bytes){assert(slot==6&&source_ready);*id=(struct mos_object_id){1,2,1};*bytes=8192;return 0;}
int role_image_source_put(u32 slot){assert(slot==6);put++;return 0;}
int role_image_source_release(u32 slot){assert(slot==6&&put);released++;return 0;}
void *mos_owner_ram_address(struct mos_object_id id,u64 need){assert(need<=8192);return id.slot==2?source:object[id.slot];}
int mos_role_ram_alloc(u32 kind,u64 bytes,u64 alignment,struct mos_object_id *id){assert(kind==4&&bytes==4096&&alignment==4096&&allocations<2);*id=(struct mos_object_id){1,allocations++,1};return 0;}
int mos_role_gpu_va_acquire_at(u64 va,u64 bytes,u64 *ticket){assert(va>=0x7fa500000000ULL&&bytes==4096);*ticket=++leases;return 0;}
int mos_role_gpu_map(struct mos_object_id id,u64 va,u64 *ticket){(void)va;if(fail_map)return uncertain?-5:-11;*ticket=100+id.slot;return 0;}
int mos_role_gpu_poll(u64 ticket){assert(ticket>=100);return ready?1:0;}
int mos_role_gpu_unmap(u64 ticket){assert(ticket>=100);unmapped++;return 0;}
int mos_role_gpu_va_release(u64 ticket){assert(ticket&&leases);leases--;return 0;}
int mos_role_object_free(struct mos_object_id id){assert(id.slot<2&&!leases);freed++;return 0;}
static const struct mos_program_bank banksrc[]={{0,4096,0,1},{4096,4096,1,1}};
static const struct mos_program_alias aliases[]={{0,0,0x7fa500000000ULL},{1,0,0x7fa500001000ULL}};
static const struct mos_program_source descriptor={8192,banksrc,aliases,2,2};
static void run(int failure,int unknown) {
 struct mos_program_image image={0};struct mos_program_resident banks[2]={0};struct mos_program_mapping maps[2]={0};
 allocations=freed=put=released=leases=unmapped=source_ready=ready=0;fail_map=failure;uncertain=unknown;
 assert(mos_program_image_start(&image,&descriptor,6,banks,1,maps,2)==-22);
 assert(mos_program_image_start(&image,&descriptor,6,banks,2,maps,2)==0);
 assert(mos_program_image_poll(&image)==0);assert(mos_program_image_poll(&image)==0);
 assert(!allocations&&!put);source_ready=1;
 int rc=0;
 for(unsigned n=0;n<1000&&!rc;n++) {
  rc=mos_program_image_poll(&image);
  if(image.phase==MOS_PROGRAM_MAPPING&&!ready){assert(!put&&!freed);assert(mos_program_image_retire(&image)==-16);ready=1;}
 }
 if(!failure) {
  assert(rc==1&&allocations==2&&put==1&&released==1&&leases==2);
  assert(!memcmp(source,object[0],4096)&&!memcmp(source+4096,object[1],4096));
 } else assert(rc==(unknown?-5:-11));
 if(unknown){assert(mos_program_image_retire(&image)==-5);assert(!freed&&!put&&leases==1);return;}
 ready=0;rc=mos_program_image_retire(&image);assert(rc==0);
 if(image.phase==MOS_PROGRAM_UNMAPPING){assert(mos_program_image_retire(&image)==0);assert(!freed);ready=1;}
 for(unsigned n=0;n<1000&&!rc;n++){ready=1;rc=mos_program_image_retire(&image);}
 assert(rc==1&&freed==allocations&&!leases&&put==1&&released==1);
}
int main(void){for(unsigned i=0;i<8192;i++)source[i]=(unsigned char)(i*7+3);run(0,0);run(1,0);run(1,1);return 0;}
