/* SPDX-License-Identifier: MIT */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
typedef uint64_t u64;typedef uint32_t u32;
static uint64_t role_pa(const void *a){return (uintptr_t)a;}
#include "serve/offload/data-input.c"
#include "serve/offload/data-image.c"
static unsigned char raw[4096],objects[2][2<<20];
static unsigned allocated,freed,leases,unmapped,ready,fail,unknown,copied;
static unsigned expected_bytes=4096,expected_alignment[2]={4096,4096};
static int (*task)(void *,mos_u32);static void *context;
int mos_offload_image_reserve_into(mos_u32 a,mos_u64 b,mos_u64 c,mos_u64 d){(void)a;(void)b;(void)c;(void)d;abort();}
int mos_offload_image_post(mos_u32 a){(void)a;abort();}
int mos_offload_image_poll(void){abort();}
int mos_offload_coordinator_post(int (*fn)(void *,mos_u32),void *opaque,mos_u64 *ticket){task=fn;context=opaque;*ticket=1;return 0;}
int mos_offload_coordinator_poll(mos_u64 ticket){assert(ticket==1);if(!ready)return 0;int rc=task(context,0);assert(!rc);copied++;return 1;}
int mos_role_ram_alloc(u32 kind,u64 bytes,u64 alignment,struct mos_object_id *id){assert(!kind&&bytes==expected_bytes&&allocated<2&&alignment==expected_alignment[allocated]);*id=(struct mos_object_id){1,allocated++,1};return 0;}
void *mos_owner_ram_address(struct mos_object_id id,u64 bytes){assert(id.slot<2&&bytes==expected_bytes);return objects[id.slot];}
int mos_role_object_location(struct mos_object_id id,u64 *physical,u64 *bytes,u32 *tier){
 if(id.namespace!=1||id.slot>=allocated||id.generation!=1)return -22;
 *physical=(uintptr_t)objects[id.slot];*bytes=expected_bytes;*tier=0;return 0;}
int mos_role_gpu_va_acquire_at(u64 va,u64 bytes,u64 *ticket){assert(va>=0x7fa600000000ULL&&bytes==expected_bytes);*ticket=++leases;return 0;}
int mos_role_gpu_map(struct mos_object_id id,u64 va,u64 *ticket){(void)va;assert(copied==id.slot+1&&!memcmp(objects[id.slot]+17,raw+3,3000));if(fail&&id.slot==1)return unknown?-5:-11;*ticket=100+id.slot;return 0;}
int mos_role_gpu_poll(u64 ticket){assert(ticket>=100);return ready?1:0;}
int mos_role_gpu_unmap(u64 ticket){assert(ticket>=100);unmapped++;return 0;}
int mos_role_gpu_va_release(u64 ticket){assert(ticket&&leases);leases--;return 0;}
int mos_role_object_free(struct mos_object_id id){assert(id.slot<2&&!leases);freed++;return 0;}
static const struct mos_data_bank banks[]={{4096,0,1,0,1,0},{4096,1,1,1,1,0}};
static const struct mos_data_span spans[]={{17,3000,3,MOS_DATA_RAW,0},{17,3000,3,MOS_DATA_RAW,0}};
static const struct mos_program_alias aliases[]={{0,0,0x7fa600000000ULL},{1,0,0x7fa600001000ULL}};
static const struct mos_data_source source={banks,spans,aliases,4096,0,6000,2,2,2};
static void run(unsigned failure,unsigned uncertain,const struct mos_data_source *input){
 struct mos_data_image image={0};struct mos_program_resident resident[2]={0};struct mos_program_mapping maps[2]={0};
 allocated=freed=leases=unmapped=ready=copied=0;fail=failure;unknown=uncertain;memset(objects,0xa5,sizeof(objects));
 assert(!mos_data_image_start(&image,input,raw,sizeof(raw),7,resident,2,maps,2));
 struct mos_data_view view,poison;memset(&poison,0xa5,sizeof(poison));view=poison;
 assert(mos_data_image_view(&image,input->aliases[0].va,32,&view)==-16&&!memcmp(&view,&poison,sizeof(view)));

 int rc=0;for(unsigned n=0;n<100&&!rc;n++){
  rc=mos_data_image_poll(&image);
  if(image.input.phase==MOS_DATA_CPU_POLL&&!ready){assert(!leases);assert(!mos_data_image_poll(&image));assert(mos_data_image_retire(&image)==-16);ready=1;}
 }
 assert(rc==(failure?(uncertain?-5:-11):1));
 if(!failure){assert(image.initialized_bytes==6000&&image.cpu_ops==2);assert(objects[0][0]==0xa5&&objects[1][expected_bytes-1]==0xa5);}
 if(!failure){
  for(unsigned n=0;n<2;n++){
   mos_u64 va=input->aliases[n].va+17;
   assert(!mos_data_image_view(&image,va,3000,&view));
   assert(view.bank==n&&view.object.slot==n&&view.object.generation==resident[n].object.generation&&view.cpu==objects[n]+17&&view.offset==17&&view.va==va&&view.bytes==3000);
   assert(!memcmp(view.cpu,raw+3,3000));
   assert(!mos_data_image_view(&image,input->aliases[n].va+expected_bytes-16,16,&view));
  }
  view=poison;
  assert(mos_data_image_view(&image,input->aliases[1].va+expected_bytes-16,17,&view)==-22&&!memcmp(&view,&poison,sizeof(view)));
  assert(mos_data_image_view(&image,0x7fa500000000ULL,4,&view)==-2&&!memcmp(&view,&poison,sizeof(view)));
  assert(mos_data_image_view(&image,1ULL<<47,4,&view)==-22&&!memcmp(&view,&poison,sizeof(view)));
  assert(mos_data_image_view(&image,input->aliases[0].va,0,&view)==-22&&!memcmp(&view,&poison,sizeof(view)));
 }
 if(uncertain){assert(mos_data_image_retire(&image)==-5&&!freed&&leases==2);return;}
 ready=0;rc=mos_data_image_retire(&image);assert(!rc);
 if(image.phase==MOS_DATA_IMAGE_UNMAPPING){assert(!mos_data_image_retire(&image)&&!freed);ready=1;}
 for(unsigned n=0;n<100&&!rc;n++){ready=1;rc=mos_data_image_retire(&image);}
 assert(rc==1&&freed==2&&!leases&&unmapped==(failure?1:2));
 view=poison;assert(mos_data_image_view(&image,input->aliases[0].va,32,&view)==-16&&!memcmp(&view,&poison,sizeof(view)));
}
int main(void){
 for(unsigned n=0;n<sizeof(raw);n++)raw[n]=(n*11+7)%251;
 run(0,0,&source);run(1,0,&source);run(1,1,&source);
 const struct mos_data_bank large_banks[]={{2<<20,0,1,0,1,0},{2<<20,1,1,1,1,0}};
 struct mos_program_alias large_aliases[]={{0,0,0x7fa600000000ULL},{1,0,0x7fa600400000ULL}};
 struct mos_data_source large=source;large.banks=large_banks;large.aliases=large_aliases;
 expected_bytes=2<<20;expected_alignment[0]=expected_alignment[1]=2<<20;run(0,0,&large);
 large_aliases[0].va+=4096;expected_alignment[0]=4096;run(0,0,&large);
 return 0;
}
