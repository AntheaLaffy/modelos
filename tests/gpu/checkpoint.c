/* SPDX-License-Identifier: MIT */
/* CPU transport fixture over the real Rust DMA encoder and channel ABI.
 * Completing the fixture copies opaque CPU bytes, never GPU arithmetic. */
#include <assert.h>
#include "../../os/mem/state/checkpoint.h"
#include <errno.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "../../os/dev/gpu/checkpoint.h"
int real_native_post(struct mos_native_channel *,u64,u32,u32 *,u32,u64 *);
int real_native_poll(struct mos_native_channel *,u64);
static struct mos_native_channel channel;
static u64 fifo[4];static u32 userd[64],doorbell[64];
static struct mos_checkpoint_copy job;
static struct mos_native_dma copies[64];static u32 commands[1024],release_word;
static struct mos_checkpoint_copy_io io={copies,64,commands,1024,0x2000,0x3000,&release_word,7};
static u32 gdn[16],ple[9],tail[6],dead[2],position,pooled[18];static u8 packed[136];
static u8 frame_ram[16384] __attribute__((aligned(4096)));
static u8 key[2048],value[2048],key_scale[64],value_scale[64],whole[3320];
static u8 draft_key[2048],draft_value[2048],draft_ks[64],draft_vs[64],state_snapshot[6504];
static struct mos_checkpoint_qsa q={0x12000,0x13000,0x14000,0x15000,32,9};
static struct mos_checkpoint_shape shape={0x10000,32,0x11000,sizeof(ple),2,1,2,4,&q};
static struct mos_checkpoint_region regions[32];static u32 region_count;static u64 payload;
static unsigned posts,busy,post_error,unknown_post,poll_error;
static int gpu_pages[3]={2,0,1},gpu_draft_pages[3]={1,2,0},read_maps[6];
int mos_native_post(struct mos_native_channel *c,u64 push,u32 words,u32 *release,u32 value,u64 *ticket)
{
 posts++;if(busy)return -EBUSY;if(post_error==1)return -EIO;
 if(unknown_post)return 0;
 int rc=real_native_post(c,push,words,release,value,ticket);
 return !rc&&post_error==2?-EIO:rc;
}
int mos_native_poll(struct mos_native_channel *c,u64 ticket)
{return poll_error?-EIO:real_native_poll(c,ticket);}
#ifdef CHECKPOINT_SLOT_FIXTURE
static u8 slot_bytes[2][0x70000];static unsigned canonical_accesses;
#endif
static void *mapped(u64 a,u32 n)
{
#ifdef CHECKPOINT_SLOT_FIXTURE
 const u64 base[2][2]={{0x1000000,0x1400000},{0x2000000,0x2800000}};
 for(unsigned slot=0;slot<2;slot++)for(unsigned r=0;r<2;r++) {
  u64 length=r?0x60000:0x10000;
  if(a>=base[slot][r]&&a-base[slot][r]<=length&&n<=length-(a-base[slot][r]))
   return slot_bytes[slot]+(r?0x10000:0)+a-base[slot][r];
 }
 if(a>=0x10000&&a<0x80000)canonical_accesses++;
#endif
 struct {u64 va;void *cpu;size_t bytes;} maps[]={
  {0x10000,gdn,sizeof(gdn)},{0x11000,ple,sizeof(ple)},{0x12000,tail,sizeof(tail)},
  {0x13000,dead,sizeof(dead)},{0x14000,&position,4},{0x15000,pooled,sizeof(pooled)},
  {0x20000,packed,sizeof(packed)},{0x40000,key,sizeof(key)},{0x50000,value,sizeof(value)},
  {0x60000,key_scale,sizeof(key_scale)},{0x70000,value_scale,sizeof(value_scale)},
  {0x80000,whole,sizeof(whole)},{0x16000,gpu_pages,sizeof(gpu_pages)},
  {0x17000,gpu_draft_pages,sizeof(gpu_draft_pages)},{0x19000,read_maps,sizeof(read_maps)},
  {0x22000,draft_key,sizeof(draft_key)},{0x23000,draft_value,sizeof(draft_value)},
  {0x24000,draft_ks,sizeof(draft_ks)},{0x25000,draft_vs,sizeof(draft_vs)},
  {0x90000,state_snapshot,sizeof(state_snapshot)},{0xb0000,frame_ram,sizeof(frame_ram)}};
 for(unsigned i=0;i<sizeof(maps)/sizeof(*maps);i++)if(a>=maps[i].va&&
    a-maps[i].va<=maps[i].bytes&&n<=maps[i].bytes-(a-maps[i].va))
  return (u8 *)maps[i].cpu+(a-maps[i].va);
 assert(0);return NULL;
}
static void complete(void)
{
 assert(job.ticket&&job.words==job.copies*11+6);
 for(unsigned i=0;i<job.copies;i++) {
  u32 *c=job.io.commands+i*11;
  assert(c[1]==0xcab5&&c[2]==0x20048000+0x400/4&&c[8]);
  assert((c[10]&3)==(i?1:2)); /* independent following transfers pipeline */
  u64 from=((u64)c[3]<<32)|c[4],to=((u64)c[5]<<32)|c[6];
  memcpy(mapped(to,c[8]),mapped(from,c[8]),c[8]);
 }
 u32 *f=job.io.commands+job.copies*11;
 assert(f[1]==0&&f[2]==job.io.release&&f[3]==job.io.value);
 assert(f[5]==((1U<<26)|(1U<<2)|(1U<<3))); /* one actual SYS flush */
 *job.io.release_cpu=f[3];
}
static int start(enum mos_checkpoint_direction direction)
{return mos_checkpoint_copy_start(&job,&channel,regions,region_count,0x20000,sizeof(packed),direction,&io);}
static void reset(void)
{
 memset(&channel,0,sizeof(channel));memset(userd,0,sizeof(userd));
 struct mos_native_channel_aliases a={fifo,4,userd,sizeof(userd),doorbell,sizeof(doorbell),3};
 assert(!mos_native_channel_init(&channel,&a));
 memset(&job,0,sizeof(job));posts=busy=post_error=unknown_post=poll_error=0;release_word=99;
}
int main(void)
{
 assert(!mos_checkpoint_running_plan(&shape,9,regions,8,&region_count,&payload));
 assert(region_count==5&&payload==136&&regions[3].mirror==0x15010);
 for(unsigned i=0;i<16;i++)gdn[i]=100+i;
 for(unsigned i=0;i<9;i++)ple[i]=200+i;
 for(unsigned i=0;i<6;i++)tail[i]=300+i;
 dead[0]=401;dead[1]=402;position=2;memset(pooled,0x55,sizeof(pooled));
 reset();assert(!start(MOS_CHECKPOINT_SAVE)&&posts==1&&job.ticket==1&&job.copies==5);
 assert(job.payload_bytes==136&&job.transfer_bytes==136&&!job.completed_bytes);
 assert(release_word==~7U&&!mos_checkpoint_copy_poll(&job));
 assert(start(MOS_CHECKPOINT_RESTORE)==-EBUSY);
 complete();assert(mos_checkpoint_copy_poll(&job)==1&&job.completed_bytes==136&&!job.ticket);
 assert(mos_checkpoint_copy_poll(&job)==1&&posts==1);
 memset(gdn,0,sizeof(gdn));memset(ple,0,sizeof(ple));memset(tail,0,sizeof(tail));
 memset(dead,0,sizeof(dead));position=0;
 assert(!start(MOS_CHECKPOINT_RESTORE)&&job.copies==6&&job.transfer_bytes==144);
 assert(job.ticket==2&&!job.completed_bytes&&!mos_checkpoint_copy_poll(&job));
 complete();assert(mos_checkpoint_copy_poll(&job)==1&&job.completed_bytes==144);
 assert(gdn[0]==100&&gdn[15]==115&&ple[8]==208&&tail[5]==305&&dead[1]==402&&position==2);
 assert(pooled[4]==401&&pooled[5]==402&&pooled[3]==0x55555555&&pooled[6]==0x55555555);
 /* Full validation precedes mutation, even for an error at the last region. */
 struct mos_checkpoint_copy saved=job;u32 before[1024];memcpy(before,commands,sizeof(before));
 u64 original=regions[4].address;regions[4].address=io.release;
 assert(start(MOS_CHECKPOINT_SAVE)==-EINVAL&&posts==2);
 assert(!memcmp(&saved,&job,sizeof(job))&&!memcmp(before,commands,sizeof(before)));
 regions[4].address=original;io.command_capacity=60;
 assert(start(MOS_CHECKPOINT_SAVE)==-ENOSPC&&posts==2);io.command_capacity=1024;
 struct mos_native_dma *original_copies=io.copies;io.copies=(void *)regions;
 assert(start(MOS_CHECKPOINT_SAVE)==-EINVAL&&posts==2);io.copies=original_copies;
 original=regions[3].mirror;regions[3].mirror=regions[0].address;
 assert(start(MOS_CHECKPOINT_SAVE)==-EINVAL&&posts==2);regions[3].mirror=original;
 assert(mos_checkpoint_copy_start(&job,&channel,regions,region_count,0x10000,payload,
  MOS_CHECKPOINT_SAVE,&io)==-EINVAL&&posts==2);
 assert(!memcmp(&saved,&job,sizeof(job))&&!memcmp(before,commands,sizeof(before)));
 /* A busy post stays owner-pollable, without resetting the release word. */
 reset();busy=1;assert(!start(MOS_CHECKPOINT_SAVE)&&!job.ticket&&release_word==99);
 assert(job.phase==MOS_CHECKPOINT_COPY_POST&&!mos_checkpoint_copy_poll(&job)&&posts==2);
 busy=0;assert(!mos_checkpoint_copy_poll(&job)&&job.ticket&&posts==3);
 complete();assert(mos_checkpoint_copy_poll(&job)==1);
 reset();busy=1;assert(!start(MOS_CHECKPOINT_SAVE));mos_checkpoint_copy_cancel(&job);
 assert(mos_checkpoint_copy_poll(&job)==-ECANCELED&&!job.ticket&&posts==1&&!job.completed_bytes);
 /* A posted cancel drains the whole batch and never publishes success. */
 reset();assert(!start(MOS_CHECKPOINT_RESTORE));mos_checkpoint_copy_cancel(&job);
 assert(!mos_checkpoint_copy_poll(&job)&&job.ticket&&!job.completed_bytes);
 complete();assert(mos_checkpoint_copy_poll(&job)==-ECANCELED&&!job.ticket&&job.completed_bytes==144);
 /* Uncertain publication and failed polls retain the SAME exact ticket. */
 reset();post_error=2;assert(start(MOS_CHECKPOINT_SAVE)==-EIO&&job.ticket==1);
 assert(start(MOS_CHECKPOINT_SAVE)==-EBUSY&&!mos_checkpoint_copy_poll(&job));
 complete();assert(mos_checkpoint_copy_poll(&job)==-EIO&&!job.ticket&&posts==1);
 reset();assert(!start(MOS_CHECKPOINT_SAVE));poll_error=1;
 assert(mos_checkpoint_copy_poll(&job)==-EIO&&job.ticket==1&&!job.completed_bytes);
 assert(start(MOS_CHECKPOINT_SAVE)==-EBUSY);poll_error=0;complete();
 assert(mos_checkpoint_copy_poll(&job)==-EIO&&!job.ticket&&posts==1);
 reset();post_error=1;assert(start(MOS_CHECKPOINT_SAVE)==-EIO&&!job.ticket&&!job.completed_bytes);
 assert(job.phase==MOS_CHECKPOINT_COPY_DONE&&mos_checkpoint_copy_poll(&job)==-EIO);
 reset();unknown_post=1;assert(start(MOS_CHECKPOINT_SAVE)==-EIO&&!job.ticket);
 assert(job.phase==MOS_CHECKPOINT_COPY_UNKNOWN&&start(MOS_CHECKPOINT_SAVE)==-EBUSY);
 mos_checkpoint_copy_cancel(&job);assert(mos_checkpoint_copy_poll(&job)==-EIO&&posts==1);
 /* Large opaque regions split on actual encoder limits, not u32 truncation.
  * No payload/GPU execution is simulated for this descriptor-only check. */
 reset();struct mos_checkpoint_region large={0x100000000ULL,(4ULL<<30)+12,0,0,0,0};
 assert(!mos_checkpoint_copy_start(&job,&channel,&large,1,0x1000000000ULL,large.bytes,
  MOS_CHECKPOINT_SAVE,&io)&&job.copies==5&&job.words==61);
 assert(copies[0].bytes==(1U<<30)&&copies[3].bytes==(1U<<30)&&copies[4].bytes==12);
 assert(copies[4].source==large.address+(4ULL<<30));
 assert(copies[4].destination==0x1000000000ULL+(4ULL<<30));
 mos_checkpoint_copy_cancel(&job);release_word=io.value;
 assert(mos_checkpoint_copy_poll(&job)==-ECANCELED&&job.completed_bytes==large.bytes);
 /* Compose positional and running plans. The completed pooled prefix ends
  * exactly where DEAD's restore-only spare begins. A new private bank map
  * can scatter the canonical payload differently without changing its key. */
 reset();int pages[]={2,0,1};struct mos_checkpoint_q8 kv={0x40000,0x50000,0x60000,0x70000,0x15000,
  pages,3,4,4,2,64,2,4,9,0,0};
 for(unsigned i=0;i<sizeof(key);i++){key[i]=i%251;value[i]=i%239;}
 for(unsigned i=0;i<sizeof(key_scale);i++){key_scale[i]=i;value_scale[i]=i+99;}
 u8 saved_key[2048],saved_value[2048],saved_scale[64],saved_vscale[64];
 memcpy(saved_key,key,sizeof(key));memcpy(saved_value,value,sizeof(value));
 memcpy(saved_scale,key_scale,sizeof(key_scale));memcpy(saved_vscale,value_scale,sizeof(value_scale));
 assert(!mos_checkpoint_running_plan(&shape,9,regions,32,&region_count,&payload));
 u32 pos_count;u64 pos_bytes;
 assert(!mos_checkpoint_q8_plan(&kv,9,regions+region_count,32-region_count,&pos_count,&pos_bytes));
 for(unsigned i=0;i<pos_count;i++)regions[region_count+i].offset+=payload;
 region_count+=pos_count;
 assert(payload+pos_bytes==sizeof(whole));
 assert(!mos_checkpoint_copy_start(&job,&channel,regions,region_count,0x80000,sizeof(whole),MOS_CHECKPOINT_SAVE,&io));
 complete();assert(mos_checkpoint_copy_poll(&job)==1);
 memset(key,0xa5,sizeof(key));memset(value,0xa5,sizeof(value));
 memset(key_scale,0xa5,sizeof(key_scale));memset(value_scale,0xa5,sizeof(value_scale));
 memset(gdn,0,sizeof(gdn));memset(pooled,0xa5,sizeof(pooled));
 pages[0]=1;pages[1]=3;pages[2]=0;
 assert(!mos_checkpoint_running_plan(&shape,9,regions,32,&region_count,&payload));
 assert(!mos_checkpoint_q8_plan(&kv,9,regions+region_count,32-region_count,&pos_count,&pos_bytes));
 for(unsigned i=0;i<pos_count;i++)regions[region_count+i].offset+=payload;
 region_count+=pos_count;
 assert(!mos_checkpoint_copy_start(&job,&channel,regions,region_count,0x80000,sizeof(whole),MOS_CHECKPOINT_RESTORE,&io));
 complete();assert(mos_checkpoint_copy_poll(&job)==1);
 int old_pages[]={2,0,1};
 for(unsigned i=0;i<3;i++){
  assert(!memcmp(key+pages[i]*512,saved_key+old_pages[i]*512,512));
  assert(!memcmp(value+pages[i]*512,saved_value+old_pages[i]*512,512));
  assert(!memcmp(key_scale+pages[i]*16,saved_scale+old_pages[i]*16,16));
  assert(!memcmp(value_scale+pages[i]*16,saved_vscale+old_pages[i]*16,16));
 }
 assert(gdn[0]==100&&pooled[0]==0x55555555&&pooled[4]==401&&pooled[5]==402&&pooled[6]==0xa5a5a5a5);
 /* Source table operands -> SAME CE -> independent CPU maps, published only
  * at that transfer's real ticket fence. No assumed identity or CPU-map read. */
 reset();struct mos_checkpoint_q8 pools[2]={kv,kv};
 pools[0].page_table=NULL;pools[0].layer=0;pools[0].page_table_va=0x16000;
 pools[1].page_table=NULL;pools[1].layer=1;pools[1].page_table_va=0x17000;
 struct mos_checkpoint_layout layout={shape,pools,2};
 assert(!mos_checkpoint_map_plan(&layout,regions,32,&region_count,&payload));
 assert(region_count==2&&payload==sizeof(read_maps));
 memset(read_maps,0,sizeof(read_maps));
 assert(!mos_checkpoint_copy_start(&job,&channel,regions,region_count,0x19000,sizeof(read_maps),MOS_CHECKPOINT_SAVE,&io));
 assert(!mos_checkpoint_copy_poll(&job)&&!read_maps[0]);
 complete();assert(mos_checkpoint_copy_poll(&job)==1);
 assert(!memcmp(read_maps,gpu_pages,sizeof(gpu_pages))&&!memcmp(read_maps+3,gpu_draft_pages,sizeof(gpu_draft_pages)));
 struct mos_checkpoint_q8 bound[2];struct mos_checkpoint_layout current;
 assert(!mos_checkpoint_maps_bind(&layout,read_maps,sizeof(read_maps),bound,2,&current));
 assert(current.positional==bound&&bound[0].page_table==read_maps&&bound[1].page_table==read_maps+3);
 assert(bound[0].page_table[0]==2&&bound[1].page_table[0]==1&&bound[1].page_table_va==0x17000);


 return 0;
}
