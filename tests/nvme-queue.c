/* SPDX-License-Identifier: MIT */
/* Exercise the production polled queue with device-written completions. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
#define ROLE_DIRECT_LIMIT (1ULL<<48)
#define ROLE_BLK_READ_MAX (1U<<20)
struct mos_strata_disk { u64 capacity,read_bytes,read_requests;u32 read_limit;bool nvme,open; };
struct mos_strata_disk_completion {u64 cookie;int result;};
static u64 role_tsc_hz=1000000;
static u64 role_tsc(void){static u64 clock;return ++clock;}
static void role_pause(void){}
static void role_runtime_fault(void){abort();}
static void role_puts(const char *s){(void)s;}
static void role_hex(u64 n){(void)n;}
static u64 role_pa(const void *p){return (uintptr_t)p;}
static void *role_va(u64 p){return (void *)(uintptr_t)p;}
static bool role_ram_contains(u64 p,u64 n){return p&&n;}
static void *role_mmio_map(u64 p,u64 n,bool cached){(void)n;(void)cached;return role_va(p);}
static u32 blk_pci_read(u32 bdf,unsigned offset){(void)bdf;(void)offset;return 0;}
static void blk_pci_write(u32 bdf,unsigned offset,u32 value){(void)bdf;(void)offset;(void)value;}
u64 mos_role_dma_alloc(u64 bytes,u64 align){return (uintptr_t)aligned_alloc(align,(bytes+align-1)&~(align-1));}
int mos_role_dma_free(u64 p){free(role_va(p));return 0;}
static int mos_strata_disk_read(struct mos_strata_disk *d,u64 sector,void *p,size_t n){(void)d;(void)sector;(void)p;(void)n;return -5;}
#include "../serve/core/strata-nvme.c"
int main(void)
{
 static u8 registers[8192],data[81920] __attribute__((aligned(4096)));
 struct mos_strata_disk d={.capacity=1U<<20};
 nvme.bar=registers;nvme.stride=4;nvme.nsid=1;nvme.lba_shift=12;nvme.limit=ROLE_BLK_READ_MAX;
 assert(!nv_queue(1,4));
 assert(!nv_alloc(&nvme.prps_dma,(void **)&nvme.prps,4*4096));
 nvme.bounce_stride=nvme.limit+8192;
 assert(!nv_alloc(&nvme.bounce_dma,(void **)&nvme.bounce,4*nvme.bounce_stride));
 assert(!role_nvme_post(101,0,data,16384));
 assert(nvme.q[1].sq[0].prp2==nvme.prps_dma);
 assert(nvme.prps[0]==role_pa(data)+4096&&nvme.prps[2]==role_pa(data)+12288);
 assert(!role_nvme_post(102,513,data+16385,1001));
 assert(!role_nvme_post(103,32768,data+40000,4096));
 assert(role_nvme_post(104,65536,data+50000,512)==-16);
 assert(nvme.active==3&&nvme.peak==3);
 assert(nvme.q[1].sq[1].prp1==nvme.bounce_dma+nvme.bounce_stride);
 memset(nvme.bounce+nvme.bounce_stride+513,0x6d,1001);
 struct mos_strata_disk_completion out;
 /* Slot2 finishes first. Its private staging survives unrelated requests. */
 nvme.q[1].cq[0]=(struct mos_nvme_completion){.head=3,.sq=1,.cid=2,.status=1};
 assert(role_nvme_poll(&d,&out)==1&&out.cookie==102&&!out.result);
 for(unsigned i=0;i<1001;i++)assert(data[16385+i]==0x6d);
 assert(!role_nvme_post(104,65536,data+50000,512));
 nvme.q[1].cq[1]=(struct mos_nvme_completion){.head=0,.sq=1,.cid=1,.status=3};
 assert(role_nvme_poll(&d,&out)==1&&out.cookie==101&&out.result==-5);
 nvme.q[1].cq[2]=(struct mos_nvme_completion){.head=0,.sq=1,.cid=3,.status=1};
 assert(role_nvme_poll(&d,&out)==1&&out.cookie==103&&!out.result);
 nvme.q[1].cq[3]=(struct mos_nvme_completion){.head=0,.sq=1,.cid=2,.status=1};
 assert(role_nvme_poll(&d,&out)==1&&out.cookie==104&&!out.result);
 assert(!nvme.active&&nvme.q[1].phase==0&&nvme.q[1].head==0);
 assert(d.read_bytes==1001+4096+512&&d.read_requests==3);
 assert(!role_nvme_post(105,0,data,512));
 nvme.q[1].cq[0]=(struct mos_nvme_completion){.head=1,.sq=1,.cid=0,.status=0};
 assert(role_nvme_poll(&d,&out)==-5&&nvme.active==1);
 assert(nvme.reads[0].active); /* Unknown completion cannot release DMA. */
 assert(!role_nvme_reset());
 /* Keep all production entry points compiled, including admin/open paths. */
 (void)role_nvme_open;
 puts("NVME_QUEUE_PASS: independent PRPs, depth backpressure, out-of-order cookies, bounce isolation, phase wrap, failed/foreign completion ownership");
 return 0;
}
