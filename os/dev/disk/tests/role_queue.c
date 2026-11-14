/* SPDX-License-Identifier: MIT */
/* Device emulation only. All host queue/descriptor/completion functions below
 * are inserted from their production source by the adjacent Python test. */
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;typedef uint16_t u16;typedef uint32_t u32;typedef uint64_t u64;
#define CONFIG_MODELOS_ROLE_BOOT
#include "serve/core/strata-storage.h"
#include "serve/core/block-ring.h"
/* PRODUCTION_GLOBALS */
static u32 offered=(1U<<9), status;
static u16 hardware_available;
static u64 role_tsc_hz=1000000;
static u64 role_tsc(void){static u64 n;return ++n;}
static void role_pause(void){}
static void role_runtime_fault(void){abort();}
static void role_halt(void){abort();}
static void role_puts(const char *s){(void)s;}
static void role_hex(u64 n){(void)n;}
static u64 role_pa(const void *p){return (uintptr_t)p;}
static void *role_va(u64 p){return (void *)(uintptr_t)p;}
static bool role_ram_contains(u64 p,u64 n){return p&&n&&p<=UINT64_MAX-n;}
static u64 mos_role_dma_alloc(u64 n,u64 align){return (uintptr_t)aligned_alloc(align,(n+align-1)&~(align-1));}
static int mos_role_dma_free(u64 p){free(role_va(p));return 0;}
static u8 role_in(u16 port){(void)port;return status;}
static void role_out(u16 port,u8 value){(void)port;status=value;}
static u32 blk_inl(u16 port){if(port==0x100)return offered;if(port==0x114)return 8192;if(port==0x11c)return 256;return 0;}
static u16 blk_inw(u16 port){(void)port;return 32;}
static void blk_outw(u16 port,u16 value){(void)port;(void)value;}
static void blk_outl(u16 port,u32 value){(void)port;(void)value;}
static u32 blk_pci_read(u32 bdf,unsigned offset){if(bdf)return 0;return offset==0?0x10011af4:offset==16?0x101:0;}
static void blk_pci_write(u32 bdf,unsigned offset,u32 value){(void)bdf;(void)offset;(void)value;}
static int role_nvme_open(struct mos_strata_disk *d){(void)d;return -19;}
static int role_nvme_reset(void){return 0;}
static int role_nvme_post(u64 c,u64 s,void *p,unsigned n){(void)c;(void)s;(void)p;(void)n;abort();}
static int role_nvme_poll(struct mos_strata_disk *d,struct mos_strata_disk_completion *u){(void)d;(void)u;abort();}
static struct {unsigned active,peak;} nvme;
/* PRODUCTION_FUNCTIONS */
static u8 backing[8192*512];
static u8 source[1024] __attribute__((aligned(512)));
static u8 target[1024] __attribute__((aligned(512)));
void complete_command(u8 io_status,u32 used_bytes) {
    struct mos_strata_disk *d=&role_vda;
    volatile u16 *available=(void *)(role_disk_ring+d->size*16);
    assert(hardware_available!=available[1]);
    unsigned head=available[2+(hardware_available++%d->size)],slot=head/3;
    struct role_desc *desc=(void *)role_disk_ring;
    u32 type=role_disk_request[slot].type;
    assert(desc[head].flags==1 && desc[head+2].flags==2);
    assert(desc[head+2].bytes==1);
    if(type==4){
        assert(desc[head].next==head+2 && !desc[head+1].bytes);
    } else {
        assert(desc[head].next==head+1 && desc[head+1].next==head+2);
        u64 offset=role_disk_request[slot].sector*512;
        assert(offset+desc[head+1].bytes<=sizeof(backing));
        if(type==1){
            assert(desc[head+1].flags==1);
            if(!io_status)memcpy(backing+offset,role_va(desc[head+1].address),desc[head+1].bytes);
        }else{
            assert(type==0 && desc[head+1].flags==3);
            if(!io_status)memcpy(role_va(desc[head+1].address),backing+offset,desc[head+1].bytes);
        }
    }
    role_disk_status[slot]=io_status;
    volatile u16 *used=(void *)(((u64)(role_disk_ring+d->size*16+6+2*d->size)+4095)&~4095UL);
    volatile struct role_used *entry=(void *)&used[2+4*(d->completed%d->size)];
    *entry=(struct role_used){head,used_bytes};used[1]=d->completed+1;
}
extern void role_adapter_denial(void *);
extern void role_adapter_round_trip(void *,u64,u64);
int main(void) {
    struct mos_strata_disk *disk=NULL;
    assert(!mos_strata_disk_open("model-vda",&disk));
    role_adapter_denial(disk);
    assert(mos_strata_object_write_post(disk,1,role_pa(source),512,512)==-30);
    assert(!disk->available&&!disk->active);
    mos_strata_disk_close(disk);
    offered=(1U<<5)|(1U<<9);
    assert(mos_strata_disk_open("cache-vda",&disk)==-30);
    offered=0;
    assert(mos_strata_disk_open("cache-vda",&disk)==-95);
    assert(mos_strata_disk_open("cache-boot",&disk)==-22);
    offered=(1U<<9);hardware_available=0;
    assert(!mos_strata_disk_open("cache-vda",&disk));
    for(unsigned n=0;n<sizeof(source);n++)source[n]=(u8)(n*17+3);
    memset(backing,0xa7,sizeof(backing));
    assert(mos_strata_object_write_validate(disk,sizeof(backing),512)==-22);
    assert(mos_strata_object_write_validate(disk,UINT64_MAX-511,512)==-22);
    role_adapter_round_trip(disk,role_pa(source),role_pa(target));
    assert(!memcmp(source,target,sizeof(source)));
    for(unsigned n=0;n<512;n++)assert(backing[n]==0xa7);
    for(unsigned n=1536;n<sizeof(backing);n++)assert(backing[n]==0xa7);
    // Malformed completion retains its exact request and DMA operands.
    assert(!mos_strata_object_write_post(disk,99,role_pa(source),2048,512));
    complete_command(0,2);
    struct mos_strata_disk_completion out;
    assert(mos_strata_object_read_poll(disk,&out)==-5 && disk->active==1);
    assert(role_reads[0].active && role_reads[0].cookie==99);
    mos_strata_disk_close(disk);
    return 0;
}
