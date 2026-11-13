/* SPDX-License-Identifier: MIT */
/* CPU source-selection and lifetime fixture. No GPU performance evidence. */
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "../gpu-native/native.h"
#define MOS_STRATA_GPU 1
#define MOS_STRATA_RAM 2
#define PF_STAGE_GROUP 32
#define PF_SEM_C 16
#define PF_WAIT_NS 100
struct mos_strata_residency {u32 flags,readers;u64 ram_gpu_va;};
struct format {u32 blob_bytes;};
struct mos_strata_tier_image {u32 layers,experts;const struct format *formats;};
struct joint_object {u64 bytes,va,map;void *cpu;};
struct prefill_path {u32 use_cc;u64 ring_stride;struct {u64 ring;} buf;struct joint_object push,cpush;};
struct joint_owner {struct {struct {const struct mos_strata_tier_image *image;struct mos_strata_residency *residency;} tier;} instance;struct prefill_path prefill;struct mos_native_channel copy_channel;u32 ram_banks;struct joint_object expert_ram[2];};
static u32 logs,posts,builds,polled,mode;
static u64 bytes_seen;
static u64 role_now_ns(void) {static u64 tick;return ++tick;}
static void role_pause(void) {}
static int mos_role_gpu_mapping_granule(u64 map) {assert(map==1);return 2<<20;}
static void fixture_log(const char *format,...) {(void)format;logs++;}
#define pr_info fixture_log
#include "copy-engine-expert-probe.h"
static u32 push[32],cpush[1024];
static struct mos_strata_residency rows[12][40];
static struct format formats[12];
static struct mos_strata_tier_image image={12,40,formats};
int mos_native_dma_batch_pushbuffer(const struct mos_native_dma *c,size_t n,u32 *out,size_t cap,size_t *words) {
    assert(n==32 && out==cpush && cap==1024);builds++;bytes_seen=0;
    for(u32 i=0;i<n;i++) {
        /* Expert0 has a GPU home and must not enter this RAM-only batch. */
        assert(c[i].source==0x100000000ULL+(u64)(i+1)*4096);
        assert(c[i].destination==0x200000000ULL+(u64)i*8192 && c[i].bytes==4096);
        assert(rows[10][i+1].readers==1);bytes_seen+=c[i].bytes;
    }
    *words=358;
    for(size_t i=0;i<*words;i++)out[i]=0x04000182;
    return 0;
}
int mos_native_post(struct mos_native_channel *c,u64 address,u32 words,u32 *release,u32 value,u64 *ticket) {
    assert(c->aliases.token==0x400d0003 && address==0x300000 && words==358);
    assert(release==push+4 && value==1);
    if(mode==4) {
        assert((cpush[10]&3)==2); /* retain first non-pipelined drain */
        assert((cpush[21]&3)==((posts&1)?1U:2U));
        assert(cpush[357]==0x04000182); /* final SYS release untouched */
    }
    posts++;
    if(mode==1)return -EIO;
    *ticket=posts;return 0;
}
int mos_native_poll(struct mos_native_channel *c,u64 ticket) {
    assert(c->aliases.token==0x400d0003 && ticket==posts);polled++;
    if(mode==2)return 0;
    if(mode==3)return -EIO;
    return 1;
}
int main(int argc,char **argv) {
    (void)&mos_ce_flash_expert_method_probe;
    if(argc>1)mode=(u32)atoi(argv[1]);
    struct joint_owner o={0};
    for(u32 l=0;l<12;l++)formats[l].blob_bytes=4096;
    for(u32 e=0;e<40;e++)rows[10][e]=(struct mos_strata_residency){MOS_STRATA_RAM,0,0x100000000ULL+(u64)e*4096};
    rows[10][0].flags|=MOS_STRATA_GPU;
    o.instance.tier.image=&image;o.instance.tier.residency=rows[0];
    o.prefill.use_cc=1;o.prefill.ring_stride=8192;o.prefill.buf.ring=0x200000000ULL;
    o.prefill.push=(struct joint_object){sizeof(push),0x200000,0,push};
    o.prefill.cpush=(struct joint_object){sizeof(cpush),0x300000,0,cpush};
    o.copy_channel.aliases.token=0x400d0003;o.ram_banks=1;
    o.expert_ram[0]=(struct joint_object){40*4096,0x100000000ULL,1,NULL};
    int rc=mode==4?mos_ce_flash_expert_method_probe(&o):mos_ce_flash_expert_probe(&o);
    assert(builds==(mode==4?4U:1U) && bytes_seen==32*4096 && logs>=34);
    if(!mode || mode==4) {
        assert(!rc && posts==(mode==4?4U:2U) && polled==posts);
        for(u32 e=0;e<40;e++)assert(!rows[10][e].readers);
    } else if(mode==1) {
        assert(rc==-EIO && posts==1 && !polled);
        for(u32 e=0;e<40;e++)assert(!rows[10][e].readers);
    } else {
        assert(rc==(mode==2?-ETIMEDOUT:-EIO) && posts==1 && polled);
        for(u32 e=1;e<=32;e++)assert(rows[10][e].readers==1);
        assert(mos_ce_flash_expert_probe(&o)==-EBUSY && posts==1);
    }
    return 0;
}
