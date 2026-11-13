/* SPDX-License-Identifier: MIT */
/* CPU command-scheduling fixture; native encoder validation is tested in Rust. */
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <stddef.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "copy-engine-batch.h"
static int rejected;
int mos_native_dma_batch_pushbuffer(const struct mos_native_dma *copies,size_t count,u32 *out,size_t cap,size_t *written)
{
    (void)copies;
    if(rejected)return -EINVAL;
    assert(cap>=11*count+6);
    for(size_t i=0;i<11*count+6;i++)out[i]=0x04000182;
    *written=11*count+6;return 0;
}
int main(void)
{
    struct mos_native_dma c[]={
        {0x1000,0x10000,0x90000,4096,1},
        {0x2000,0x12000,0x90000,4096,1},
        {0x10000,0x14000,0x90000,4096,1}, /* reads first destination */
        {0x4000,0x1000,0x90000,4096,1},  /* overwrites first source */
        {0x5000,0x12000,0x90000,4096,1}, /* overwrites prior destination */
        {0x6000,0x20000,0x90000,4096,1},
    };
    u32 out[128];size_t n=0;
    assert(!mos_ce_dma_batch_pushbuffer(c,6,out,128,&n) && n==72);
    for(size_t i=0;i<n;i++) {
        u32 expected=(i==21 || i==65)?0x04000181:0x04000182;
        assert(out[i]==expected);
    }
    /* Adjacent intervals are disjoint, not false dependencies. */
    c[1].source=c[0].destination+c[0].bytes;
    assert(!mos_ce_dma_batch_pushbuffer(c,2,out,128,&n) && (out[21]&3)==1);
    /* Descriptor rejection changes neither output nor the written count. */
    rejected=1;n=99;out[0]=123;
    assert(mos_ce_dma_batch_pushbuffer(c,2,out,128,&n)==-EINVAL && n==99 && out[0]==123);
    return 0;
}
