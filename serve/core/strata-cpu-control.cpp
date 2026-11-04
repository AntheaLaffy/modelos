// SPDX-License-Identifier: MIT
// Functional Linux control for the identical freestanding production object.
// One real packed expert and a fixed synthetic f32 activation; no LLM rate.
#include "strata-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <fcntl.h>
#include <unistd.h>
#include <immintrin.h>
#include "cpu-probe-data.h"

extern "C" char *mos_strata_getenv(const char *) { return nullptr; }
extern "C" long mos_strata_strtol(const char *s,char **end,int base) { return std::strtol(s,end,base); }
extern "C" int mos_strata_cxa_guard_acquire(unsigned long long *p) {
    for (;;) {
        if (__atomic_load_n(p,__ATOMIC_ACQUIRE)&1) return 0;
        unsigned long long expected=0;
        if (__atomic_compare_exchange_n(p,&expected,256,false,__ATOMIC_ACQUIRE,__ATOMIC_RELAXED))return 1;
        _mm_pause();
    }
}
extern "C" void mos_strata_cxa_guard_release(unsigned long long *p) { __atomic_store_n(p,1,__ATOMIC_RELEASE); }
extern "C" void mos_strata_cxa_guard_abort(unsigned long long *p) { __atomic_store_n(p,0,__ATOMIC_RELEASE); }

static void *allocate(size_t bytes) {
    void *p=nullptr;
    if(posix_memalign(&p,64,bytes))std::abort();
    std::memset(p,0,bytes);return p;
}

int main(int argc,char **argv) {
    #ifdef MOS_PROBE_CASES
    if(argc!=5)return 2;
    unsigned ci=(unsigned)std::strtoul(argv[3],nullptr,10);
    unsigned nt=(unsigned)std::strtoul(argv[4],nullptr,10);
    if(ci>=MOS_PROBE_CASES || (nt!=1 && nt!=8))return 2;
    const auto &f=mos_probe_formats[ci];
#else
    if(argc!=3)return 2;
    unsigned nt=1;
    const auto &f=mos_probe_format;
#endif
    void *blob=allocate(f.blob_bytes);
    int fd=open(argv[1],O_RDONLY);
    if(fd<0)return 3;
    size_t offset=0;
    while(offset<f.blob_bytes) {
        ssize_t n=pread(fd,(char *)blob+offset,f.blob_bytes-offset,(off_t)MOS_PROBE_SECTOR*512+offset);
        if(n<=0)return 4;
        offset+=(size_t)n;
    }
    close(fd);
    float *input=(float *)allocate(sizeof(mos_probe_input));
    std::memcpy(input,mos_probe_input,sizeof(mos_probe_input));
    float *output=(float *)allocate(nt*f.n_embd*sizeof(float));
    size_t astride=(f.act_bytes+63)&~63ULL, hstride=(f.hidden_bytes+63)&~63ULL;
    mos_strata_expert_workspace w={allocate(nt*astride),allocate(nt*hstride),
        (float *)allocate(nt*f.n_ff*sizeof(float)),astride,hstride,f.n_ff*sizeof(float)};
    _mm_setcsr(0x1f80);
    int ret=(f.gu_type==40 && f.down_type==40) ?
        mos_strata_expert_nvfp4(&f,blob,input,nt,output,&w) :
        mos_strata_expert_iq(&f,blob,input,nt,output,&w);
    if(ret)return 5;
    FILE *result=std::fopen(argv[2],"wb");
    if(!result)return 6;
    if(std::fwrite(output,sizeof(float),nt*f.n_embd,result)!=nt*f.n_embd)return 7;
    return std::fclose(result)?8:0;
}
