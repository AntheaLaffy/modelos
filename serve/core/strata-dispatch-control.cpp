// SPDX-License-Identifier: MIT
// Linux functional control for the identical production dispatch/math objects.
#include "strata-dispatch.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <immintrin.h>
#include "strata-tier-data.h"
#include "strata-dispatch-data.h"
extern "C" char *mos_strata_getenv(const char *){return nullptr;}
extern "C" long mos_strata_strtol(const char *s,char **end,int base){return std::strtol(s,end,base);}
extern "C" int mos_strata_cxa_guard_acquire(unsigned long long *p){
    for(;;){if(__atomic_load_n(p,__ATOMIC_ACQUIRE)&1)return 0;
        unsigned long long expected=0;
        if(__atomic_compare_exchange_n(p,&expected,256,false,__ATOMIC_ACQUIRE,__ATOMIC_RELAXED))return 1;
        _mm_pause();}
}
extern "C" void mos_strata_cxa_guard_release(unsigned long long *p){__atomic_store_n(p,1,__ATOMIC_RELEASE);}
extern "C" void mos_strata_cxa_guard_abort(unsigned long long *p){__atomic_store_n(p,0,__ATOMIC_RELEASE);}
static void *allocate(void *,mos_u64 bytes,mos_u64 alignment){
    void *base=std::malloc(bytes+alignment+sizeof(void *));if(!base)return nullptr;
    uintptr_t p=((uintptr_t)base+sizeof(void *)+alignment-1)&~(alignment-1);
    ((void **)p)[-1]=base;return(void *)p;
}
static void release(void *,void *p){if(p)std::free(((void **)p)[-1]);}
static mos_u64 now(void *){timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);return(mos_u64)t.tv_sec*1000000000+t.tv_nsec;}
static void fatal(void *,const char *s){std::fprintf(stderr,"DISPATCH_CONTROL_FATAL %s\n",s);std::abort();}
static int batch(void *,const mos_strata_dispatch_job *jobs,mos_u32 count){
    for(unsigned i=0;i<count;i++){
        const auto &j=jobs[i];auto &f=j.format;
        size_t hidden=(f.hidden_bytes+63)&~63ULL;
        mos_strata_expert_workspace w{};w.hidden_q8_stride=hidden;w.hidden_f32_stride=f.n_ff*4;
        w.hidden_q8=allocate(nullptr,j.tokens*hidden,64);
        w.hidden_f32=(float *)allocate(nullptr,j.tokens*w.hidden_f32_stride,64);
        int ret=mos_strata_expert_iq_quantized(&f,j.blob,j.activation,j.tokens,j.output,&w);
        release(nullptr,w.hidden_q8);release(nullptr,w.hidden_f32);if(ret)return ret;
    }
    return 0;
}
static int tasks(void *,void *context,mos_u32 count,int (*task)(void *,mos_u32)){
 for(unsigned n=0;n<count;n++){int ret=task(context,n);if(ret)return ret;}return 0;
}
static int ram(void *owner,mos_u64 key,mos_u32 allocation,mos_u64 offset,mos_u64 bytes,const void **result){
 (void)key;
    for(const auto &f:mos_dispatch_fixture_spans)
        if(f.allocation==allocation && offset>=f.offset && bytes<=f.bytes && offset-f.offset<=f.bytes-bytes){
            *result=(const char *)owner+f.fixture_offset+offset-f.offset;return 0;}
    return -61;
}
static void published(void *owner){(*(unsigned *)owner)++;}
int main(int argc,char **argv){
    if(argc!=3 && argc!=4)return 2;
    FILE *f=std::fopen(argv[1],"rb");if(!f)return 3;
    void *weights=std::malloc(MOS_DISPATCH_FIXTURE_BYTES);
    if(!weights || std::fread(weights,1,MOS_DISPATCH_FIXTURE_BYTES,f)!=MOS_DISPATCH_FIXTURE_BYTES)return 4;
    std::fclose(f);
    auto *residency=(mos_strata_residency *)std::malloc(sizeof(strata_image_initial));
    mos_strata_tier_instance instance{};
    if(mos_strata_tier_bind(&instance,&strata_tier_image,residency,sizeof(strata_image_initial),weights,ram))return 5;
    auto *input=(float *)std::malloc(sizeof(mos_dispatch_input));std::memcpy(input,mos_dispatch_input,sizeof(mos_dispatch_input));
    auto *output=(float *)std::calloc(1,MOS_DISPATCH_OUTPUT_BYTES);
    mos_strata_dispatch_ops ops{nullptr,allocate,release,now,fatal,batch};
    if(argc==4){if(std::strcmp(argv[3],"rows"))return 2;ops.cpu_tasks=tasks;ops.workers=18;}
    _mm_setcsr(0x1f80);
    auto *runtime=mos_strata_dispatch_create(&instance,&ops);if(!runtime)return 6;
    int ret;
#if MOS_DISPATCH_HAS_PLAN
    void *plan_bytes=std::calloc(1,MOS_DISPATCH_PLAN_BYTES);if(!plan_bytes)return 9;
    unsigned publications=0;mos_strata_dispatch_plan plan{};
    mos_dispatch_plan_bind(&plan,plan_bytes);plan.owner=&publications;
    plan.publish=published;plan.fetch_complete=published;
    ret=mos_strata_dispatch_run(runtime,MOS_DISPATCH_LAYER,input,mos_dispatch_ids,MOS_DISPATCH_TOKENS,10,output,&plan);
    if(!mos_dispatch_plan_matches(plan_bytes) || publications!=2){std::fprintf(stderr,"captured production plan mismatch\n");return 10;}
    std::free(plan_bytes);
#else
    ret=mos_strata_dispatch_cpu(runtime,MOS_DISPATCH_LAYER,input,mos_dispatch_ids,MOS_DISPATCH_TOKENS,10,output);
#endif
    mos_strata_dispatch_destroy(runtime);if(ret)return 7;
    f=std::fopen(argv[2],"wb");if(!f || std::fwrite(output,1,MOS_DISPATCH_OUTPUT_BYTES,f)!=MOS_DISPATCH_OUTPUT_BYTES)return 8;
    std::fclose(f);mos_strata_tier_unbind(&instance);std::free(residency);std::free(input);std::free(output);std::free(weights);return 0;
}
