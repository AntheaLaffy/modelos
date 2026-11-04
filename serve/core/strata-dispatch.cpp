// SPDX-License-Identifier: MIT
// Host runtime adapters; routing/grouping is compiled from pinned production.
// Arithmetic calls only existing production quantizers and expert kernels.
#include "strata-dispatch.h"
#include "strata/core/expert_source.hpp"
#include "strata/core/foresight_swap.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include <new>
#include <cstdarg>
#include <cstring>
#include <exception>

static const mos_strata_dispatch_ops *mos_active_ops;
[[noreturn]] static void mos_dispatch_fatal(const char *message)
{
    if(mos_active_ops && mos_active_ops->fatal)
        mos_active_ops->fatal(mos_active_ops->owner,message);
    __builtin_trap();
}
static void *mos_allocate(size_t bytes,size_t alignment,bool may_fail=false)
{
    if(!mos_active_ops)mos_dispatch_fatal("unbound dispatcher allocation");
    void *p=mos_active_ops->allocate(mos_active_ops->owner,bytes?bytes:1,alignment);
    if(!p && !may_fail)mos_dispatch_fatal("dispatcher allocation failed");
    return p;
}
void *operator new(size_t n){return mos_allocate(n,16);}
void *operator new[](size_t n){return mos_allocate(n,16);}
void *operator new(size_t n,std::align_val_t a){return mos_allocate(n,(size_t)a);}
void *operator new[](size_t n,std::align_val_t a){return mos_allocate(n,(size_t)a);}
void *operator new(size_t n,const std::nothrow_t &)noexcept{return mos_allocate(n,16,true);}
void operator delete(void *p)noexcept{if(p)mos_active_ops->release(mos_active_ops->owner,p);}
void operator delete[](void *p)noexcept{::operator delete(p);}
void operator delete(void *p,size_t)noexcept{::operator delete(p);}
void operator delete[](void *p,size_t)noexcept{::operator delete(p);}
void operator delete(void *p,std::align_val_t)noexcept{::operator delete(p);}
void operator delete(void *p,size_t,std::align_val_t)noexcept{::operator delete(p);}
void operator delete[](void *p,std::align_val_t)noexcept{::operator delete(p);}
void operator delete[](void *p,size_t,std::align_val_t)noexcept{::operator delete(p);}
namespace std {
[[noreturn]] void __throw_length_error(const char *s){mos_dispatch_fatal(s);}
[[noreturn]] void __throw_bad_alloc(){mos_dispatch_fatal("bad allocation");}
[[noreturn]] void terminate()noexcept{mos_dispatch_fatal("unexpected thread lifetime");}
condition_variable::condition_variable()noexcept=default;
condition_variable::~condition_variable()noexcept=default;
namespace chrono::_V2 {
steady_clock::time_point steady_clock::now()noexcept {
    return time_point(duration(mos_active_ops->now_ns(mos_active_ops->owner)));
}
}
}
extern "C" {
void __cxa_pure_virtual(){mos_dispatch_fatal("pure virtual dispatcher call");}
FILE *stderr=nullptr;
int fprintf(FILE *,const char *format,...){mos_dispatch_fatal(format);}
int fflush(FILE *){return 0;}
char *getenv(const char *)noexcept{return nullptr;}
int pthread_cond_destroy(pthread_cond_t *)noexcept{return 0;}
}

namespace strata::core {
struct MosDispatchScratch {
    std::string remote_error;
    std::vector<int64_t> miss;
    std::vector<uint8_t> mstate;
};
MosDispatchScratch &mos_dispatch_scratch(ExpertDispatch &);
}
namespace cpu=strata::kernels::cpu;
namespace core=strata::core;
class MosImageSource final:public core::ExpertSource {
    mos_strata_tier_instance *instance_;
public:
    explicit MosImageSource(mos_strata_tier_instance *instance):instance_(instance){}
    const uint8_t *blob(int64_t layer,int64_t expert)override {
        mos_strata_expert_view view{};
        if(layer<0 || expert<0 || mos_strata_tier_expert(instance_,layer,expert,&view) ||
           !(view.flags&MOS_STRATA_RAM))return nullptr;
        return (const uint8_t *)view.ram;
    }
};
struct mos_strata_dispatch {
    mos_strata_tier_instance *instance;
    mos_strata_dispatch_ops ops;
    core::ExpertDispatch dispatch;
    core::MosDispatchScratch scratch;
    cpu::ExpertLayout layout;
    cpu::ExpertPool pool;
    MosImageSource source;
    std::vector<int32_t> resident;
    std::vector<mos_strata_dispatch_job> batch;
    mos_strata_dispatch(mos_strata_tier_instance *i,const mos_strata_dispatch_ops *o)
        :instance(i),ops(*o),pool(0,false,false),source(i){}
};
static mos_strata_dispatch *mos_active;
static cpu::NativeFmt mos_native_format(const mos_strata_expert_format &f)
{
    if(f.hadamard || f.n_embd!=2560 || f.n_ff!=640)
        mos_dispatch_fatal("unsupported dispatcher geometry/rotation");
    cpu::NativeFmt n;
    n.gu_type=f.gu_type;n.d_type=f.down_type;n.gu_act=15;n.d_act=8;
    n.n_embd=f.n_embd;n.n_ff=f.n_ff;n.gu_row=f.gu_row;n.d_row=f.down_row;
    n.up_off=f.up_offset;n.down_off=f.down_offset;n.bytes=f.blob_bytes;
    n.act_bytes=f.act_bytes;n.h_bytes=(f.n_ff/32)*34;n.tail_off=f.tail_offset;
    return n;
}
static mos_strata_expert_format mos_expert_format(const cpu::NativeFmt &n)
{
    mos_strata_expert_format f{};
    f.n_embd=n.n_embd;f.n_ff=n.n_ff;f.gu_type=n.gu_type;f.down_type=n.d_type;
    f.gu_row=n.gu_row;f.down_row=n.d_row;f.up_offset=n.up_off;f.down_offset=n.down_off;
    f.tail_offset=n.tail_off;f.blob_bytes=n.bytes;f.act_bytes=n.act_bytes;
    f.hidden_bytes=mos_strata_iq_hidden_bytes(f.down_type,f.n_ff);
    f.hadamard=n.had_block || n.had_gu || n.had_d;
    return f;
}
namespace strata::core {
MosDispatchScratch &mos_dispatch_scratch(ExpertDispatch &dispatch) {
    if(!mos_active || &mos_active->dispatch!=&dispatch)
        mos_dispatch_fatal("dispatcher Instance mismatch");
    return mos_active->scratch;
}
// Optional disk/multi-GPU helpers are not part of the resident single-GPU port.
FileExpertSource::DecodeScope::DecodeScope(){}
FileExpertSource::DecodeScope::~DecodeScope(){}
bool ForesightSwap::take(int64_t,int32_t,unsigned long long&){mos_dispatch_fatal("foresight adapter missing");}
void ForesightSwap::note_miss(ExpertSource*,int64_t,int32_t){mos_dispatch_fatal("foresight adapter missing");}
void RouterLookahead::stats_score(int64_t,const int32_t*,int64_t,const int32_t*,int){mos_dispatch_fatal("lookahead adapter missing");}
void RouterLookahead::submit(int64_t,const float*,int64_t,const int32_t*){mos_dispatch_fatal("lookahead adapter missing");}
bool PeerExperts::launch(int64_t,const float*,const int32_t*,int64_t,int64_t,const int32_t*,std::string&,float*){mos_dispatch_fatal("peer adapter missing");}
bool PeerExperts::finish(float*,std::string&){mos_dispatch_fatal("peer adapter missing");}
bool RemoteExperts::begin(int64_t,const float*,const int32_t*,int64_t,int64_t,const int32_t*,const int32_t*,std::string&){mos_dispatch_fatal("remote adapter missing");}
bool RemoteExperts::finish(float*,std::string&){mos_dispatch_fatal("remote adapter missing");}
int32_t ExpertCache::slot_of(int64_t,int64_t)const{mos_dispatch_fatal("legacy cache adapter missing");}
}
namespace strata::kernels::cpu {
ExpertPool::ExpertPool(int n,bool,bool h,PoolAffinity a,int t):tasks_(t),n_(n),host_works_(h),affinity_(a){}
ExpertPool::~ExpertPool(){}
void ExpertPool::run_split_multi(ExpertJobMulti*,int){mos_dispatch_fatal("non-native pack unsupported");}
void ExpertPool::run_split_multi_native(const NativeFmt &format,ExpertJobMulti *jobs,int count)
{
    if(!mos_active || count<0 || count>kMaxSplitMulti)mos_dispatch_fatal("invalid expert batch");
    auto &batch=mos_active->batch;batch.resize(count);
    for(int i=0;i<count;i++){
        auto &out=batch[i];auto &in=jobs[i];
        out.format=mos_expert_format(in.fmt?*in.fmt:format);
        out.blob=in.blob;out.tokens=in.nt;
        if(in.nt<1 || in.nt>8)mos_dispatch_fatal("invalid expert width");
        for(int t=0;t<in.nt;t++){out.activation[t]=in.nact[t];out.output[t]=in.out[t];}
    }
    if(mos_active->ops.cpu_batch(mos_active->ops.owner,batch.data(),count))
        mos_dispatch_fatal("native expert batch failed");
}
const ExpertLayout &expert_layout(){return mos_active->layout;}
bool cpu_avx2_ok(){return true;}
void act_quant_any(const float *x,int n,ActQ &a){act_quant_q8_1_avx2(x,n,a);}
void act_quant_q8_1(const float *x,int n,ActQ &a){act_quant_q8_1_avx2(x,n,a);}
void native_quant_act(const NativeFmt &f,const float *x,void *out){
    if(f.gu_act!=15 || f.had_gu)mos_dispatch_fatal("unsupported activation contract");
    q8k_quant_avx2(x,out,f.n_embd);
}
}
extern "C" mos_strata_dispatch *mos_strata_dispatch_create(mos_strata_tier_instance *instance,
    const mos_strata_dispatch_ops *ops)
{
    if(!instance || !instance->image || !ops || !ops->allocate || !ops->release ||
       !ops->now_ns || !ops->fatal || !ops->cpu_batch || mos_active_ops)return nullptr;
    mos_active_ops=ops;
    auto *runtime=new mos_strata_dispatch(instance,ops);mos_active=runtime;
    const auto *image=instance->image;
    runtime->layout.native=true;runtime->layout.n_layers=image->layers;runtime->layout.n_expert=image->experts;
    runtime->layout.fmt.resize(image->layers);runtime->layout.bytes.resize(image->layers);
    runtime->resident.resize((size_t)image->layers*image->experts);
    for(unsigned l=0;l<image->layers;l++){
        runtime->layout.fmt[l]=mos_native_format(image->formats[l]);
        runtime->layout.bytes[l]=image->formats[l].blob_bytes;
    }
    runtime->dispatch.pool=&runtime->pool;runtime->dispatch.src=&runtime->source;
    runtime->dispatch.n_expert=image->experts;
    mos_active=nullptr;mos_active_ops=nullptr;return runtime;
}
extern "C" int mos_strata_dispatch_cpu(mos_strata_dispatch *runtime,mos_u32 layer,
    const float *activation,const int *ids,mos_u32 tokens,mos_u32 top,float *output)
{
    if(!runtime || mos_active_ops || !activation || !ids || !output || !tokens || tokens>8 || top!=10 ||
       layer>=runtime->instance->image->layers)return -22;
    mos_active=runtime;mos_active_ops=&runtime->ops;
    for(size_t i=0;i<runtime->resident.size();i++)runtime->resident[i]=runtime->instance->residency[i].slot;
    auto &d=runtime->dispatch;d.layers=layer;d.failed=false;d.fail=nullptr;d.host_res=runtime->resident.data();
    core::expert_pool_dispatch_multi(d,activation,ids,tokens,top,output);
    int result=d.failed?-61:0;
    mos_active=nullptr;mos_active_ops=nullptr;return result;
}
extern "C" void mos_strata_dispatch_destroy(mos_strata_dispatch *runtime)
{
    if(!runtime)return;
    if(mos_active_ops)mos_dispatch_fatal("concurrent dispatcher destruction");
    mos_active=runtime;mos_active_ops=&runtime->ops;delete runtime;
    mos_active=nullptr;mos_active_ops=nullptr;
}
