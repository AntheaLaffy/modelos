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
    const mos_strata_residency *entry(int64_t layer,int64_t expert)const {
        if(layer<0 || expert<0 || layer>=instance_->image->layers || expert>=instance_->image->experts)return nullptr;
        return &instance_->residency[layer*instance_->image->experts+expert];
    }
    bool pinned(int64_t layer,int64_t expert)const override {
        const auto *e=entry(layer,expert);return e && (e->flags&MOS_STRATA_RAM) && e->ram_gpu_va;
    }
    const uint8_t *device_alias(int64_t layer,int64_t expert)const override {
        const auto *e=entry(layer,expert);return e?(const uint8_t *)e->ram_gpu_va:nullptr;
    }
    bool pcie_layer(int64_t layer)const override {
        for(unsigned e=0;e<instance_->image->experts;e++)if(pinned(layer,e))return true;
        return false;
    }
    const uint8_t *blob(int64_t layer,int64_t expert)override {
        mos_strata_expert_view view{};
        if(layer<0 || expert<0 || mos_strata_tier_expert(instance_,layer,expert,&view) ||
           !(view.flags&MOS_STRATA_RAM))return nullptr;
        return (const uint8_t *)view.ram;
    }
};
#include "production-row-pool.hpp"
struct mos_strata_dispatch {
    mos_strata_tier_instance *instance;
    mos_strata_dispatch_ops ops;
    core::ExpertDispatch dispatch;
    core::MosDispatchScratch scratch;
    cpu::ExpertLayout layout;
    cpu::ExpertPool pool;
    cpu::MosNativePool row_pool;
    MosImageSource source;
    std::vector<int32_t> resident;
    std::vector<uint64_t> slot_offsets;
    mos_u64 placement_base=~0ULL;
    core::GpuPlanSink sink;
    mos_strata_dispatch_plan *plan=nullptr;
    std::vector<mos_strata_dispatch_job> batch;
    mos_strata_dispatch(mos_strata_tier_instance *i,const mos_strata_dispatch_ops *o)
        :instance(i),ops(*o),pool(o->workers,false,false),row_pool(o->workers?o->workers:2),source(i){}
};
static mos_strata_dispatch *mos_active;
/* Scheduling metadata only, no arithmetic change. The owner chooses worker
 * roles from the current routed phase size, rather than Image-fixed roles. */
extern "C" mos_u64 mos_strata_dispatch_phase_rows(void *context)
{
    return context?((cpu::MosNativePool *)context)->mrows_:0;
}

/* Measurement: where a CPU Expert run spends its time. pre: run entry to the first row phase;
 * phases: inside row phases; mid: between the first phase's start and the last phase's end, minus
 * the phases; post: last phase end to run exit; none: runs without any row phase. */
static mos_u64 mos_marks[8],mos_run_first,mos_run_last,mos_run_phase_sum,mos_run_phases;
extern "C" void mos_strata_dispatch_marks(mos_u64 out[8]){for(int i=0;i<8;i++)out[i]=mos_marks[i];}
void cpu::MosNativePool::run_phase(int mode,int tasks)
{
 mos_u64 t0=mos_active&&mos_active->ops.now_ns?mos_active->ops.now_ns(mos_active->ops.owner):0;
 if(!mos_active || !mos_active->ops.cpu_tasks || tasks<0 || tasks>96)mos_dispatch_fatal("invalid native row phase");
 mode_=mode;
 if(mos_active->ops.cpu_tasks(mos_active->ops.owner,this,tasks,task_entry))mos_dispatch_fatal("native row phase failed");
 mos_u64 t1=mos_active->ops.now_ns?mos_active->ops.now_ns(mos_active->ops.owner):0;
 if(!mos_run_phases)mos_run_first=t0;
 mos_run_phases++;mos_run_last=t1;mos_run_phase_sum+=t1-t0;
}
static cpu::NativeFmt mos_native_format(const mos_strata_expert_format &f)
{
    if(f.hadamard)
        mos_dispatch_fatal("unsupported dispatcher rotation");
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
    if(mos_active->ops.cpu_tasks){mos_active->row_pool.run_split_multi_native(format,jobs,count);return;}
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
void native_gu_rows(const NativeFmt &f,const uint8_t *blob,const void *const *act,int nt,float *const *out,int r0,int r1){
 auto format=mos_expert_format(f);if(mos_strata_iq_gate_rows(&format,blob,act,nt,out,r0,r1))mos_dispatch_fatal("native GU row admission");
}
void native_down_rows(const NativeFmt &f,const uint8_t *blob,const void *const *act,int nt,float *const *out,int r0,int r1){
 auto format=mos_expert_format(f);if(mos_strata_iq_down_rows(&format,blob,act,nt,out,r0,r1))mos_dispatch_fatal("native down row admission");
}
void native_quant_h(const NativeFmt &f,const float *h,void *out){
 auto format=mos_expert_format(f);if(mos_strata_iq_quant_hidden(&format,h,out))mos_dispatch_fatal("native hidden quant admission");
}
void q2_rows_any(const uint8_t *w,size_t row,int blocks,const ActQ *const *act,int nt,float *const *out,int r0,int r1){
 mos_strata_q2_down_rows(w,row,blocks,(const void *const *)act,nt,out,r0,r1);
}
void native_quant_act(const NativeFmt &f,const float *x,void *out){
    if(f.gu_act!=15 || f.had_gu)mos_dispatch_fatal("unsupported activation contract");
    q8k_quant_avx2(x,out,f.n_embd);
}
}
/* The owner calls this only after Move's GPU fence. The production
 * algorithm reads these stable views for every layer in the next Program. */
extern "C" int mos_dispatch_publish_placement(mos_strata_dispatch *runtime,mos_u64 cache_base)
{
    if(!runtime || mos_active_ops)return -16;
    mos_active=runtime;mos_active_ops=&runtime->ops;
    int max_slot=-1,result=0;
    for(size_t i=0;i<runtime->resident.size();i++) {
        const auto &e=runtime->instance->residency[i];
        runtime->resident[i]=(e.flags&MOS_STRATA_GPU)?e.slot:-1;
        if(runtime->resident[i]>max_slot)max_slot=runtime->resident[i];
    }
    runtime->slot_offsets.assign((size_t)max_slot+1,~0ULL);
    for(size_t i=0;i<runtime->resident.size();i++)if(runtime->resident[i]>=0) {
        const auto &e=runtime->instance->residency[i];
        if(e.gpu_va<cache_base){result=-22;break;}
        auto &offset=runtime->slot_offsets[e.slot];
        uint64_t value=e.gpu_va-cache_base;
        if(offset!=~0ULL && offset!=value){result=-22;break;}
        offset=value;
    }
    if(!result)runtime->placement_base=cache_base;
    mos_active=nullptr;mos_active_ops=nullptr;return result;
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
    mos_active=nullptr;mos_active_ops=nullptr;
    if(mos_dispatch_publish_placement(runtime,0)){mos_strata_dispatch_destroy(runtime);return nullptr;}
    return runtime;
}
extern "C" int mos_strata_dispatch_cpu(mos_strata_dispatch *runtime,mos_u32 layer,
    const float *activation,const int *ids,mos_u32 tokens,mos_u32 top,float *output)
{
    return mos_strata_dispatch_run(runtime,layer,activation,ids,tokens,top,output,nullptr);
}
static void mos_plan_publish(void *opaque)
{
    auto *r=(mos_strata_dispatch *)opaque;r->plan->publish(r->plan->owner);
}
static void mos_plan_fetch(void *opaque,const uint8_t *const *,int count,size_t)
{
    auto *r=(mos_strata_dispatch *)opaque;
    if(count)mos_dispatch_fatal("external DMA is not admitted for this graph");
    r->plan->fetch_complete(r->plan->owner);
}
extern "C" int mos_strata_dispatch_run(mos_strata_dispatch *runtime,mos_u32 layer,
    const float *activation,const int *ids,mos_u32 tokens,mos_u32 top,float *output,
    mos_strata_dispatch_plan *plan)
{
    if(!runtime || mos_active_ops || !activation || !ids || !output || !tokens || tokens>sizeof(mos_strata_dispatch_job{}.activation)/sizeof(void *) || !top ||
       layer>=runtime->instance->image->layers)return -22;
    if(plan && (!plan->counts || !plan->start || !plan->dst || !plan->tok || !plan->ptr ||
       !plan->ptr2 || !plan->start2 || !plan->publish || !plan->fetch_complete ||
       plan->cap<tokens*top || plan->cap>128 || !plan->staging_cap || plan->staging_cap>64 ||
       !plan->cache_base || !plan->cache_blob || plan->pcie_num>256 ||
       (plan->pcie_mode!=1 && plan->pcie_mode!=2)))return -22;
    if(plan && runtime->placement_base!=plan->cache_base){
        int rc=mos_dispatch_publish_placement(runtime,plan->cache_base);if(rc)return rc;
    }
    mos_active=runtime;mos_active_ops=&runtime->ops;
    auto &d=runtime->dispatch;d.layers=layer;d.failed=false;d.fail=nullptr;d.host_res=runtime->resident.data();
    d.plan=nullptr;runtime->plan=plan;
    if(plan){
        auto &p=runtime->sink;
        p.counts=plan->counts;p.start=plan->start;p.dst=plan->dst;p.tok=plan->tok;
        p.ptr=(unsigned long long *)plan->ptr;p.ptr2=(unsigned long long *)plan->ptr2;
        p.start2=plan->start2;p.dst2=(unsigned long long *)plan->dst2;
        p.staging=plan->staging;p.staging_cap=plan->staging_cap;p.cap=plan->cap;
        p.pcie_mode=plan->pcie_mode;p.ctx=runtime;p.publish=mos_plan_publish;p.fetch=mos_plan_fetch;
        d.cache_base=(const uint8_t *)plan->cache_base;d.cache_blob=plan->cache_blob;
        d.cache_slot_off=runtime->slot_offsets.data();d.pcie_num=plan->pcie_num;d.plan=&p;
    }
    mos_u64 run_begin=runtime->ops.now_ns?runtime->ops.now_ns(runtime->ops.owner):0;
    mos_run_first=mos_run_last=mos_run_phase_sum=mos_run_phases=0;
    core::expert_pool_dispatch_multi(d,activation,ids,tokens,top,output);
    {
        mos_u64 run_end=runtime->ops.now_ns?runtime->ops.now_ns(runtime->ops.owner):0;
        mos_marks[0]++;
        if(mos_run_phases){
            mos_marks[1]+=mos_run_first-run_begin;mos_marks[2]+=mos_run_phase_sum;
            mos_marks[3]+=mos_run_last-mos_run_first-mos_run_phase_sum;mos_marks[4]+=run_end-mos_run_last;mos_marks[6]+=mos_run_phases;
        } else mos_marks[5]+=run_end-run_begin;
    }
    int result=d.failed?-61:0;
    d.plan=nullptr;runtime->plan=nullptr;
    mos_active=nullptr;mos_active_ops=nullptr;return result;
}
extern "C" void mos_strata_dispatch_destroy(mos_strata_dispatch *runtime)
{
    if(!runtime)return;
    if(mos_active_ops)mos_dispatch_fatal("concurrent dispatcher destruction");
    mos_active=runtime;mos_active_ops=&runtime->ops;delete runtime;
    mos_active=nullptr;mos_active_ops=nullptr;
}
