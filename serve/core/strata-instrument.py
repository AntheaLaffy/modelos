#!/usr/bin/env python3
"""Annotate host memory copies in a private Strata source overlay.

GPU/CPU compute source files stay unmodified. The weak callbacks are inert
without the recorder and describe writes, opaque graphs and existing phases.
"""
import argparse
import re
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path, help='private generated source overlay')
a = p.parse_args()
assert a.source.resolve().is_relative_to('/workspaces')
assert a.source.resolve() != Path('/workspaces/modelos/baselines/strata')
header = '''// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstring>
extern "C" void modelos_strata_host_written(void *,size_t) __attribute__((weak));
extern "C" void modelos_strata_host_role(void *,size_t,unsigned,const char *) __attribute__((weak));
extern "C" void modelos_strata_publish_cpu(void) __attribute__((weak));
extern "C" void modelos_strata_host_copied(void *,const void *,size_t) __attribute__((weak));
extern "C" void modelos_strata_graph_identity(void *,int,int,const char *) __attribute__((weak));
static inline void *mos_strata_memcpy(void *dst,const void *src,size_t n) {
    void *result=std::memcpy(dst,src,n);
    if(modelos_strata_host_copied)modelos_strata_host_copied(dst,src,n);
    else if(modelos_strata_host_written)modelos_strata_host_written(dst,n);
    return result;
}
static inline void *mos_strata_memmove(void *dst,const void *src,size_t n) {
    void *result=std::memmove(dst,src,n);
    if(modelos_strata_host_written)modelos_strata_host_written(dst,n);
    return result;
}
static inline void *mos_strata_memset(void *dst,int value,size_t n) {
    void *result=std::memset(dst,value,n);
    if(modelos_strata_host_written)modelos_strata_host_written(dst,n);
    return result;
}
'''
target = a.source/'include/modelos-strata-host.hpp'
temp = target.with_suffix('.strata-new')
temp.write_text(header)
temp.replace(target)
for relative in ('src/core/expert_source.cpp', 'src/core/pinned.cu', 'src/platform/direct_file.cpp', 'src/core/session.cpp'):
    path = a.source/relative
    text = path.read_text()
    if 'modelos-strata-host.hpp' in text:
        continue
    for name in ('memcpy', 'memmove', 'memset'):
        text = text.replace('std::'+name+'(', 'mos_strata_'+name+'(')
    if relative == 'src/core/session.cpp':
        old='            cudaGraphDestroy(graph);\n            return true;'
        assert text.count(old) == 1
        text=text.replace(old, '''            if(modelos_strata_graph_identity)
                modelos_strata_graph_identity((void *)*out,(int)l,1,what);
'''+old)
    temp = path.with_name(path.name+'.strata-new')
    temp.write_text('#include "modelos-strata-host.hpp"\n'+text)
    temp.replace(path)  # Break overlay hardlinks; preserve the pinned original.
print('STRATA_HOST_ANNOTATIONS', a.source)

# A separate source-observed run can account for the same placement decisions.
# File-tier routes are logical placements, not proof of a physical disk miss:
# Linux's file cache is accounted separately by guest block-sector deltas.
account_header = '''
#include <cstdint>
#include <chrono>
extern "C" void modelos_strata_routes(int,int64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t)
    __attribute__((weak));
extern "C" void modelos_strata_work(const char *,uint64_t,uint64_t,uint64_t)
    __attribute__((weak));
extern "C" void modelos_strata_dispatch(int,int64_t,const float *,const int32_t *,float *,int64_t,int64_t,int64_t)
    __attribute__((weak));
extern "C" void modelos_strata_graph_key(void *,const int *,size_t,const char *) __attribute__((weak));
struct mos_strata_dispatch_scope {
    int64_t layer,nt,k,h;
    const float *input;
    const int32_t *ids;
    float *output;
    mos_strata_dispatch_scope(int64_t l,const float *x,const int32_t *i,float *y,int64_t n,int64_t top,int64_t width)
        :layer(l),nt(n),k(top),h(width),input(x),ids(i),output(y) {
        if(modelos_strata_dispatch)modelos_strata_dispatch(0,layer,input,ids,output,nt,k,h);
    }
    ~mos_strata_dispatch_scope(){
        if(modelos_strata_host_written)modelos_strata_host_written(output,(size_t)nt*k*h*sizeof(float));
        if(modelos_strata_dispatch)modelos_strata_dispatch(1,layer,input,ids,output,nt,k,h);
    }
};
template<class Source> static inline void mos_strata_observe_routes(
    int phase,int64_t layer,const int32_t *ids,const int32_t *kinds,int64_t n,
    Source *source,const int32_t *resident=nullptr,bool cache=false) {
    if(!modelos_strata_routes)return;
    uint64_t gpu=0,ram=0,file=0,skip=0,peer=0;
    for(int64_t i=0;i<n;i++) {
        if(ids[i]<0){++skip;continue;}
        int kind=kinds?kinds[i]:(cache && resident && resident[ids[i]]>=0?0:-1);
        if(kind==0)++gpu;
        else if(kind==2)++peer;
        else if(kind==-2)++skip;
        else if(source && source->modelos_file_tier(layer,ids[i]))++file;
        else ++ram;
    }
    modelos_strata_routes(phase,layer,gpu,ram,file,skip,peer);
}
struct mos_strata_work_scope {
    const char *name;
    uint64_t count,start;
    static uint64_t now() {
        return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    mos_strata_work_scope(const char *label,uint64_t n):name(label),count(n),
        start(modelos_strata_work?now():0){}
    ~mos_strata_work_scope(){if(modelos_strata_work)modelos_strata_work(name,start,now(),count);}
};
'''
path=a.source/'include/modelos-strata-host.hpp'
path.write_text(header+account_header)

# transient() is a compute/staging policy query: mmap file-cache mode may
# return false even for file-backed experts. Observe the same resident/override
# test blob() actually uses, without reading a blob or changing placement.
path=a.source/'include/strata/core/expert_source.hpp'
text=path.read_text()
if 'modelos_file_tier' not in text:
    old='    virtual bool transient(int64_t layer, int64_t expert) const { (void) layer; (void) expert; return false; }'
    assert text.count(old)==1
    text=text.replace(old,old+'''
    virtual bool modelos_file_tier(int64_t layer,int64_t expert) const { return transient(layer,expert); }
''')
    old='    bool transient(int64_t layer, int64_t expert) const override;'
    assert text.count(old)==1
    text=text.replace(old,old+'''
    bool modelos_file_tier(int64_t layer,int64_t expert) const override {
        if(layer<0 || expert<0 || layer>=n_layers_ || expert>=n_expert_)return false;
        const size_t i=(size_t)layer*(size_t)n_expert_+(size_t)expert;
        return !(complement_ready_ && (resident_blob(i)!=nullptr ||
            (!override_.empty() && override_[i]!=nullptr)));
    }
''')
    temp=path.with_name(path.name+'.strata-new')
    temp.write_text(text)
    temp.replace(path)

def replace_once(text, old, new):
    assert text.count(old)==1, old
    return text.replace(old,new)

# The actual MTP path is a persistent verify graph with CPU doorbells inside
# it, not just SessionGraphs' single-token pre/post pair. Export bindings to
# existing buffers and graph keys; never replay sampled CPU outputs as results.
path=a.source/'src/core/expert_source.cpp'
text=path.read_text()
if '// ModelOS direct-read source identity' not in text:
    old='    return true;\n#else\n    (void) fills; (void) n;\n    return false;\n#endif\n}'
    text=replace_once(text,old,'''    // The direct read has completed; mapped_blob is the immutable alias of
    // those same file bytes. The hook observes identity without touching the
    // alias or issuing another read. Multi-role GGUF sources remain raw.
    if(modelos_strata_host_copied && role_ptr_.empty())
        for(size_t i=0;i<n;i++) {
            const uint8_t *source=mapped_blob(fills[i].layer,fills[i].e);
            if(source)modelos_strata_host_copied(fills[i].dst,source,
                (size_t)layer_blob_bytes_[(size_t)fills[i].layer]);
        }
'''+old)
    temp=path.with_name(path.name+'.strata-new')
    temp.write_text('// ModelOS direct-read source identity\n'+text)
    temp.replace(path)
if '// ModelOS live dispatch binding' not in text:
    old='    const int64_t n = n_tok * k;\n    int32_t kind[kMaxWindowEntries];'
    text=replace_once(text,old,'''    mos_strata_dispatch_scope mos_dispatch(d.layers,x_f,ids,out,n_tok,k,H);
'''+old)
    temp=path.with_name(path.name+'.strata-new')
    temp.write_text('// ModelOS live dispatch binding\n'+text)
    temp.replace(path)

path=a.source/'src/core/verify.cpp'
text=path.read_text()
if '// ModelOS graph window binding' not in text:
    old='        if (e != cudaSuccess) ex = nullptr;\n        return e;'
    text=replace_once(text,old,'''        if(e==cudaSuccess && modelos_strata_graph_key)
            modelos_strata_graph_key((void *)ex,key.data(),key.size(),what);
'''+old)
    temp=path.with_name(path.name+'.strata-new')
    temp.write_text('// ModelOS graph window binding\n#include "modelos-strata-host.hpp"\n'+text)
    temp.replace(path)

text=path.read_text()
if '// ModelOS solo window shape' not in text:
    old='    const bool made = instantiate_evicting(exec_t, graph, {}, "verify: instantiate: ", err);'
    text=replace_once(text,old,old+'''
    if(made && modelos_strata_graph_identity)
        modelos_strata_graph_identity((void *)exec_t,(int)lb_,T,ar_off_?"verify-noresident":"verify");
''')
    temp=path.with_name(path.name+'.strata-new')
    temp.write_text('// ModelOS solo window shape\n'+text)
    temp.replace(path)

for relative in ('src/core/expert_source.cpp','src/prefill/prefill.cpp'):
    path=a.source/relative
    text=path.read_text()
    if '// ModelOS placement observation' in text:
        continue
    if relative.endswith('expert_source.cpp'):
        old='    const auto c1 = std::chrono::steady_clock::now();\n    if (any_cpu) {'
        text=replace_once(text,old,'''    mos_strata_observe_routes(0,d.layers,ids,kind,n,d.src);
'''+old)
        old='void FileExpertSource::prefetch(int64_t layer, const int64_t* experts, int64_t n) {'
        text=replace_once(text,old,old+'''
    mos_strata_work_scope mos_scope("prefetch",n>0?(uint64_t)n:0);
''')
        # These are the two successful VRAM/RAM exchange commit paths.
        assert text.count('    exchanges_ += n;')==2
        text=text.replace('    exchanges_ += n;', '''    exchanges_ += n;
    if(modelos_strata_work)modelos_strata_work("exchange",0,0,(uint64_t)n);
''')
    else:
        old='                        if (on_routes) on_routes(l, ids_h, T * K);'
        assert text.count(old)==1
        text=text.replace(old,'''                        mos_strata_observe_routes(1,l,ids_h,(const int32_t *)nullptr,T*K,m.src,
                            m.host_res?m.host_res+(size_t)l*m.g->n_expert:nullptr,m.cache!=nullptr);
'''+old)
        # The all-expert stream keeps route IDs on the GPU. Mark this uncovered
        # path instead of manufacturing a hit count or adding a device readback.
        old='                    const bool defer_shared = !stream_all && stream_ahead_enabled();'
        text=replace_once(text,old,'''                    if(stream_all && modelos_strata_work)
                        modelos_strata_work("unobserved-prefill-routes",0,0,(uint64_t)T*K);
'''+old)
        for name in ('memcpy','memmove','memset'):
            text=text.replace('std::'+name+'(', 'mos_strata_'+name+'(')
        text='#include "modelos-strata-host.hpp"\n'+text
    temp=path.with_name(path.name+'.strata-new')
    temp.write_text('// ModelOS placement observation\n'+text)
    temp.replace(path)

# The default stream-all prefill keeps its route IDs on device. A separate
# source-observed run reuses the engine's production D2H helper to count them;
# no readback or stream synchronization is added to the packaged baseline.
path=a.source/'src/prefill/prefill.cpp'
text=path.read_text()
if '// ModelOS observed stream routes' not in text:
    old='                    if(stream_all && modelos_strata_work)\n                        modelos_strata_work("unobserved-prefill-routes",0,0,(uint64_t)T*K);'
    new='                    if(stream_all && modelos_strata_routes) {\n                        mos_strata_work_scope observed("observer-route-readback",(uint64_t)T*K*sizeof(int32_t));\n                        m.ids_host.resize((size_t)T*K);\n                        if(m.up_ring.d2h_sync(m.ids_host.data(),m.ids,(size_t)T*K*sizeof(int32_t),m.cs)!=cudaSuccess ||\n                           cudaStreamSynchronize(m.cs)!=cudaSuccess) {\n                            err="prefill: observer route readback failed";return false;\n                        }\n                        mos_strata_observe_routes(1,l,m.ids_host.data(),(const int32_t *)nullptr,T*K,m.src,\n                            m.host_res?m.host_res+(size_t)l*m.g->n_expert:nullptr,m.cache!=nullptr);\n                    }'
    text=replace_once(text,old,new)
    temp=path.with_name(path.name+'.strata-new')
    temp.write_text('// ModelOS observed stream routes\n'+text)
    temp.replace(path)

path=a.source/'src/core/expert_source.cpp'
text=path.read_text()
if '// ModelOS asynchronous tier work' not in text:
    scopes=[
      ('bool FileExpertSource::read_direct(const Fill* fills, size_t n) const {','file-read-attempt-blobs','n'),
      ('void FileExpertSource::warm_scored(int64_t layer, const int64_t* experts, const float* conf, int64_t n, int ahead) {','prefetch-scored','n>0?(uint64_t)n:0'),
      ('void FileExpertSource::warm(int64_t layer, const int64_t* experts, int64_t n) {','prefetch-warm','n>0?(uint64_t)n:0'),
      ('int64_t FileExpertSource::prefetch_begin(int64_t layer, const int64_t* experts, int64_t n, uint8_t* pending) {','prefetch-begin','n>0?(uint64_t)n:0'),
      ('void FileExpertSource::prefetch_end() {','prefetch-join','0'),
      ('void FileExpertSource::prefetch_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) {','prefetch-pairs','n>0?(uint64_t)n:0')]
    for signature,label,count in scopes:
        text=replace_once(text,signature,signature+'\n    mos_strata_work_scope mos_observed("'+label+'",'+count+');')
    text=replace_once(text,'                ++d.fetch_admitted;',
        '                ++d.fetch_admitted;\n                if(modelos_strata_work)modelos_strata_work("vram-fetch-evict",0,0,1);')
    temp=path.with_name(path.name+'.strata-new')
    temp.write_text('// ModelOS asynchronous tier work\n'+text)
    temp.replace(path)

# Production mapped-buffer roles, with exact allocation extents. This observes
# the existing graph/CPU handshake without changing any computation kernel.
for relative in ('src/core/verify.cpp','src/core/mtp.cpp'):
    path=a.source/relative
    text=path.read_text()
    marker='// ModelOS named mapped-buffer roles'
    if marker in text:continue
    roles = ({
        'h_out_':2,'h_nf_':2,'h_x_':2,'h_ids_':2,'h_w_':2,'h_seq_':2,
        'h_flag_':1,'h_flagA_':3,'h_flagB_':3,'h_plan_err_':2,'h_bal_':2,
        'hdrop_h_':2,'herr_h_':2,'trace_h_':2,
    } if relative.endswith('verify.cpp') else {'h_out_':2,'h_prob_':2,'h_q_':2})
    pattern=r'\bmapped\(([^;]*?),\s*\(void\*\*\)\s*&(\w+),\s*\(void\*\*\)\s*&(\w+)\)'
    count=[0]
    def named(match):
        size,host,device=match.groups();count[0]+=1
        role=roles.get(host,1)
        return f'mos_mapped_role({size}, (void**) &{host}, (void**) &{device}, {role}, "{relative}:{host}")'
    text=re.sub(pattern,named,text)
    assert count[0]>=10,(relative,count)
    helper="""
static bool mos_mapped_role(size_t bytes,void **host,void **device,unsigned role,const char *name) {
    if(!mapped(bytes,host,device))return false;
    if(modelos_strata_host_role)modelos_strata_host_role(*host,bytes,role,name);
    return true;
}
"""
    # Both files define their existing mapped() helper before shapes_of().
    anchor='strata::kernels::QsaShapes shapes_of('
    assert text.count(anchor)==1
    text=text.replace(anchor,helper+'\n'+anchor)
    if 'modelos-strata-host.hpp' not in text:text='#include "modelos-strata-host.hpp"\n'+text
    for name in ('memcpy','memmove','memset'):
        text=text.replace('std::'+name+'(', 'mos_strata_'+name+'(')
    # Host setup is complete before the real graph launch. Observe named CPU
    # staging only; model banks are never swept or blanket-marked as outputs.
    text=re.sub(r'(?m)^(\s*)(?=(?:const cudaError_t|cudaError_t) le = cudaGraphLaunch\()',
        r'\1if(modelos_strata_publish_cpu)modelos_strata_publish_cpu();\n',text)
    temp=path.with_name(path.name+'.strata-new');temp.write_text(marker+'\n'+text);temp.replace(path)

path=a.source/'src/core/layer.cpp'
text=path.read_text()
if '// ModelOS named token buffers' not in text:
    old='std::memset(*h, 0, n);        bytes += n;'
    assert text.count(old)==1
    text=text.replace(old,old.replace('        bytes += n;',
        '        if(modelos_strata_host_role)modelos_strata_host_role(*h,n,!std::strcmp(what,"flag")?1:2,what);        bytes += n;'))
    old='    st.host_step[strata::kernels::kStepCount] = 0;'
    assert text.count(old)==1
    text=text.replace(old,old+"""
    if(modelos_strata_host_role){
        modelos_strata_host_role(st.host_step,strata::kernels::qsa_step_bytes()+sizeof(int32_t),1,"qsa:host_step");
        modelos_strata_host_role(st.host_pos,(size_t)s.n_head*4,1,"qsa:host_pos");
    }
""")
    temp=path.with_name(path.name+'.strata-new')
    temp.write_text('// ModelOS named token buffers\n#include "modelos-strata-host.hpp"\n'+text);temp.replace(path)

# Placement is host control state, not inferable from command buffers alone.
# Export authoritative resident pointers/slots without calling blob()/prefetch
# or changing the production placement policy. The recorder deduplicates rows.
path=a.source/'include/modelos-strata-host.hpp'
text=path.read_text()
text+='''
extern "C" void modelos_strata_tier_map(int64_t,int64_t,const uint64_t *,size_t,const uint64_t *)
    __attribute__((weak));
'''
path.write_text(text)
path=a.source/'include/strata/core/expert_source.hpp'
text=path.read_text()
if 'modelos_resident_pointer' not in text:
    old='    virtual bool transient(int64_t layer, int64_t expert) const { (void) layer; (void) expert; return false; }'
    text=replace_once(text,old,old+'''
    virtual const uint8_t *modelos_resident_pointer(int64_t layer,int64_t expert) const {
        (void)layer;(void)expert;return nullptr;
    }
''')
    old='    const uint8_t* resident_blob(int64_t layer, int64_t expert) const;'
    text=replace_once(text,old,old+'''
    const uint8_t *modelos_resident_pointer(int64_t layer,int64_t expert) const override {
        const uint8_t *p=resident_blob(layer,expert);
        if(p)return p;
        if(layer<0 || expert<0 || layer>=n_layers_ || expert>=n_expert_)return nullptr;
        const size_t i=(size_t)layer*(size_t)n_expert_+(size_t)expert;
        return i<override_.size()?override_[i]:nullptr;
    }
''')
    temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)
path=a.source/'src/core/expert_source.cpp'
text=path.read_text()
if '// ModelOS resident tier identity' not in text:
    old='    const bool native = lay.native;'
    assert text.count(old)==1
    text=text.replace(old,old+'''
    // ModelOS resident tier identity: addresses/geometry only; never request
    // a new blob or run a cache admission from this observer.
    auto mos_publish_tier=[&] {
        if(!modelos_strata_tier_map || !native || lay.n_layers!=48)return;
        if(d.layers<0 || (size_t)d.layers>=lay.fmt.size() || d.n_expert!=512)return;
        const NativeFmt &f=lay.fmt[(size_t)d.layers];
        const uint64_t shape[20]={
            (uint64_t)f.n_embd,(uint64_t)f.n_ff,(uint64_t)f.gu_type,(uint64_t)f.d_type,
            (uint64_t)f.gu_act,(uint64_t)f.d_act,f.gu_row,f.d_row,f.up_off,f.down_off,
            f.tail_off,f.bytes,f.act_bytes,f.h_bytes,(uint64_t)f.had_block,
            (uint64_t)f.had_gu,(uint64_t)f.had_d,(uintptr_t)f.gu_signs,(uintptr_t)f.d_signs,
            (uint64_t)d.pcie_num};
        uint64_t tiers[512*3];
        for(int64_t e=0;e<512;e++) {
            const int32_t slot=d.host_res?d.host_res[(size_t)d.layers*512+(size_t)e]:-1;
            tiers[3*e]=(uintptr_t)(d.src?d.src->modelos_resident_pointer(d.layers,e):nullptr);
            tiers[3*e+1]=slot>=0 && d.cache_base?(uintptr_t)(d.cache_base+
                (d.cache_slot_off?(size_t)d.cache_slot_off[slot]:(size_t)slot*(size_t)d.cache_blob)):0;
            tiers[3*e+2]=(uint64_t)(int64_t)slot;
        }
        modelos_strata_tier_map(d.layers,512,shape,20,tiers);
    };
    mos_publish_tier();
''')
    old='    d.multi_misses += njobs;\n    ++d.layers;'
    text=replace_once(text,old,'    mos_publish_tier();\n'+old)
    temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)

# A closed production window needs its pre-execution recurrent state. The
# first selected solo window is already graph-uploaded/synchronized by capture().
# For this capture component only, materialize the existing PLE gather before
# the pre-image; native replay will receive those fixed CPU-produced inputs.
path=a.source/'include/modelos-strata-host.hpp'
text=path.read_text()+'''
extern "C" void modelos_strata_export_tiers(void *);
extern "C" int modelos_strata_window_select(void *,int,int64_t) __attribute__((weak));
extern "C" void modelos_strata_window_context(void *,const uint64_t *,size_t) __attribute__((weak));
extern "C" void modelos_strata_window_boundary(unsigned,void *,void *,const uint64_t *,size_t)
    __attribute__((weak));
extern "C" void modelos_strata_plan_binding(int64_t,int64_t,int64_t,const uint64_t *,size_t)
    __attribute__((weak));
'''
path.write_text(text)
path=a.source/'src/core/expert_source.cpp';text=path.read_text()
if '// ModelOS pre-window tier export' not in text:
    start=text.index('    auto mos_publish_tier=[&] {')
    end=text.index('    };\n    mos_publish_tier();',start)+len('    };')
    body=text[start+len('    auto mos_publish_tier=[&] {'):end-len('    };')]
    body=body.replace('d.layers','layer')
    helper='''// ModelOS pre-window tier export
static void mos_capture_tier(ExpertDispatch &d,int64_t layer) {
    using namespace strata::kernels::cpu;
    const auto &lay=expert_layout();const bool native=lay.native;
'''+body+'''\n}
extern "C" void modelos_strata_export_tiers(void *user) {
    if(!user)return;
    auto &d=*(ExpertDispatch *)user;
    for(int64_t layer=0;layer<48;layer++)mos_capture_tier(d,layer);
}
'''
    text=text[:start]+'    auto mos_publish_tier=[&] {mos_capture_tier(d,d.layers);};'+text[end:]
    anchor='void expert_pool_dispatch_multi(ExpertDispatch& d,'
    text=replace_once(text,anchor,helper+'\n'+anchor)
    old='    mos_strata_dispatch_scope mos_dispatch(d.layers,x_f,ids,out,n_tok,k,H);'
    extra='''
    if(modelos_strata_plan_binding && d.plan) {
        const auto &p=*d.plan;
        const uint64_t info[20]={(uintptr_t)x_f,(uintptr_t)ids,(uintptr_t)out,(uint64_t)H,
            (uintptr_t)p.counts,(uintptr_t)p.start,(uintptr_t)p.dst,(uintptr_t)p.tok,
            (uintptr_t)p.ptr,(uintptr_t)p.ptr2,(uintptr_t)p.start2,(uintptr_t)p.dst2,
            p.staging,(uint64_t)p.staging_cap,(uint64_t)p.cap,(uint64_t)p.pcie_mode,
            (uintptr_t)p.ctx,(uintptr_t)d.cache_base,(uint64_t)d.cache_blob,(uint64_t)d.pcie_num};
        modelos_strata_plan_binding(d.layers,n_tok,k,info,20);
    }
'''
    text=replace_once(text,old,old+extra)
    temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)
path=a.source/'src/core/verify.cpp';text=path.read_text()
if '// ModelOS closed solo window' not in text:
    old='''#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    std::optional<HostGraphLaunch> launch_o;'''
    insert='''    // ModelOS closed solo window: no observation hook when unrequested.
    const bool mos_window = !pre && !chain && !ar_on() && lb_==0 && le_==g.n_layers &&
        modelos_strata_window_select && modelos_strata_window_boundary &&
        modelos_strata_window_select(this,T,pos0);
    auto mos_window_boundary=[&](unsigned phase) {
        const uint64_t info[28]={1,(uint64_t)T,(uint64_t)(groups_[T]>0?groups_[T]:1),
            (uint64_t)lb_,(uint64_t)le_,(uint64_t)pos0,(uintptr_t)h_seq_,(uintptr_t)h_flag_,
            (uintptr_t)h_flagA_,(uintptr_t)h_flagB_,(uintptr_t)h_x_,(uintptr_t)h_ids_,
            (uintptr_t)h_ymiss_,(uintptr_t)h_plan_,(uintptr_t)h_out_,(uintptr_t)h_ple_,
            (uintptr_t)h_tok_,(uintptr_t)h_step_,(uintptr_t)h_pos_,(uint64_t)max_t_,
            (uint64_t)plan_i32_,(uint64_t)sink_.pcie_mode,(uint64_t)sink_.cap,
            (uint64_t)sink_.staging_cap,sink_.staging,(uint64_t)head_sampling_,
            (uint64_t)sampling_.greedy,(uint64_t)do_ple};
        modelos_strata_window_boundary(phase,this,(void *)(ar_off_?exec_nr_[T]:exec_[T]),info,28);
    };
    if(mos_window) {
        if(do_ple && !ss.ple.table->gather_batch(ple_rows,(size_t)T,h_ple_,err))return false;
        modelos_strata_export_tiers(user);
        mos_window_boundary(0);
    }
'''
    text=replace_once(text,old,insert+old)
    old='    if (prof_on_ && G == 1) collect_profile();   // the window\'s GPU stage stamps'
    text=replace_once(text,old,old+'\n    if(mos_window){modelos_strata_export_tiers(user);mos_window_boundary(1);}')
    temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)

# A full observer snapshot is a bounded blocking operation. Use the engine's
# existing allowance instead of disabling its GPU-wait watchdog globally.
path=a.source/'src/core/verify.cpp';text=path.read_text()
if '// ModelOS bounded snapshot allowance' not in text:
    old='        modelos_strata_window_boundary(phase,this,(void *)(ar_off_?exec_nr_[T]:exec_[T]),info,28);'
    text=replace_once(text,old,'''        // ModelOS bounded snapshot allowance; no change to GPU layer waits.
        progress_at("ModelOS observer: closed window snapshot",phase);
        progress_allow(180);
'''+old+'''
        progress_allow(0);''')
    temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)

# Existing overlays gain typed history/geometry metadata without changing any
# production graph, host history, or self-commit policy.
path=a.source/'src/core/verify.cpp';text=path.read_text()
text=text.replace('modelos_strata_window_select(this);','modelos_strata_window_select(this,T,pos0);')
if '// ModelOS window history and geometry' not in text:
    old='''    if(mos_window) {
        if(do_ple && !ss.ple.table->gather_batch(ple_rows,(size_t)T,h_ple_,err))return false;'''
    new='''    if(mos_window) {
        // ModelOS window history and geometry: metadata only, before execution.
        if(modelos_strata_window_context) {
            const auto shape=shapes_of(g);
            const uint64_t context[16]={1,(uint64_t)(int64_t)ss.ple_prev[0],
                (uint64_t)(int64_t)ss.ple_prev[1],
                (uint64_t)(T==1 && !always_publish_ && !batch_rec_ && !g_qfuse() && one_token_self_commit()),
                (uint64_t)shape.n_head,(uint64_t)shape.n_head_kv,(uint64_t)shape.head_dim,
                (uint64_t)shape.n_rot,(uint64_t)shape.idx_n_head,(uint64_t)shape.idx_dim,
                (uint64_t)shape.idx_block,(uint64_t)shape.idx_top_k,(uint64_t)shape.page_size,
                (uint64_t)ss.qsa_states[ss.qsa_primary()].max_cells,(uint64_t)always_publish_,(uint64_t)pos0};
            modelos_strata_window_context(this,context,16);
        }
        if(do_ple && !ss.ple.table->gather_batch(ple_rows,(size_t)T,h_ple_,err))return false;'''
    text=replace_once(text,old,new)
temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)

# The production VMM path backs elastic model buffers without cudaMalloc.
# Observe map/unmap ownership while preserving every driver API call.
path=a.source/'include/modelos-strata-host.hpp'
text=path.read_text()+'''\nextern "C" void modelos_strata_model_range(unsigned,unsigned,void *,uint64_t) __attribute__((weak));\n'''
text+='''extern "C" int modelos_strata_initial_select(void *,int64_t) __attribute__((weak));
extern "C" void modelos_strata_initial_boundary(void *) __attribute__((weak));
'''
temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)
path=a.source/'src/core/vmm.cpp';text=path.read_text()
if '// ModelOS VMM model-data ownership' not in text:
    text='// ModelOS VMM model-data ownership\n#include "modelos-strata-host.hpp"\n'+text
    start=text.index('bool VmmRange::map_one(');end=text.index('\n}',start)
    body=text[start:end]
    body=replace_once(body,'    h_[(size_t) i] = h;','    h_[(size_t) i] = h;\n    if(modelos_strata_model_range)modelos_strata_model_range(1,0,(void *)(uintptr_t)(base_+(uint64_t)i*a.gran),a.gran);')
    text=text[:start]+body+text[end:]
    start=text.index('VmmChunk VmmRange::unmap(');end=text.index('\n}',start)
    body=text[start:end]
    body=replace_once(body,'    h_[(size_t) i] = 0;','    h_[(size_t) i] = 0;\n    if(modelos_strata_model_range)modelos_strata_model_range(0,0,(void *)(uintptr_t)(base_+(uint64_t)i*a.gran),a.gran);')
    text=text[:start]+body+text[end:]
    temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)

path=a.source/'src/core/verify.cpp';text=path.read_text()
if '// ModelOS initialized templates before prompt execution' not in text:
    old='    // ModelOS closed solo window: no observation hook when unrequested.'
    new='''    // ModelOS initialized templates before prompt execution. Capture the
    // existing one-token production graph before any model state advances.
    if(!pre && !chain && lb_==0 && le_==g.n_layers && modelos_strata_initial_select &&
       modelos_strata_initial_boundary && modelos_strata_initial_select(this,pos0)) {
        if(T!=1 && !capture(1,err))return false;
        modelos_strata_export_tiers(user);
        progress_at("ModelOS observer: initialized model snapshot");progress_allow(180);
        modelos_strata_initial_boundary(this);
        progress_allow(0);
    }
'''+old
    text=replace_once(text,old,new)
    temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)

# A production T8 prefill window advances recurrent state through its separate
# commit graph. Observe the pair; do not substitute a T1 loop or invent a commit.
path=a.source/'include/modelos-strata-host.hpp'
text=path.read_text()+'''\nextern "C" int modelos_strata_window_commit_begin(void *,void *,const uint64_t *,size_t) __attribute__((weak));
extern "C" void modelos_strata_window_commit_end(void *,void *,const uint64_t *,size_t) __attribute__((weak));
'''
temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)
path=a.source/'src/core/verify.cpp';text=path.read_text()
if '// ModelOS production prefill commit observer' not in text:
    start=text.index('bool Verifier::commit(int n_keep, std::string& err)');end=text.index('\nbool Verifier::wait_commit',start)
    body=text[start:end]
    old='    if (last_t_ == 1 && !always_publish_ && one_token_self_commit()) {'
    new='''    // ModelOS production prefill commit observer, no change when inactive.
    const uint64_t mos_commit_info[8]={1,(uintptr_t)h_commit_,(uint64_t)max_t_,
        (uint64_t)n_keep,(uint64_t)last_t_,(uint64_t)last_pos0_,(uint64_t)g_commit_async,(uint64_t)(next_!=nullptr)};
    const bool mos_commit=modelos_strata_window_commit_begin && modelos_strata_window_commit_end &&
        modelos_strata_window_commit_begin(this,(void *)commit_exec_,mos_commit_info,8);
'''+old
    body=replace_once(body,old,new)
    old='    ms_commit += ms_since(t0);'
    new='''    if(mos_commit) {
        // Observer snapshots require quiescence even with production async commit.
        if(cudaStreamSynchronize(cs_)!=cudaSuccess){err="ModelOS commit observer: stream did not drain";return false;}
        progress_at("ModelOS observer: prefill commit snapshot");progress_allow(180);
        modelos_strata_window_commit_end(this,(void *)commit_exec_,mos_commit_info,8);
        progress_allow(0);
    }
'''+old
    body=replace_once(body,old,new);text=text[:start]+body+text[end:]
    temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)

# MTP uses its own stream, state and mapped staging. Observe exact transactions
# rather than treating verifier output or recorded drafts as replay inputs.
path=a.source/'include/modelos-strata-host.hpp'
text=path.read_text()+'''
extern "C" int modelos_strata_mtp_select(void *,unsigned,unsigned) __attribute__((weak));
extern "C" void modelos_strata_mtp_boundary(unsigned,void *,void *,const uint64_t *,size_t) __attribute__((weak));
'''
temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)
path=a.source/'src/core/mtp.cpp';text=path.read_text()
if '// ModelOS bounded MTP transactions' not in text:
    text='// ModelOS bounded MTP transactions\n'+text
    # Identity is descriptive metadata. Opaque graph bytes remain the engine's.
    for old,new in (
        ('    return finish_capture(cs_, ok, prefill_exec_[T], "prefill", err);',
         '''    const bool made=finish_capture(cs_, ok, prefill_exec_[T], "prefill", err);
    if(made && modelos_strata_graph_identity)modelos_strata_graph_identity((void *)prefill_exec_[T],0,T,"mtp-prefill");
    return made;'''),
        ('    return finish_capture(cs_, ok, exec, coupled ? "round (coupled)" : "round", err);',
         '''    const bool made=finish_capture(cs_, ok, exec, coupled ? "round (coupled)" : "round", err);
    if(made && modelos_strata_graph_identity)modelos_strata_graph_identity((void *)exec,(int)coupled,T,"mtp-round");
    return made;'''),
        ('    return finish_capture(cs_, ok, exec, coupled ? "step (coupled)" : "step", err);',
         '''    const bool made=finish_capture(cs_, ok, exec, coupled ? "step (coupled)" : "step", err);
    if(made && modelos_strata_graph_identity)modelos_strata_graph_identity((void *)exec,(int)coupled,j,"mtp-step");
    return made;''')):
        text=replace_once(text,old,new)
    start=text.index('bool MtpDrafter::prefill(');end=text.index('// STRATA_DRAFT_TIMING=',start)
    body=text[start:end]
    old='        if (cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN,'
    insert='''        const bool mos_mtp=modelos_strata_mtp_select && modelos_strata_mtp_boundary && modelos_strata_mtp_select(this,0,T);
        const uint64_t mos_info[40]={1,0,(uint64_t)T,(uint64_t)max_t_,(uint64_t)(cell0+c),0,0,(uint64_t)g_->n_head,
            (uintptr_t)h_tok_,(uintptr_t)h_step_,(uintptr_t)h_pos_,(uintptr_t)h_row_,(uintptr_t)h_out_,(uintptr_t)h_prob_,(uintptr_t)h_force_,
            (uintptr_t)window_R_,(uintptr_t)Rin_,(uintptr_t)src_R_,(uintptr_t)(R_rows+(size_t)c*HCN),
            (uint64_t)g_->hc,(uint64_t)g_->n_embd,(uint64_t)max_drafts_,(uint64_t)st_.max_cells,0,0,0,
            (uintptr_t)prefill_exec_[T],0,0,0,0,0,0,0,0,0,0,0,0,0};
        auto mos_boundary=[&](unsigned phase) {
            progress_at("ModelOS observer: MTP prefill snapshot",phase);progress_allow(180);
            modelos_strata_mtp_boundary(phase,this,(void *)prefill_exec_[T],mos_info,40);progress_allow(0);
        };
        if(mos_mtp)mos_boundary(0);
'''
    body=replace_once(body,old,insert+old)
    old='''        }
    }
    ms_prefill += ms_since(t0);'''
    body=replace_once(body,old,'''        }
        if(mos_mtp)mos_boundary(1);
    }
    ms_prefill += ms_since(t0);''')
    text=text[:start]+body+text[end:]
    start=text.index('bool MtpDrafter::draft(');end=text.index('bool MtpDrafter::stage_source_R(',start)
    body=text[start:end]
    old='    if (!stage_source_R(T, err)) return false;'
    insert='''
    const bool mos_mtp=modelos_strata_mtp_select && modelos_strata_mtp_boundary && modelos_strata_mtp_select(this,1,T);
    uint32_t mos_min_p=0;std::memcpy(&mos_min_p,&min_p,4);
    uint64_t mos_info[40]={1,1,(uint64_t)T,(uint64_t)max_t_,(uint64_t)p,(uint64_t)a,(uint64_t)max_steps,(uint64_t)g_->n_head,
        (uintptr_t)h_tok_,(uintptr_t)h_step_,(uintptr_t)h_pos_,(uintptr_t)h_row_,(uintptr_t)h_out_,(uintptr_t)h_prob_,(uintptr_t)h_force_,
        (uintptr_t)window_R_,(uintptr_t)Rin_,(uintptr_t)src_R_,0,(uint64_t)g_->hc,(uint64_t)g_->n_embd,
        (uint64_t)max_drafts_,(uint64_t)st_.max_cells,(uint64_t)cp,(uint64_t)force_on_,mos_min_p,
        (uintptr_t)(cp?round_exec_c_[T]:round_exec_[T]),0,0,0,0,0,0,0,0,0,0,0,0,0};
    for(int j=1;j<max_steps;j++)mos_info[26+j]=(uintptr_t)(cp?step_exec_c_[j]:step_exec_[j]);
    auto mos_boundary=[&](unsigned phase) {
        progress_at("ModelOS observer: MTP draft snapshot",phase);progress_allow(180);
        modelos_strata_mtp_boundary(phase,this,(void *)(cp?round_exec_c_[T]:round_exec_[T]),mos_info,40);progress_allow(0);
    };
    if(mos_mtp)mos_boundary(0);
'''
    body=replace_once(body,old,old+insert)
    old='    if (n_drafts) *n_drafts = n;\n    ms_draft += ms_since(t0);'
    body=replace_once(body,old,'    if(mos_mtp){mos_info[37]=(uint64_t)n;mos_boundary(1);}\n'+old)
    text=text[:start]+body+text[end:]
    temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)

# Existing overlays upgrade the bounded selector from one transaction per kind
# to one per actually executed row count. Nothing captures or runs extra graphs.
path=a.source/'src/core/mtp.cpp';text=path.read_text()
text=text.replace('modelos_strata_mtp_select(this,0)', 'modelos_strata_mtp_select(this,0,T)')
text=text.replace('modelos_strata_mtp_select(this,1)', 'modelos_strata_mtp_select(this,1,T)')
temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)

# The native Image cannot recover libcuda's transient out-of-graph D2D QMDs
# after the call reuses their slots. Capture the engine's existing mapped-copy
# kernel with its existing prefill graph instead; no arithmetic is rewritten.
# This migration-only path checks its source alias on every call and is inert
# without the explicit MTP capture target.
path=a.source/'src/core/mtp.cpp';text=path.read_text()
if '// ModelOS persistent MTP residual copy' not in text:
    start=text.index('bool MtpDrafter::capture_prefill(int T,');end=text.index('bool MtpDrafter::capture_prefill_dev(',start)
    body=text[start:end]
    old='    const bool ok = record_forward(T, -1, cs_, err);'
    new='''    // ModelOS persistent MTP residual copy: the same copy kernel as capture_round.
    const char *mos_target=std::getenv("MODELOS_STRATA_WINDOW_TARGET");
    if(mos_target && !std::strcmp(mos_target,"mtp"))
        copy_from_mapped(Rin_,window_R_,(int64_t)T*g_->hc*g_->n_embd,cs_);
'''+old
    body=replace_once(body,old,new);text=text[:start]+body+text[end:]
    start=text.index('bool MtpDrafter::prefill(');end=text.index('// STRATA_DRAFT_TIMING=',start)
    body=text[start:end]
    old='''        if (cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cudaMemcpyDeviceToDevice,
                            cs_) != cudaSuccess ||'''
    new='''        const char *mos_target=std::getenv("MODELOS_STRATA_WINDOW_TARGET");
        const bool mos_persistent=mos_target && !std::strcmp(mos_target,"mtp");
        if(mos_persistent && R_rows+(size_t)c*HCN!=window_R_) {
            err="ModelOS MTP residual source differs from the admitted verifier alias";return false;
        }
        if ((!mos_persistent && cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cudaMemcpyDeviceToDevice,
                            cs_) != cudaSuccess) ||'''
    body=replace_once(body,old,new);text=text[:start]+body+text[end:]
    temp=path.with_name(path.name+'.strata-new');temp.write_text(text);temp.replace(path)
