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
assert a.source.resolve() != Path('/workspaces/build/core-strata/source')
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
