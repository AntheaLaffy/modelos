"""Layer-major, position-batched prefill using the existing DPS tile math."""
def patch(source):
    source=source.replace('    int   trace_first, trace_count;','''    int   trace_first, trace_count;
    Params *prefill_params;
    unsigned *prefill_ready;
    unsigned char *prefill_ws;
    int prefill_count;''')
    source=source.replace('    int      x_tag;', '    int      slot_tag;\n    int      x_tag;')
    source=source.replace('template <int F>\n__device__ void tile_qkv(', 'template <int F, bool Prefill>\n__device__ void tile_qkv(')
    # The existing head normalization/rotary math is reused, merely moved before attention.
    marker='// tiles\n'
    declaration='''__device__ __forceinline__ void head_norm_rope(const half *,const half *,const half *,const half *,float (&)[4]);
'''
    assert source.count(marker)==1
    source=source.replace(marker,declaration+'\n'+marker)
    old='    if (threadIdx.x == 0) signal_done(p, C_QKV + T.idx / QKV_TILES_GROUP);'
    assert source.count(old)==1
    source=source.replace(old,r'''
    if constexpr(!Prefill) {
        if(threadIdx.x==0)signal_done(p,C_QKV+T.idx/QKV_TILES_GROUP);
    } else {
        const int h=T.idx/QKV_TILES_GROUP;
        if(threadIdx.x==0){
            __threadfence();
            const unsigned old=atomicAdd(p.sync+(C_QKV+h)*CSTRIDE,1u);
            S.c.flag=((old+1)%QKV_TILES_GROUP)==0;
        }
        group_bar();
        if(S.c.flag){
            if(threadIdx.x==0)wait_counter(S.c,p,C_QKV+h,(T.layer+1)*QKV_TILES_GROUP);
            group_bar();
            const int warp=threadIdx.x>>5,lane=threadIdx.x&31,pos=p.start_pos;
            if(warp==0){
                float o[4];
                head_norm_rope(p.k+h*HD,static_cast<const half *>(lw.k_norm),
                    p.cos_t+(size_t)pos*HD,p.sin_t+(size_t)pos*HD,o);
                half *kc=p.k_cache+((size_t)T.layer*NKV+h)*p.max_seq*HD+(size_t)pos*HD;
                #pragma unroll
                for(int i=0;i<4;++i)kc[lane+32*i]=__float2half(o[i]);
            }else if(warp==1){
                half *vc=p.v_cache+((size_t)T.layer*NKV+h)*p.max_seq*HD+(size_t)pos*HD;
                reinterpret_cast<uint2 *>(vc)[lane]=__ldcg(reinterpret_cast<const uint2 *>(p.v+h*HD)+lane);
            }
            __threadfence();
            group_bar();
            if(threadIdx.x==0)atomicAdd(p.prefill_ready+h*CSTRIDE,1u);
        }
    }''')
    source=source.replace('__device__ void tile_attention(', 'template <bool Prefill>\n__device__ void tile_attention(')
    source=source.replace('} else if (warp == 2 && pos < t1)', '} else if (!Prefill && warp == 2 && pos < t1)')
    source=source.replace('} else if (warp == 3 && pos < t1)', '} else if (!Prefill && warp == 3 && pos < t1)')
    for name in ('compute_loop','load_loop'):
        old=f'template <int F>\n__device__ void {name}(Smem<F> &S, const Params &p, Scheduler<F> &sched)'
        new=f'template <int F, bool Prefill>\n__device__ void {name}(Smem<F> &S, const Params &root, Scheduler<F> &sched)'
        assert source.count(old)==1,name
        source=source.replace(old,new)
    marker='        const Tile T = decode_tile(work.tile_idx, p);'
    assert source.count(marker)==2
    select=r'''        const int slot=Prefill?work.tile_idx%root.prefill_count:0;
        const int ticket=Prefill?work.tile_idx/root.prefill_count:work.tile_idx;
        const Params &p=Prefill?root.prefill_params[slot]:root;
        if constexpr(Prefill)if(ticket>=p.total_tiles)continue;
        const Tile T=decode_tile(ticket,p);'''
    source=source.replace(marker,select)
    old='        if (threadIdx.x == 0) wait_dependencies(S.c, p, T);'
    assert source.count(old)==1
    source=source.replace(old,r'''        if(threadIdx.x==0){
            if constexpr(Prefill){
                if(S.c.slot_tag!=slot){
                    S.c.slot_tag=slot;S.c.x_tag=-1;
                    for(int c=0;c<C_NUM;++c)S.c.dep_seen[c]=0;
                }
                if(T.phase==PH_ATTN){
                    const unsigned target=(T.layer+1)*p.prefill_count;
                    while(dps::ld_acquire(p.prefill_ready+(T.idx/ATTN_SPLITS)*CSTRIDE)<target){}
                }else wait_dependencies(S.c,p,T);
            }else wait_dependencies(S.c,p,T);
        }''')
    source=source.replace('tile_qkv<F>(S, p, T, ws)', 'tile_qkv<F,Prefill>(S, p, T, ws)')
    source=source.replace('tile_attention(S.c, p, T)', 'tile_attention<Prefill>(S.c, p, T)')
    old='template <int F>\n__global__ void __launch_bounds__(BLOCK_THREADS, 1) qwen_dps_kernel(const __grid_constant__ Params p)'
    assert source.count(old)==1
    source=source.replace(old,'template <int F, bool Prefill>\n__device__ __forceinline__ void qwen_dps_worker(const Params &p)')
    source=source.replace('        S.c.x_tag = -1;', '        S.c.x_tag = -1;S.c.slot_tag=-1;')
    source=source.replace('p.total_tiles, p.sched_mode};', '(Prefill?p.prefill_count*(T_STEP+T_LM):p.total_tiles), p.sched_mode};')
    source=source.replace('compute_loop<F>(S, p, sched)', 'compute_loop<F,Prefill>(S, p, sched)')
    source=source.replace('load_loop<F>(S, p, sched)', 'load_loop<F,Prefill>(S, p, sched)')
    # The two worker invocations reuse the same shared-memory barrier objects.
    old="""        compute_loop<F,Prefill>(S, p, sched);
    }
}"""
    new="""        compute_loop<F,Prefill>(S, p, sched);
    }
    __syncthreads();
#if DPS_REAL_MBARRIER
    if(threadIdx.x==0){
        for(int i=0;i<Smem<F>::W;i++){
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(dps::smem_u32(&S.w_full[i].hw)) : "memory");
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(dps::smem_u32(&S.w_empty[i].hw)) : "memory");
        }
        for(int i=0;i<Smem<F>::SST;i++){
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(dps::smem_u32(&S.sched.full[i].hw)) : "memory");
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(dps::smem_u32(&S.sched.empty[i].hw)) : "memory");
        }
        asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(dps::smem_u32(&S.sched.clc_bar.hw)) : "memory");
    }
#endif
    __syncthreads();
}"""
    assert source.count(old)==1
    source=source.replace(old,new)
    # Make the same checked workspace offsets available to the device initializer.
    begin=source.index('// host\nconstexpr size_t align256')
    end=source.index('struct DeviceCaps',begin)
    layout=source[begin:end]
    source=source[:begin]+source[end:]
    layout=layout.replace('constexpr size_t align256','__host__ __device__ constexpr size_t align256')
    layout=layout.replace('constexpr WorkspaceLayout workspace_layout()', '__host__ __device__ constexpr WorkspaceLayout workspace_layout()')
    layout=layout.replace('lm_part, total;', 'lm_part, base_bytes, prefill_params, prefill_ready, prefill_ws, total;')
    layout=layout.replace('    L.total     = o;', '''    L.base_bytes=o;
    L.prefill_params=o;o+=align256(129*sizeof(Params));
    L.prefill_ready=o;o+=512;
    L.prefill_ws=o;o+=128*L.base_bytes;
    L.total=o;''')
    wrapper=r'''
__device__ void prefill_barrier(unsigned *state) {
    __threadfence();__syncthreads();
    if(threadIdx.x==0){
        const unsigned generation=atomicAdd(state+1,0);
        if(atomicAdd(state,1)==gridDim.x-1){
            atomicExch(state,0);__threadfence();atomicAdd(state+1,1);
        }else while(atomicAdd(state+1,0)==generation){}
    }
    __syncthreads();
}

template <int F>
__global__ void __launch_bounds__(BLOCK_THREADS,1)
qwen_dps_kernel(const __grid_constant__ Params p) {
    if(!p.prefill_count){qwen_dps_worker<F,false>(p);return;}
    constexpr auto L=workspace_layout();
    const unsigned linear=blockIdx.x*blockDim.x+threadIdx.x,width=gridDim.x*blockDim.x;
    if(linear<(unsigned)p.prefill_count){
        Params local=p;
        unsigned char *ws=p.prefill_ws+(size_t)linear*L.base_bytes;
        local.sync=reinterpret_cast<unsigned *>(ws+L.sync);
        local.hidden=reinterpret_cast<half *>(ws+L.hidden);
        local.h1=reinterpret_cast<half *>(ws+L.h1);
        local.q=reinterpret_cast<half *>(ws+L.q);
        local.k=reinterpret_cast<half *>(ws+L.k);
        local.v=reinterpret_cast<half *>(ws+L.v);
        local.attn_out=reinterpret_cast<half *>(ws+L.attn_out);
        local.act=reinterpret_cast<half *>(ws+L.act);
        local.attn_part=reinterpret_cast<float *>(ws+L.attn_part);
        local.lm_part=reinterpret_cast<LmPart *>(ws+L.lm_part);
        local.n_pre=0;local.start_pos=p.start_pos+linear;local.tokens=p.tokens+linear;
        local.total_tiles=T_STEP+(linear==(unsigned)p.prefill_count-1?T_LM:0);
        local.trace=nullptr;local.trace_first=local.trace_count=0;
        p.prefill_params[linear]=local;
    }
    for(unsigned i=linear;i<(unsigned)p.prefill_count*C_NUM*CSTRIDE;i+=width){
        unsigned slot=i/(C_NUM*CSTRIDE),index=i%(C_NUM*CSTRIDE);
        reinterpret_cast<unsigned *>(p.prefill_ws+(size_t)slot*L.base_bytes)[index]=0;
    }
    unsigned *barrier=p.prefill_ready+NKV*CSTRIDE;
    prefill_barrier(barrier);
    qwen_dps_worker<F,true>(p);
    prefill_barrier(barrier);
    // PREFILL_COMPLETE
    if(!linear){
        Params local=p;
        const int outputs=(p.total_tiles-p.n_pre*T_STEP)/(T_STEP+T_LM);
        local.n_pre=0;local.prefill_count=0;
        local.total_tiles=(outputs-1)*(T_STEP+T_LM);
        local.start_pos=p.start_pos+p.prefill_count;
        local.tokens=p.tokens+p.prefill_count;local.output_log=p.output_log+1;
        if(p.eos_token>=0&&p.tokens[p.prefill_count]==p.eos_token)local.total_tiles=0;
        p.prefill_params[128]=local;
    }
    for(unsigned i=linear;i<C_NUM;i+=width)p.sync[i*CSTRIDE]=0;
    prefill_barrier(barrier);
    const Params &decode=p.prefill_params[128];
    if(decode.total_tiles)qwen_dps_worker<F,false>(decode);
}
'''
    marker='template <int F, bool Prefill>\n__device__ __forceinline__ void qwen_dps_worker'
    assert source.count(marker)==1
    source=source.replace(marker,layout+'\n'+marker)
    marker='__global__ void qwen_dps_probe'
    assert source.count(marker)==1
    source=source.replace(marker,wrapper+'\n'+marker)
    old='    p.trace_count = a->trace_count;'
    assert source.count(old)==1
    source=source.replace(old,old+'''
    p.prefill_count=(mode==dps::kSchedStatic&&a->n_prompt>1&&a->n_prompt<=128&&!DPS_TRACE)?a->n_prompt:0;
    p.prefill_params=p.prefill_count?reinterpret_cast<Params *>(ws+L.prefill_params):nullptr;
    p.prefill_ready=p.prefill_count?reinterpret_cast<unsigned *>(ws+L.prefill_ready):nullptr;
    p.prefill_ws=p.prefill_count?ws+L.prefill_ws:nullptr;
    if(p.prefill_count)
        if((err=cudaMemsetAsync(p.prefill_ready,0,512,stream))!=cudaSuccess)return err;''')
    # Match the public AOT adapter's normal global-entry signature spelling.
    source=source.replace('__launch_bounds__(BLOCK_THREADS,1)\nqwen_dps_kernel', '__launch_bounds__(BLOCK_THREADS, 1) qwen_dps_kernel')
    return source
