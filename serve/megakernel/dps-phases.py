"""Low-rate device timestamps for warm-request phase attribution only."""
def patch(source):
    fast='// PREFILL_COMPLETE' in source
    helper=r'''
__device__ __forceinline__ unsigned long long phase_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
'''
    marker='template <int F>\n__device__ void tile_lm('
    assert source.count(marker)==1
    source=source.replace(marker,helper+marker)
    marker='    const int warp = threadIdx.x >> 5;\n\n    if (threadIdx.x == 0) {'
    assert source.count(marker)==1
    source=source.replace(marker,'''    const int warp = threadIdx.x >> 5;
    if(threadIdx.x==0)
        atomicCAS(reinterpret_cast<unsigned long long *>(p.sync+2),0ULL,phase_clock());

    if (threadIdx.x == 0) {''')
    marker='            p.output_log[T.step - p.n_pre] = bi;'
    assert source.count(marker)==1
    if fast:
        clock=r'''
            const auto tick=phase_clock();
            unsigned *target=p.prefill_params?p.prefill_params[128].sync:p.sync;
            if(p.prefill_count||(!p.prefill_params&&T.step==p.n_pre))
                *reinterpret_cast<unsigned long long *>(target+6)=tick;
            *reinterpret_cast<unsigned long long *>(target+C_QKV*CSTRIDE+2)=tick;'''
    else:
        clock=r'''
            const auto tick=phase_clock();
            if(T.step==p.n_pre)*reinterpret_cast<unsigned long long *>(p.sync+6)=tick;
            *reinterpret_cast<unsigned long long *>(p.sync+C_QKV*CSTRIDE+2)=tick;'''
    source=source.replace(marker,marker+clock)
    call='compute_loop<F,Prefill>' if fast else 'compute_loop<F>'
    marker='        '+call+'(S, p, sched);\n    }\n'
    assert source.count(marker)==1
    source=source.replace(marker,'        '+call+'''(S, p, sched);
    }
    __syncthreads();
    if(threadIdx.x==0)
        atomicMax(reinterpret_cast<unsigned long long *>(p.sync+4),phase_clock());
''')
    if fast:
        marker='    const unsigned linear=blockIdx.x*blockDim.x+threadIdx.x,width=gridDim.x*blockDim.x;'
        assert source.count(marker)==1
        source=source.replace(marker,marker+'''
    if(!linear){
        atomicCAS(reinterpret_cast<unsigned long long *>(p.sync+2),0ULL,phase_clock());
        p.prefill_params[128]=p;
    }''')
        marker='    if(decode.total_tiles)qwen_dps_worker<F,false>(decode);'
        assert source.count(marker)==1
        source=source.replace(marker,marker+'''
    __syncthreads();
    if(threadIdx.x==0)
        atomicMax(reinterpret_cast<unsigned long long *>(p.sync+4),phase_clock());''')
    return source
