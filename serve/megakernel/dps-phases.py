"""Low-rate device timestamps for warm-request phase attribution only."""
def patch(source):
    marker='template <int F>\n__global__ void __launch_bounds__'
    assert source.count(marker)==1
    helper=r'''
__device__ __forceinline__ unsigned long long phase_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
'''
    source=source.replace(marker,helper+marker)
    marker='    const int warp = threadIdx.x >> 5;\n\n    if (threadIdx.x == 0) {'
    assert source.count(marker)==1
    source=source.replace(marker,'''    const int warp = threadIdx.x >> 5;
    if(threadIdx.x==0)
        atomicCAS(reinterpret_cast<unsigned long long *>(p.sync+2),0ULL,phase_clock());

    if (threadIdx.x == 0) {''')
    marker='            p.output_log[T.step - p.n_pre] = bi;'
    assert source.count(marker)==1
    source=source.replace(marker,marker+'''
            const auto tick=phase_clock();
            if(T.step==p.n_pre)*reinterpret_cast<unsigned long long *>(p.sync+6)=tick;
            *reinterpret_cast<unsigned long long *>(p.sync+C_QKV*CSTRIDE+2)=tick;''')
    # The helper must be declared before tile_lm, which records first/last output.
    source=source.replace(helper,'')
    marker='template <int F>\n__device__ void tile_lm('
    assert source.count(marker)==1
    source=source.replace(marker,helper+marker)
    marker='        compute_loop<F>(S, p, sched);\n    }\n}'
    assert source.count(marker)==1
    source=source.replace(marker,'''        compute_loop<F>(S, p, sched);
    }
    __syncthreads();
    if(threadIdx.x==0)
        atomicMax(reinterpret_cast<unsigned long long *>(p.sync+4),phase_clock());
}''')
    return source
