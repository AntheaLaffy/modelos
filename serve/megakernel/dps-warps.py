"""Coverage-preserving warp-count adaptation of upstream DPS tile routines."""
def patch(source, threads):
    assert threads % 64 == 0 and threads >= 256
    warps = threads // 32 - 2
    source = source.replace('constexpr int COMPUTE_WARPS   = 8;', f'constexpr int COMPUTE_WARPS   = {warps};')
    source = source.replace('constexpr int LOAD_WARP       = 8;', 'constexpr int LOAD_WARP       = COMPUTE_WARPS;')
    source = source.replace('constexpr int SCHED_WARP      = 9;', 'constexpr int SCHED_WARP      = COMPUTE_WARPS + 1;')
    source = source.replace('constexpr int BLOCK_THREADS   = 320;', 'constexpr int BLOCK_THREADS   = COMPUTE_THREADS + 64;')
    source = source.replace('red[D_CHUNKS * COMPUTE_WARPS]', 'red[D_CHUNKS * cmax(COMPUTE_WARPS, 2 * D_CHUNK_ROWS)]')
    marker = '    const int tid = threadIdx.x;   // 256 threads x 4 elements'
    assert source.count(marker) == 1
    source = source.replace(marker, r'''
    if constexpr (COMPUTE_THREADS != 256) {
        const int tid = threadIdx.x;
        float local = 0.f;
        for (int i=tid; i<H/4; i+=COMPUTE_THREADS) {
            const uint2 raw=__ldcg(reinterpret_cast<const uint2 *>(src)+i);
            const half2 *x=reinterpret_cast<const half2 *>(&raw);
            const float2 a=__half22float2(x[0]),b=__half22float2(x[1]);
            local += a.x*a.x+a.y*a.y+b.x*b.x+b.y*b.y;
        }
        const float rstd=rsqrtf(group_sum(S,local)/(float)H+EPS);
        for (int i=tid; i<H/4; i+=COMPUTE_THREADS) {
            const uint2 raw=__ldcg(reinterpret_cast<const uint2 *>(src)+i);
            const uint2 wr=__ldg(reinterpret_cast<const uint2 *>(w)+i);
            const half2 *x=reinterpret_cast<const half2 *>(&raw),*n=reinterpret_cast<const half2 *>(&wr);
            const float2 a=__half22float2(x[0]),b=__half22float2(x[1]),na=__half22float2(n[0]),nb=__half22float2(n[1]);
            uint2 out;half2 *o=reinterpret_cast<half2 *>(&out);
            o[0]=__floats2half2_rn(na.x*h2f_round(a.x*rstd),na.y*h2f_round(a.y*rstd));
            o[1]=__floats2half2_rn(nb.x*h2f_round(b.x*rstd),nb.y*h2f_round(b.y*rstd));
            reinterpret_cast<uint2 *>(S.xs)[i]=out;
        }
        group_bar();
        return;
    }
''' + marker)
    source = source.replace('QKV_ROWS % QKV_CHUNK_ROWS == 0 && QKV_CHUNK_ROWS % COMPUTE_WARPS == 0', 'QKV_ROWS % QKV_CHUNK_ROWS == 0')
    source = source.replace('GU_CHUNK_ROWS == COMPUTE_WARPS && GU_ROWS % GU_CHUNK_ROWS == 0', 'GU_ROWS % GU_CHUNK_ROWS == 0')
    source = source.replace('D_CHUNK_ROWS * 2 == COMPUTE_WARPS && D_ROWS % D_CHUNK_ROWS == 0', 'COMPUTE_WARPS % 2 == 0 && D_ROWS % D_CHUNK_ROWS == 0')
    source = source.replace('O_ROWS == COMPUTE_WARPS', 'COMPUTE_WARPS >= 4 && O_ROWS > 0')
    # Both attention merges produce exactly 2*HD elements, irrespective of CTA width.
    start = source.index('__device__ void tile_attention(')
    end = source.index('\ntemplate <int F>\n__device__ void tile_oproj',start)
    attn = source[start:end]
    marker = '        const int j = tid >> 7, d = tid & (HD - 1);'
    assert attn.count(marker) == 2
    attn = attn.replace(marker, '        for (int index=tid; index<2*HD; index+=COMPUTE_THREADS) {\n        const int j=index>>7,d=index&(HD-1);')
    old = '        if (d == 0) { part[0] = M; part[1] = L; }\n    }'
    assert attn.count(old) == 1
    attn = attn.replace(old, '        if (d == 0) { part[0] = M; part[1] = L; }\n        }\n    }')
    old = '        p.attn_out[(2 * h + j) * HD + d] = __float2half(A / L);\n        group_bar();'
    assert attn.count(old)==1
    attn = attn.replace(old, '        p.attn_out[(2 * h + j) * HD + d] = __float2half(A / L);\n        }\n        group_bar();')
    source = source[:start]+attn+source[end:]
    # O/GU have eight rows per chunk; cover those rows, not one row per physical warp.
    start=source.index('    const float d = dot_row<F, NJ>(st + warp * rb',source.index('__device__ void tile_oproj'))
    end=source.index('    stage_release(S, ws);',start)
    body=source[start:end].replace('warp * rb','r * rb').replace('warp * sb','r * sb').replace('T.idx * O_ROWS + warp','T.idx * O_ROWS + r')
    source=source[:start]+'    for(int r=warp;r<O_ROWS;r+=COMPUTE_WARPS){\n'+body+'    }\n'+source[end:]
    start=source.index('        const float g = h2f_round(',source.index('__device__ void tile_gateup'))
    end=source.index('\n    }\n    group_bar();',start)
    body=source[start:end].replace('        stage_release(S, ws);\n','')
    body=body.replace('warp * rb','r * rb').replace('warp * sb','r * sb').replace('GU_CHUNK_ROWS + warp','GU_CHUNK_ROWS + r').replace('c * GU_CHUNK_ROWS + warp','c * GU_CHUNK_ROWS + r')
    source=source[:start]+'        for(int r=warp;r<GU_CHUNK_ROWS;r+=COMPUTE_WARPS){\n'+body+'\n        }\n        stage_release(S, ws);'+source[end:]
    # Down projection retains the original two-warps-per-row reduction.
    start=source.index('    const int r = warp >> 1, khalf = warp & 1;',source.index('__device__ void tile_down'))
    end=source.index('\n    group_bar();',start)
    old=source[start:end]
    new=r'''    const int khalf = warp & 1;
    uint4 x[NJ * XU<F>];
    load_x<F,NJ>(S.c,khalf*(I/2),x);
    #pragma unroll 1
    for(int c=0;c<D_CHUNKS;++c){
        const uint8_t *st=stage_wait(S,ws);
        for(int r=warp>>1;r<D_CHUNK_ROWS;r+=COMPUTE_WARPS/2){
            const float part=dot_row<F,NJ>(st+r*rb,st+D_CHUNK_ROWS*rb+r*sb,khalf*NJ*32,x);
            if(lane==0)S.c.red[c*2*D_CHUNK_ROWS+2*r+khalf]=part;
        }
        stage_release(S,ws);
    }'''
    source=source[:start]+new+source[end:]
    source=source.replace('(threadIdx.x / D_CHUNK_ROWS) * COMPUTE_WARPS + 2 * (threadIdx.x % D_CHUNK_ROWS)',
                          '(threadIdx.x / D_CHUNK_ROWS) * 2 * D_CHUNK_ROWS + 2 * (threadIdx.x % D_CHUNK_ROWS)')
    return source
