"""Shrink all DMA chunks while preserving tile outputs and arithmetic."""
import re

def patch(source, divisor):
    assert divisor in (2,4)
    for name,original in [('QKV_CHUNK_ROWS',16),('GU_CHUNK_ROWS',8),('D_CHUNK_ROWS',4),('LM_CHUNK_ROWS',16)]:
        pattern=rf'(constexpr int {name}\s*=\s*){original};'
        source,n=re.subn(pattern,lambda m:m[1]+str(original//divisor)+';',source)
        assert n==1,(name,n)
    marker='constexpr int T_O             = H / O_ROWS;'
    assert source.count(marker)==1
    source=source.replace(marker, f'constexpr int O_CHUNK_ROWS=O_ROWS/{divisor};\nconstexpr int O_CHUNKS=O_ROWS/O_CHUNK_ROWS;\n'+marker)
    source=source.replace('tile_bytes<F>(O_ROWS, QS)','tile_bytes<F>(O_CHUNK_ROWS, QS)')
    source,n=re.subn(r'(case PH_OPROJ:\s+return )1;',r'\g<1>O_CHUNKS;',source)
    assert n==1
    old='add_rows<F>(ch, lw.o, QS, T.idx * O_ROWS, O_ROWS, 0, O_ROWS * row_bytes<F>(QS));'
    assert source.count(old)==1
    source=source.replace(old,'add_rows<F>(ch,lw.o,QS,T.idx*O_ROWS+c*O_CHUNK_ROWS,O_CHUNK_ROWS,0,O_CHUNK_ROWS*row_bytes<F>(QS));')
    start=source.index('template <int F>\n__device__ void tile_oproj(')
    end=source.index('template <int F>\n__device__ void tile_gateup(',start)
    function=r'''template <int F>
__device__ void tile_oproj(Smem<F> &S,const Params &p,const Tile &T,RingState<F> &ws) {
    constexpr int rb=row_bytes<F>(QS),sb=scale_bytes<F>(QS),NJ=lane_groups<F>(QS);
    const int tag=x_tag(T);
    if(S.c.x_tag!=tag){
        prep_copy(S.c,p.attn_out,QS);
        if(threadIdx.x==0)S.c.x_tag=tag;
    }
    uint4 x[NJ*XU<F>];
    load_x<F,NJ>(S.c,0,x);
    const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
    for(int c=0;c<O_CHUNKS;++c){
        const uint8_t *st=stage_wait(S,ws);
        for(int r=warp;r<O_CHUNK_ROWS;r+=COMPUTE_WARPS){
            const float d=dot_row<F,NJ>(st+r*rb,st+O_CHUNK_ROWS*rb+r*sb,0,x)*p.layers[T.layer].o.gscale;
            if(lane==0){
                const int row=T.idx*O_ROWS+c*O_CHUNK_ROWS+r;
                p.h1[row]=__float2half(ldcg_h(layer_input(p,T)+row)+h2f_round(d));
            }
        }
        stage_release(S,ws);
    }
    group_bar();
    if(threadIdx.x==0)signal_done(p,C_OPROJ);
}

'''
    return source[:start]+function+source[end:]
