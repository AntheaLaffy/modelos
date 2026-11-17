# SPDX-License-Identifier: MIT
"""Observe original parallel GDN prefill ABI; no GPU or kernel generation."""
import argparse
import json
from pathlib import Path
import struct
from models.qwen3_5.capture import packed
from kernels.capture.recording.inventory import elf_sections,parameter_layout

STAGES=(
 ('Convolution','_causal_conv1d_fwd_kernel',('x_ptr','w_ptr','initial_states_ptr','cache_indices_ptr','has_initial_states_ptr','query_start_loc_ptr','o_ptr')),
 ('Gating','fused_gdn_gating_kernel',('g','beta_output','A_log','a','b','dt_bias')),
 ('L2','l2norm_fwd_kernel',('x','y')),
 ('Cumsum','chunk_local_cumsum_scalar_kernel',('s','o','cu_seqlens','chunk_indices')),
 ('Kkt','chunk_gated_delta_rule_fwd_kkt_solve_kernel',('k','g','beta','A','cu_seqlens','chunk_indices')),
 ('Recompute','recompute_w_u_fwd_kernel',('k','v','beta','w','u','A','g','cu_seqlens','chunk_indices')),
 ('State','chunk_gated_delta_rule_fwd_kernel_h_blockdim64',('k','v','w','v_new','g','h','initial_state','initial_state_indices','cu_seqlens','chunk_offsets')),
 ('Output','chunk_fwd_kernel_o',('q','k','v','h','g','o','cu_seqlens','chunk_indices')),
 ('Norm','_layer_norm_fwd_1pass_kernel',('X','Y','W','Z','Rstd')),
)
WIDTHS={'torch.bfloat16':2,'torch.float32':4,'torch.int32':4,'torch.int64':8,'torch.bool':1}
def bits(v):return struct.unpack('<I',struct.pack('<f',v))[0]
def extent(t):return WIDTHS[t['dtype']]*(1+sum((n-1)*s for n,s in zip(t['shape'],t['stride'])))
def require(args,**expected):
    for key,value in expected.items():
        if args.get(key)!=value:raise ValueError('Unsupported original prefill specialization: '+key)
def observed(rows,predicate,name):
    result=next((row for row in rows if predicate(row)),None)
    if result is None:raise ValueError('Missing original prefill observation: '+name)
    return result

def facts(stage,a):
    """Only declared scalar/constexpr facts enter private Image records."""
    words=lambda *keys:[a[k] for k in keys]
    flags=lambda *keys:sum(int(a[k])<<i for i,k in enumerate(keys))
    if stage=='Convolution':return words('BLOCK_M','BLOCK_N','dim','num_cache_lines','KERNEL_WIDTH','stride_x_token')
    if stage=='Gating':return words('NUM_HEADS','BLK_HEADS','seq_len')+[bits(a['beta']),bits(a['threshold'])]+words('stride_a','stride_b')
    if stage=='L2':return words('D','BT','BD')+[bits(a['eps'])]
    if stage=='Cumsum':return words('H','BT')+[flags('REVERSE','HAS_SCALE','IS_VARLEN','HEAD_FIRST')]
    if stage=='Kkt':return words('H','Hg','K','BT','BC','BK')+[flags('USE_G','IS_VARLEN')]
    if stage=='Recompute':return words('H','Hg','K','V','BT','BK','BV')+[int(a['IS_VARLEN'])]
    if stage=='State':return words('H','Hg','K','V','BT','BV')+[flags('USE_G','USE_GK','USE_INITIAL_STATE','INPLACE_UPDATE','SAVE_NEW_VALUE','IS_VARLEN','USE_EXP2','TRACK_STATE')]+words('stride_init_state','NT_BUCKET')
    if stage=='Output':return words('H','Hg','K','V','BT','BK','BV')+[bits(a['scale']),flags('USE_G','IS_VARLEN')]
    if stage=='Norm':return words('BLOCK_N','ROWS_PER_BLOCK')+[bits(a['eps'])]+words('N','Z_HEADS')+[flags('HAS_BIAS','HAS_Z','Z_IS_3D','NORM_BEFORE_GATE','IS_RMS_NORM','QUANT')]+words('stride_z_token','stride_z_head','stride_z_row')
    raise ValueError('Unknown original prefill stage: '+stage)

def decode(inventory,phase=None):
    data=json.loads(Path(inventory).read_text())
    phase=phase or observed(data['triton'],lambda t:t['name']==STAGES[0][1] and t['phase'].startswith('production-'),'production convolution')['phase']
    logical=[];launches=[];cases=[]
    for stage,name,roles in STAGES:
        source=observed(data['triton'],lambda t:t['name']==name and t['phase']==phase,name+'/'+phase)
        launch=observed(data['launches'],lambda l:(l['pid'],l['function'],l['phase'],l['name'])==(source['pid'],source['function'],phase,name),'driver/'+name)
        if len(launch['module_paths'])!=1:raise ValueError('Unresolved original prefill module: '+name)
        module=Path(launch['module_paths'][0]);abi=parameter_layout(elf_sections(module)[0],name)
        if abi!=[(p['index'],p['offset'],p['size']) for p in launch['parameters']]:raise ValueError('Original prefill ELF ABI differs: '+name)
        raw=packed(launch['parameters'])
        if raw[-16:]!=bytes(16):raise ValueError('Original prefill uses non-null Triton scratch: '+name)
        views=[]
        for i,role in enumerate(roles):
            t=source['arguments'][role];offset=72+(i-8)*8 if stage=='State' and i>=8 else i*8
            if struct.unpack_from('<Q',raw,offset)[0]!=t['pointer']:raise ValueError('Logical view differs from observed original argument: '+name+'/'+role)
            views.append(dict(name=role,address=t['pointer'],bytes=extent(t),shape=t['shape'],stride=t['stride'],dtype=t['dtype']))
        cases.append(dict(stage=stage,name=name,module=str(module),phase=phase,abi=abi,views=views,grid=launch['grid'],block=launch['block'],shared=launch['dynamic_shared'],parameters=raw.hex()))
        logical.append(source['arguments']);launches.append(launch)
    c,g,l,u,k,r,h,o,n=logical
    require(c,HAS_BIAS=False,HAS_INITIAL_STATES=True,HAS_CACHE=True,IS_CONTINUOUS_BATCHING=True,USE_PAD_SLOT=True,SILU_ACTIVATION=True,pad_slot_id=-1,USE_BLOCK_TABLE=False)
    require(g,seq_len=1,beta=1.0,threshold=20.0)
    require(l,BD=l['D'])
    require(u,REVERSE=False,HAS_SCALE=False,IS_VARLEN=True,HEAD_FIRST=False)
    require(k,USE_G=True,IS_VARLEN=True,BC=16,BK=64)
    require(r,IS_VARLEN=True,BK=64,BV=64)
    require(h,USE_G=True,USE_GK=False,USE_INITIAL_STATE=True,INPLACE_UPDATE=True,SAVE_NEW_VALUE=True,IS_VARLEN=True,NT_BUCKET=0,USE_EXP2=False,TRACK_STATE=False,BV=32)
    require(o,USE_G=True,IS_VARLEN=True,BK=o['K'],BV=64)
    require(n,HAS_BIAS=False,HAS_Z=True,Z_IS_3D=True,NORM_BEFORE_GATE=True,IS_RMS_NORM=True,ACTIVATION='swish',QUANT=False,stride_z_row=0)
    kh,vh,kd,vd=k['Hg'],k['H'],k['K'],h['V']
    tokens=c['seqlen'];sequences=c['cache_indices_ptr']['shape'][0];chunks=u['chunk_indices']['shape'][0]
    if sequences!=1:raise ValueError('This source observation needs a witnessed multi-sequence length table')
    spec=[kh,vh,kd,vd,c['KERNEL_WIDTH'],c['num_cache_lines'],c['BLOCK_M'],c['BLOCK_N'],g['BLK_HEADS'],l['BT'],k['BT'],n['ROWS_PER_BLOCK'],bits(l['eps']),bits(o['scale'])]
    channels=2*kh*kd+vh*vd;packed_stride=channels+vh*vd
    require(c,dim=channels,stride_x_dim=1,stride_x_token=packed_stride,stride_w_dim=c['KERNEL_WIDTH'],stride_w_width=1,
            stride_istate_seq=channels*(c['KERNEL_WIDTH']-1),stride_istate_dim=c['KERNEL_WIDTH']-1,stride_istate_token=1,stride_o_dim=1,stride_o_token=channels)
    require(g,NUM_HEADS=vh,stride_a=2*vh,stride_b=2*vh)
    require(l,T=tokens*kh,D=kd);require(u,T=tokens,H=vh,BT=k['BT'])
    require(r,T=tokens,H=vh,Hg=kh,K=kd,V=vd,BT=k['BT'])
    require(h,T=tokens,H=vh,Hg=kh,K=kd,BT=k['BT'],stride_init_state=vh*vd*kd,stride_track_state=0)
    require(o,T=tokens,H=vh,Hg=kh,K=kd,V=vd,BT=k['BT'])
    require(n,M=tokens*vh,N=vd,Z_HEADS=vh,BLOCK_N=vd,stride_x_row=vd,stride_y_row=vd,stride_z_token=packed_stride,stride_z_head=vd,eps=l['eps'])
    if chunks!=(tokens+spec[10]-1)//spec[10]:raise ValueError('Original chunk table extent differs')
    if any(v['block'][1:]!=[1,1] for v in launches):raise ValueError('Original prefill has another thread geometry')
    raw=bytearray(struct.pack('<8s18I',b'MOSGDP01',*spec,tokens,sequences,chunks,tokens))
    for launch in launches:raw+=struct.pack('<2I',launch['block'][0],launch['dynamic_shared'])
    for case in cases:
        raw+=struct.pack('<I',len(case['views']))
        for view in case['views']:raw+=struct.pack('<QQ',view['address'],view['bytes'])
        params=bytes.fromhex(case['parameters']);raw+=struct.pack('<8I',*case['grid'],*case['block'],case['shared'],len(params))+params
    report=dict(format='modelos-qwen35-prefill-source-v1',inventory=str(Path(inventory).resolve()),phase=phase,specialization=spec,shape=[tokens,sequences,chunks,tokens],cases=cases,
        boundary='Original production direct-launch prefill tensor views, constexpr facts and ELF ABI; driver classes retain one representative per symbol/geometry/phase, not the full launch sequence or all pointer variants. No GPU, kernel generation, dense QKV materialization, whole-model prefill or numerical/timing qualification')
    return bytes(raw),report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inventory',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--phase');p.add_argument('--modules',type=Path);a=p.parse_args()
    raw,report=decode(a.inventory,a.phase);a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as f:f.write(raw)
    with a.output.with_suffix('.json').open('x') as f:json.dump(report,f,indent=2)
    if a.modules:
        with a.modules.open('x') as f:
            for c in report['cases']:f.write('\t'.join([c['module'],c['name'],str(len(bytes.fromhex(c['parameters']))),';'.join('%d,%d,%d'%tuple(v) for v in c['abi'])])+'\n')
    print(json.dumps(dict(entries=len(report['cases']),bytes=len(raw),shape=report['shape'],boundary=report['boundary'])))
if __name__=='__main__':main()
