"""The original Strata host rotary library, through Rust's offline ABI.

Derived objects live in the sole canonical build. Startup registration is
removed from the unchanged translation unit; section collection retains only
its host builder/scaling methods, so this tool never initializes CUDA.
"""
import argparse
import fcntl
import os
from pathlib import Path
import struct
import subprocess
from tools.paths import paths


def configuration(arguments, metadata):
    """generate.cpp's CLI > GGUF > RopeScaling defaults; arithmetic is upstream."""
    parser=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument('--max-context',type=int,required=True)
    parser.add_argument('--rope-scaling',choices=('none','linear','yarn'))
    for name,default in [('rope-scale',0),('rope-freq-base',0),('rope-freq-scale',0),
            ('yarn-orig-ctx',0),('yarn-ext-factor',-1),('yarn-attn-factor',1),
            ('yarn-beta-fast',32),('yarn-beta-slow',1)]:
        parser.add_argument('--'+name,type=float,default=default)
    args,_=parser.parse_known_args(arguments)
    prefix=metadata['general.architecture']+'.rope.'
    kind=args.rope_scaling or metadata.get(prefix+'scaling.type','none')
    kinds={'none':0,'linear':1,'yarn':2}
    if kind not in kinds:raise ValueError('Unsupported rotary scaling: '+kind)
    base=(args.rope_freq_base if args.rope_freq_base>0 else
          metadata.get(prefix+'freq_base',1e7) if metadata.get(prefix+'freq_base',0)>1 else 1e7)
    factor=(args.rope_scale if args.rope_scale>0 else
            metadata.get(prefix+'scaling.factor',1) if metadata.get(prefix+'scaling.factor',0)>1 else 1)
    original=(args.yarn_orig_ctx if args.yarn_orig_ctx>0 else
              metadata.get(prefix+'scaling.original_context_length',262144)
              if metadata.get(prefix+'scaling.original_context_length',0)>=1 else 262144)
    ext=args.yarn_ext_factor if args.yarn_ext_factor>=0 else int(kind=='yarn')
    values=[base,factor,args.rope_freq_scale,original,ext,args.yarn_attn_factor,args.yarn_beta_fast,args.yarn_beta_slow]
    if kind=='none':values=[base,1,0,262144,0,1,32,1]
    return args.max_context,kinds[kind],values


def tables(arguments, metadata, dimensions):
    positions,kind,values=configuration(arguments,metadata)
    parent=paths['build']/'capture'
    parent.mkdir(parents=True,exist_ok=True)
    with (parent/'rotary.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        output=parent/'rotary';output.mkdir(exist_ok=True)
        source=paths['offload_legacy_state']/'annotated-source'
        binary=output/'original.o'
        command=[str(paths['cuda']/'bin/nvcc'),'-O1','-std=c++20','-c',
            '-Xcompiler=-ffunction-sections,-fdata-sections,-fkeep-inline-functions',
            '-I'+str(source/'include'),str(source/'src/kernels/cuda/rope.cu'),'-o',str(binary)]
        subprocess.run(command,check=True)
        subprocess.run(['objcopy','--remove-section=.init_array*','--remove-section=.rela.init_array*',str(binary)],check=True)
        raw=subprocess.check_output(['nm','--defined-only',str(binary)],text=True)
        symbols=[line.split()[-1] for line in raw.splitlines() if len(line.split())==3]
        decoded=subprocess.check_output(['c++filt',*symbols],text=True).splitlines()
        declarations=[('build','strata::kernels::build_rope_table(int, strata::kernels::RopeScaling const&, int, float*, float*)',
            '(dims:i32,scaling:*const Scaling,positions:i32,cos:*mut f32,sin:*mut f32)'),
            ('kernel_args','strata::kernels::RopeScaling::kernel_args(int) const','(scaling:*const Scaling,dims:i32)->Arguments'),
            ('invalid','strata::kernels::rope_scaling_invalid(strata::kernels::RopeScaling const&)',
             '(scaling:*const Scaling)->*const core::ffi::c_char')]
        bindings=[]
        for name,original,signature in declarations:
            symbol,=(s for s,n in zip(symbols,decoded) if n==original)
            bindings.append(f'#[link_name="{symbol}"] fn {name}{signature};')
        abi=output/'abi.rs';abi.write_text('extern "C" {\n'+'\n'.join(bindings)+'\n}\n')
        tool=output/'rotary-table'
        subprocess.run(['rustc','--edition=2021','-O',str(Path(__file__).with_suffix('.rs')),'-o',str(tool),
            '-C','link-arg='+str(binary),'-C','link-arg=-Wl,--gc-sections','-C','link-arg=-lstdc++'],
            env=dict(os.environ,MODELOS_ROTARY_ABI=str(abi)),check=True)
        payload=subprocess.check_output([str(tool),str(dimensions),str(positions),str(kind),*map(str,values)])
    expected=24+positions*(dimensions//2)*4*2
    if len(payload)!=expected:raise ValueError('Original rotary builder returned an incomplete table')
    scalar=dict(zip(('theta_scale','freq_scale','corr_low','corr_high','ext_factor','attn_factor'),struct.unpack_from('<6I',payload)))
    return dict(scalar,max_pos=positions,mrope=0,cos=0,sin=0),payload[24:]
