# SPDX-License-Identifier: MIT
"""Observe original CUTLASS/FlashInfer parameter types in the sole host build."""
import argparse
import json
from pathlib import Path
import subprocess

from kernels.capture.image.metadata import producer_commit
from tools.paths import paths


def plan(output,receipt,attention_config=None):
    output = Path(output).resolve()
    if not output.is_relative_to(paths['build'].resolve()):
        raise ValueError('Host layout observer belongs in the sole canonical build')
    site = paths['venvs']/'perf-sglang/lib/python3.12/site-packages'
    source = Path(__file__).with_name('blockscaled_layout.cpp')
    # The original FlashInfer build uses its vendored CCCL ahead of CTK.
    # In particular its uint_fastdiv owns cuda::fast_mod_div from that tree.
    original=site/'flashinfer/data'
    includes = [original/'cccl/cub',original/'cccl/libcudacxx/include',original/'cccl/thrust',
                original/'cutlass/include',paths['cuda']/'include']
    defines=[]
    if attention_config is not None:
        attention_config=Path(attention_config).resolve()
        if not attention_config.is_file():raise FileNotFoundError('Original generated attention config missing: '+str(attention_config))
        includes.append(site/'flashinfer/data/include')
        defines=['-DMODELOS_PAGED_CONFIG="'+str(attention_config)+'"','-DFLASHINFER_ENABLE_BF16','-DFLASHINFER_ENABLE_FP8_E4M3']
    compiler = paths['cuda']/'bin/nvcc'
    runtime = site/'nvidia/cu13/lib/libcudart.so.13'
    for path in [source, compiler, runtime, *includes]:
        if not path.exists():
            raise FileNotFoundError('Original layout input missing: '+str(path))
    command = [str(compiler),'-x','cu','-std=c++17','-arch=sm_120a',
               '--expt-relaxed-constexpr','--cudart=none','--cudadevrt=none','-O0',
               *defines,*['-I'+str(path) for path in includes],str(source),'-L'+str(runtime.parent),'-l:libcudart.so.13',
               '-Xlinker','-rpath','-Xlinker',str(runtime.parent),'-o',str(output/'blockscaled-layout')]
    return dict(command=command,source=str(source),includes=list(map(str,includes)),output=str(output),receipt=str(Path(receipt).resolve()),
                source_commit=producer_commit(),runtime=str(runtime),attention_config=str(attention_config) if attention_config is not None else None,
                boundary='Host type sizes and member offsets only; no GPU context, device function, launch or Image build')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True, help='New raw result directory, retained separately from the replaceable tool')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--attention-config',type=Path,help='Original generated FlashInfer config; observe its PagedParams without copying/rebuilding kernels')
    args = parser.parse_args()
    receipt = plan(args.output,args.receipt,args.attention_config)
    if args.dry_run:
        print(json.dumps(receipt, indent=2))
        return 0
    output=Path(receipt['output']);output.mkdir(parents=True,exist_ok=True)
    evidence=Path(receipt['receipt']);evidence.mkdir(parents=True,exist_ok=False)
    receipt['complete']=False
    (evidence/'inputs.json').write_text(json.dumps(receipt,indent=2)+'\n')
    with (evidence/'compile.log').open('w') as log:
        result=subprocess.run(receipt['command'],stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        receipt.update(compiler_returncode=result.returncode,error='Original CUTLASS host layout link/compile failed')
        (evidence/'result.json').write_text(json.dumps(receipt,indent=2)+'\n')
        raise RuntimeError('Original CUTLASS host layout compile failed; see '+str(evidence/'compile.log'))
    result=subprocess.run([str(output/'blockscaled-layout')],capture_output=True,text=True,check=True)
    layout=json.loads(result.stdout)
    (evidence/'layout.json').write_text(json.dumps(layout,indent=2)+'\n')
    receipt.update(complete=True,layout=layout)
    (evidence/'result.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
