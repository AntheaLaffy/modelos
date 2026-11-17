# SPDX-License-Identifier: MIT
"""Compile a host-only original CUTLASS Params layout observer in the sole build."""
import argparse
import json
from pathlib import Path
import subprocess

from kernels.capture.image.metadata import producer_commit
from tools.paths import paths


def plan(output,receipt):
    output = Path(output).resolve()
    if not output.is_relative_to(paths['build'].resolve()):
        raise ValueError('Host layout observer belongs in the sole canonical build')
    site = paths['venvs']/'perf-sglang/lib/python3.12/site-packages'
    source = Path(__file__).with_name('blockscaled_layout.cpp')
    includes = [site/'flashinfer/data/cutlass/include', paths['cuda']/'include']
    compiler = paths['cuda']/'bin/nvcc'
    runtime = site/'nvidia/cu13/lib/libcudart.so.13'
    for path in [source, compiler, runtime, *includes]:
        if not path.exists():
            raise FileNotFoundError('Original layout input missing: '+str(path))
    command = [str(compiler),'-x','cu','-std=c++17','-arch=sm_120a',
               '--expt-relaxed-constexpr','--cudart=none','--cudadevrt=none','-O0',
               *['-I'+str(path) for path in includes],str(source),'-L'+str(runtime.parent),'-l:libcudart.so.13',
               '-Xlinker','-rpath','-Xlinker',str(runtime.parent),'-o',str(output/'blockscaled-layout')]
    return dict(command=command,source=str(source),includes=list(map(str,includes)),output=str(output),receipt=str(Path(receipt).resolve()),
                source_commit=producer_commit(),runtime=str(runtime),
                boundary='Host type sizes and member offsets only; no GPU context, device function, launch or Image build')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True, help='New raw result directory, retained separately from the replaceable tool')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    receipt = plan(args.output,args.receipt)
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
