"""Rust bridge to the unchanged production ggml MMQ host configuration.

Compile the original header as a translation unit, expose only its existing
host functions, and link the Rust table reader. No C/C++ wrapper, CUDA kernel
source, configuration arithmetic or second build tree is generated.
The caller holds both canonical leases while building/running this tool.
The private MMQ writer lock serializes its derived objects; a nonpublishing
reconstruction can retain shared canonical leases and exclude Image rebuilds.
"""
import json
import fcntl
import os
from pathlib import Path
import re
import subprocess
from tools.paths import paths


def table(directory, device, types):
    parent = paths['build']/'capture'
    parent.mkdir(parents=True, exist_ok=True)
    with (parent/'mmq.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _table(directory, device, types)


def _table(directory, device, types):
    # All compiled objects share the sole canonical build, independently of
    # where the caller publishes its resulting metadata.
    output = paths['build']/'capture/mmq'
    output.mkdir(parents=True, exist_ok=True)
    overlay = paths['offload_legacy_state']/'annotated-build/ggml-tq-overlay'
    ggml = paths['llama_source']/'ggml'
    header = overlay/'mmq.cuh'
    binary = output/'original.o'
    includes = [overlay, overlay/'include', ggml/'include', ggml/'src',
                ggml/'src/ggml-cuda', paths['offload_legacy_state']/'annotated-source/include']
    command = [str(paths['cuda']/'bin/nvcc'), '-O1', '-std=c++20', '-x', 'cu', '-c',
        f'--generate-code=arch=compute_{device},code=[compute_{device},sm_{device}]',
        '-DSTRATA_MMQ_TQ=1', '-DSTRATA_Q6K_EXPERTS=1',
        '-Xcompiler=-fPIC,-ffunction-sections,-fdata-sections,-fkeep-static-functions,-fkeep-inline-functions',
        *['-I'+str(path) for path in includes], str(header), '-o', str(binary)]
    subprocess.run(command, check=True)
    raw = subprocess.check_output(['nm', '--defined-only', str(binary)], text=True)
    symbols = [line.split()[-1] for line in raw.splitlines() if len(line.split()) == 3]
    decoded = subprocess.check_output(['c++filt', *symbols], text=True).splitlines()
    declarations = [('get_config','ggml_cuda_mmq_get_config(ggml_type, int, bool, int)',
                     '(kind: i32, j: i32, fallback: bool, cc: i32) -> Config'),
        ('shared_bytes','mmq_get_nbytes_shared(ggml_cuda_mmq_config const&, int)',
                     '(config: *const Config, cc: i32) -> usize'),
        ('q8_layout','mmq_get_q8_1_ds_layout(ggml_type)','(kind: i32) -> i32')]
    bindings = []
    for rust, original, signature in declarations:
        found = [symbol for symbol, name in zip(symbols, decoded) if name == original]
        if len(found) != 1:
            raise ValueError('Original host function absent/ambiguous: '+original)
        symbol, = found
        subprocess.run(['objcopy', '--globalize-symbol='+symbol, str(binary)], check=True)
        bindings.append(f'#[link_name="{symbol}"] pub fn {rust}{signature};')
    # Derive the plain C++ field layout from its unchanged declaration.
    declaration = header.read_text().split('struct ggml_cuda_mmq_config {',1)[1]
    declaration = declaration.split('constexpr __host__',1)[0]
    declaration = re.sub(r'//[^\n]*','',declaration)
    fields = []
    kinds = {'ggml_type':'i32', 'int':'i32', 'ggml_cuda_mmq_sram_layout':'i32', 'bool':'bool'}
    for field in declaration.split(';'):
        if not field.strip(): continue
        kind, name = field.split()
        fields.append('pub '+('r#type' if name == 'type' else name)+': '+kinds[kind]+',')
    abi = output/'abi.rs'
    abi.write_text('#[repr(C)] pub struct Config {\n'+'\n'.join(fields)+
        '\n}\nextern "C" {\n'+'\n'.join(bindings)+'\n}\n')
    tool = output/'mmq-table'
    env = dict(os.environ, MODELOS_MMQ_ABI=str(abi))
    source = Path(__file__).with_suffix('.rs')
    link = ['rustc', '--edition=2021', '-O', str(source), '-o', str(tool),
        '-C', 'link-arg='+str(binary), '-C', 'link-arg=-Wl,--gc-sections',
        '-C', 'link-arg=-lstdc++',
        '-C', 'link-arg=-L'+str(paths['cuda']/'lib64'),
        '-C', 'link-arg=-Wl,-rpath,'+str(paths['cuda']/'lib64'),
        '-C', 'link-arg=-lcudart']
    subprocess.run(link, env=env, check=True)
    rows = subprocess.check_output([str(tool), str(device*10), *map(str, types)], text=True)
    receipt = dict(header=str(header), compile=command, link=link, symbols=bindings,
        device=device, types=list(types), rows=rows.splitlines(),
        boundary='Original ggml host configuration via Rust ABI only; no GPU context or arithmetic kernel launch')
    (output/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return [tuple(map(int,line.split())) for line in rows.splitlines()]
