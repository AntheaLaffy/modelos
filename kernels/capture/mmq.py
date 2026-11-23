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
import shlex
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


def native_rows(directory, device_class, shapes):
    """Query Strata's pure native_mmvq_il_rows_for in the same offline tool.

    The original CUDA translation unit is compiled unchanged. Its startup
    registration sections are removed from this host-only derived object;
    linker section collection retains the queried host function and its data.
    No device initialization, tuning table or configuration formula is ours.
    The caller holds the canonical leases, as for table().
    """
    shapes = list(shapes)
    parent = paths['build']/'capture'
    parent.mkdir(parents=True, exist_ok=True)
    with (parent/'mmq.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output = parent/'mmq'
        output.mkdir(parents=True, exist_ok=True)
        build = paths['offload_legacy_state']/'annotated-build'
        source = paths['offload_legacy_state']/'annotated-source/src/kernels/cuda/native_mmvq.cu'
        commands = json.loads((build/'compile_commands.json').read_text())
        found = [c for c in commands if Path(c['file']) == source]
        if found:
            original, = found
            command = shlex.split(original['command'])
            cwd = original['directory']
        else:
            # Some retained CMake databases omit CUDA units. Ask GNU make
            # to expand its original compile recipe without executing it.
            target = 'CMakeFiles/strata_kernels.dir/src/kernels/cuda/native_mmvq.cu.o'
            recipes = subprocess.check_output(['make','-n','-B','-f',
                'CMakeFiles/strata_kernels.dir/build.make',target],cwd=build,text=True)
            original, = (shlex.split(line) for line in recipes.splitlines()
                         if line.strip() and Path(shlex.split(line)[0]).name == 'nvcc')
            command, cwd = original, str(build)
        binary = output/'original.o'
        command[0] = str(paths['cuda']/'bin/nvcc')
        command[command.index('-o')+1] = str(binary)
        if '-MF' in command:
            command[command.index('-MF')+1] = str(output/'original.d')
        if '-MT' in command:
            command[command.index('-MT')+1] = str(binary)
        command += ['-Xcompiler=-ffunction-sections,-fdata-sections']
        subprocess.run(command, cwd=cwd, check=True)
        subprocess.run(['objcopy', '--remove-section=.init_array*',
                        '--remove-section=.rela.init_array*', str(binary)], check=True)
        raw = subprocess.check_output(['nm','--defined-only',str(binary)],text=True)
        symbols = [line.split()[-1] for line in raw.splitlines() if len(line.split()) == 3]
        decoded = subprocess.check_output(['c++filt',*symbols],text=True).splitlines()
        symbol, = (s for s,n in zip(symbols,decoded)
                   if n == 'strata::kernels::native_mmvq_il_rows_for(int, int, int, int)')
        abi = output/'abi.rs'
        abi.write_text('extern "C" {\n#[link_name="'+symbol+'"] '
                       'pub fn get_native_rows(cc:i32,kind:i32,columns:i32,rows:i32)->i32;\n}\n')
        tool = output/'mmq-table'
        env = dict(os.environ, MODELOS_MMQ_ABI=str(abi))
        link = ['rustc','--edition=2021','--cfg','modelos_native_mmvq','-O',
                str(Path(__file__).with_suffix('.rs')),'-o',str(tool),
                '-C','link-arg='+str(binary),'-C','link-arg=-Wl,--gc-sections',
                '-C','link-arg=-lstdc++']
        subprocess.run(link,env=env,check=True)
        arguments = [str(v) for shape in shapes for v in shape]
        rows = subprocess.check_output([str(tool),str(device_class),*arguments],text=True)
        receipt = dict(source=str(source),compile=command,link=link,symbol=symbol,
            device_class=device_class,shapes=list(shapes),rows=rows.splitlines(),
            boundary='Original pure Strata native MMVQ row selector via Rust ABI; no GPU context or kernel launch')
        (output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        return [tuple(map(int,line.split())) for line in rows.splitlines()]
