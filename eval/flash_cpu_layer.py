"""One no-GPU boot continuation over actual linked Flash CPU methods."""
import json
from pathlib import Path
import subprocess
import time


def structure(text, name):
    """Read the compiler's observation, including its field reordering."""
    prefix = 'print-type-size type: `' + name + '`: '
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(prefix))
    size = int(lines[start][len(prefix):].split()[0])
    fields = {}
    offset = 0
    for line in lines[start + 1:]:
        if line.startswith('print-type-size type:'):
            break
        if 'field `.' in line:
            field = line.split('field `.')[1].split('`')[0]
            count = int(line.split('`: ')[1].split()[0])
            fields[field] = dict(offset=offset, bytes=count)
            offset += count
        elif 'padding: ' in line:
            offset += int(line.split('padding: ')[1].split()[0])
    return dict(bytes=size, fields=fields)


def inputs(manifest, build):
    manifest = Path(manifest).resolve()
    source = json.loads(manifest.read_text())
    cohort = json.loads(Path(source['cohort']).read_text())
    text = Path(source['rust_layout']).read_text()
    names = dict(expert="engine::cpu::Expert<'_>",
        layer="models::flash::cpu_layer::Layer<'_>",
        binding='models::flash::cpu_layer::Binding',
        format='engine::cpu::Format', layout='engine::cpu::Layout')
    workers = source.get('execution', 'serial') == 'workers'
    if workers:
        names.update(assignment="engine::cpu::dispatch::Assignment<'_, '_>",
            context="engine::cpu::dispatch::Context<'_, '_>",
            worker="engine::worker::Worker<'_, 1>",
            device="engine::worker::CpuDevice<'_, 1>", queue="engine::worker::CpuQueue<1>",
            provision="core::result::Result<(engine::worker::CpuDevice<'_, 1>, engine::cpu::dispatch::Assignment<'_, '_>), engine::objects::Error>")
    layouts = {key: structure(text, name) for key, name in names.items()}
    kernel = Path(build['kernel']).parents[3] / 'vmlinux'
    symbols = subprocess.check_output(['nm', '-nC', '--defined-only', str(kernel)], text=True)
    wanted = dict(expert_new='<modelos_core::engine::cpu::Expert>::new',
        format_layout='<modelos_core::engine::cpu::Format>::layout',
        layer_new='<modelos_core::models::flash::cpu_layer::Layer>::new',
        layer_run='<modelos_core::models::flash::cpu_layer::Layer>::run')
    if workers:
        wanted.update(assignment_new='<modelos_core::engine::cpu::dispatch::Assignment>::new',
            assignment_publish='<modelos_core::engine::cpu::dispatch::Assignment>::publish',
            assignment_stop='<modelos_core::engine::cpu::dispatch::Assignment>::stop',
            assignment_stopped='<modelos_core::engine::cpu::dispatch::Assignment>::is_stopped',
            online_workers='modelos_core::engine::cpu::dispatch::online_workers',
            wake_workers='modelos_core::platform::processor::cache_tlb_fence',
            layer_prepare='<modelos_core::models::flash::cpu_layer::Layer>::prepare',
            layer_workers='<modelos_core::models::flash::cpu_layer::Layer>::run_workers')
    calls = {}
    rows = [line.split(maxsplit=2) for line in symbols.splitlines()]
    for key, name in wanted.items():
        index = next(i for i, row in enumerate(rows) if len(row) == 3 and row[2] == name)
        address = int(rows[index][0], 16)
        end = next(int(row[0], 16) for row in rows[index + 1:] if int(row[0], 16) > address)
        calls[key] = dict(name=name, address=address,
            disassembly=subprocess.check_output(['objdump', '-d',
                '--start-address=' + hex(address), '--stop-address=' + hex(end), str(kernel)], text=True))
    cases = [dict(case) for case in cohort['cases']]
    if workers:
        for case in cases:
            case['serial_output'] = str(Path(source['serial_root']) / Path(case['directory']).name / 'output.bin')
    for case in cases:
        directory = Path(case['directory'])
        for filename, count in [('input.bin', case['tokens'] * case['input_width'] * 4),
                ('ids.bin', case['tokens'] * case['top_k'] * 4),
                ('weights.bin', case['tokens'] * case['top_k'] * 4),
                ('reference.bin', case['tokens'] * case['top_k'] * case['input_width'] * 4)]:
            if (directory / filename).stat().st_size != count:
                raise ValueError('Wrong original fixture extent: ' + str(directory / filename))
        if workers and Path(case['serial_output']).stat().st_size != case['tokens'] * case['top_k'] * case['input_width'] * 4:
            raise ValueError('Wrong retained serial output extent')
        for blob in case['blobs']:
            (directory / blob['path']).stat()
    return dict(manifest=str(manifest), cohort=source['cohort'],
        layout_source=source['rust_layout'], layouts=layouts, calls=calls, cases=cases,
        kernel=str(kernel), actual_build_commit=build['repo'], execution='workers' if workers else 'serial',
        boundary=('Actual ring-0 Flash CPU pairs dispatched through CpuPool to all online APs; recorded routing only; no router arithmetic, GPU combine, model request or timing claim' if workers else
            'Actual ring-0 typed Flash Layer/Expert construction and serial owner CpuQueue; original final-layer unweighted CPU pairs only; no AP dispatch, router arithmetic, GPU combine, model request or performance claim'))


def run(vm, job, config, deadline):
    root = job / 'flash-cpu-layer'
    root.mkdir()
    (root / 'inputs.json').write_text(json.dumps(config, indent=2) + '\n')
    socket = root / 'debug.sock'
    # Same QMP/GDB transport as the unified guest; no private launcher.
    response = vm.qmp('human-monitor-command', {'command-line':
        'gdbserver unix:' + str(socket) + ',server=on,wait=off'})
    (root / 'debug-server.json').write_text(json.dumps(response) + '\n')
    helper = Path(__file__).with_name('flash_cpu_layer_gdb.py')
    script = root / 'check.gdb'
    script.write_text('set pagination off\nset confirm off\nset remotetimeout 15\n'
        'file ' + config['kernel'] + '\ntarget remote ' + str(socket) + '\npython\n'
        'exec(compile(open(' + repr(str(helper)) + ').read(), ' + repr(str(helper)) + ', "exec"))\n'
        'check(' + repr(str(root)) + ')\nend\nquit\n')
    with (root / 'gdb.log').open('w') as log:
        completed = subprocess.run(['gdb', '-q', '-nx', '-batch', '-x', str(script)],
            stdout=log, stderr=subprocess.STDOUT, timeout=max(1, deadline - time.monotonic()))
    receipt = json.loads((root / 'result.json').read_text()) if (root / 'result.json').exists() else {}
    receipt['gdb_returncode'] = completed.returncode
    (root / 'result.json').write_text(json.dumps(receipt, indent=2) + '\n')
    if completed.returncode or not receipt.get('pass_'):
        raise RuntimeError('Flash CPU layer guest comparison failed; see flash-cpu-layer/gdb.log and result.json')
    return receipt
