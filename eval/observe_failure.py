# SPDX-License-Identifier: MIT
"""Same-guest debugger evidence after an opted-in native boot/request refusal.

The caller still holds the original build/GPU leases and VM. There is no
request retry, new guest, breakpoint, guest-memory write or numerical gate.
"""
import json
from pathlib import Path
import subprocess
import time
from eval.result import save


def gpu_bar0(pci):
    found=[]
    def visit(node):
        if isinstance(node,dict):
            identity=node.get('id')
            if isinstance(identity,dict) and identity.get('vendor')==0x10de:
                found.extend(region['address'] for region in node.get('regions',[])
                    if region.get('bar')==0 and region.get('type')=='memory'
                    and region.get('size',0)>0xb830b4 and region.get('address',0)>0)
            for value in node.values():
                visit(value)
        elif isinstance(node,list):
            for value in node:
                visit(value)
    visit(pci)
    if len(found)!=1:
        raise ValueError('Observation needs the actual sole GPU BAR0 resource')
    return found[0]


def observe(vm, job, kernel, error):
    root = Path(job) / 'boot-failure-observation'
    root.mkdir(exist_ok=True)
    receipt = dict(observed=False, original_error=repr(error),
        started_monotonic_ns=time.monotonic_ns(), kernel=str(kernel),
        boundary='Original failed native guest via QMP gdbserver; debugger halts after failure to read registers, all CPU stacks and instruction bytes. No memory write, retry, new boot, reference gate or performance claim')
    was_running = False
    try:
        receipt['status_before'] = vm.qmp('query-status')
        was_running = receipt['status_before'].get('running', False)
        receipt['cpus'] = vm.qmp('query-cpus-fast')
        receipt['pci'] = vm.qmp('query-pci')
        endpoint = root / 'debug.sock'
        receipt['server'] = vm.qmp('human-monitor-command', {'command-line':
            'gdbserver unix:' + str(endpoint) + ',server=on,wait=off'})
        # The retained model state is inspected through THIS ELF's DWARF.
        # The helper reads the existing registry/Program, never an inferior call.
        metadata = ''
        try:
            config = json.loads((Path(job)/'inputs.json').read_text())
            helper = Path(__file__).resolve().parents[1]/'tests/observe_native_failure_gdb.py'
            save(root/'inputs.json', dict(build=config['build'],
                repository=str(Path(__file__).resolve().parents[1]),
                image_key=config['native_request']['image_key'], bar0=gpu_bar0(receipt['pci'])))
            metadata = ('python\nexec(compile(open('+repr(str(helper))+').read(),'
                + repr(str(helper))+',"exec"))\nobserve('+repr(str(root))+')\nend\n')
        except Exception as failure:
            receipt['metadata_setup_error'] = repr(failure)
        script = root / 'observe.gdb'
        script.write_text('set pagination off\nset confirm off\nset remotetimeout 5\n'
            + 'file ' + json.dumps(str(kernel)) + '\n'
            + 'target remote ' + str(endpoint) + '\n'
            # R5's debugger aborted while formatting a CPU backtrace. Keep
            # the existing retained-state evidence ahead of that formatter.
            + metadata
            + 'info threads\nthread apply all bt 12\n'
            + 'info registers\nx /32gx $rsp\nx /16i $pc\n'
            + 'detach\nquit\n')
        with (root / 'gdb.log').open('w') as log:
            result = subprocess.run(['gdb', '-q', '-nx', '-batch', '-x', str(script)],
                stdout=log, stderr=subprocess.STDOUT, timeout=20)
        receipt.update(debugger_returncode=result.returncode, observed=result.returncode == 0)
    except Exception as failure:
        receipt['error'] = repr(failure)
    finally:
        # A failed debugger may have stopped the vCPUs before it detached.
        # Restore only a VM that was actually running at observation entry.
        if was_running:
            try:
                receipt['resume'] = vm.qmp('cont')
            except Exception as failure:
                receipt['resume_error'] = repr(failure)
        receipt['ended_monotonic_ns'] = time.monotonic_ns()
        save(root / 'result.json', receipt)
    return receipt
