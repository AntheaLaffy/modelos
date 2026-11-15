"""Original CPU Expert arithmetic in an already booted canonical no-GPU guest.

The unified boot worker owns launch, locks, supervision and HTTP. This helper
uses QEMU's debugger to supply raw data, invoke the production mailbox callback
and retain its results. No fixture or comparison runs inside the OS runtime.
GDB socket syntax: https://sourceware.org/gdb/current/onlinedocs/gdb.html/Connecting.html
"""
import json
from pathlib import Path
import shutil
import subprocess


def inputs(manifest):
    if not shutil.which('gdb'):
        raise ValueError('The CPU Expert guest diagnostic needs host gdb')
    manifest = Path(manifest).resolve()
    data = json.loads(manifest.read_text())
    for key in ('blob', 'input', 'reference', 'hidden_reference'):
        path = Path(data[key]).resolve()
        if not path.is_file():
            raise ValueError(f'Missing CPU Expert {key}: {path}')
        data[key] = str(path)
    data['manifest'] = str(manifest)
    return data


def run(vm, configuration, job, kernel):
    """Called after the unified boot worker observed the normal first HTTP."""
    root = job / 'cpu-expert'
    root.mkdir()
    config = root / 'inputs.json'
    config.write_text(json.dumps(configuration, indent=2) + '\n')
    socket = root / 'debug.sock'
    response = vm.qmp('human-monitor-command', {'command-line': f'gdbserver unix:{socket},server=on,wait=off'})
    (root / 'debug-server.json').write_text(json.dumps(response) + '\n')
    script = root / 'check.gdb'
    # GDB's embedded Python handles bytes and pointer arithmetic; paths are
    # passed as a JSON string literal, never as a shell or GDB expression.
    program = '''
import gdb, json, struct, pathlib
root = pathlib.Path(ROOT)
config = json.loads((root / 'inputs.json').read_text())
inferior = gdb.selected_inferior()
gdb.execute('thread 1')
gdb.execute('set scheduler-locking on')
gdb.execute('set language c')
n = int(config['input_width']); h = int(config['hidden_width'])
activation_bytes = int(config['layout']['activation_bytes'])
hidden_bytes = int(config['layout']['hidden_bytes'])
blob = pathlib.Path(config['blob']).read_bytes()
activation = pathlib.Path(config['input']).read_bytes()
reference = pathlib.Path(config['reference']).read_bytes()
hidden_ref = pathlib.Path(config['hidden_reference']).read_bytes()
assert len(activation) % (n * 4) == 0
nt = len(activation) // (n * 4)
assert len(reference) == len(activation) and len(hidden_ref) == nt * h * 4
# One original object allocator allocation, retained until this guest is torn down.
sizes = [len(blob),len(activation),nt*n*4,nt*activation_bytes,nt*hidden_bytes,nt*h*4,128]
spans = []; used = 0
for size in sizes:
    used = (used + 63) & ~63
    spans.append((used,size)); used += size
saved_sp = int(gdb.parse_and_eval('$rsp'))
gdb.execute('set $rsp = %d' % (saved_sp-4096))
id_at = saved_sp-512
allocation = int(gdb.parse_and_eval('((int (*)(unsigned int,unsigned long,unsigned long,void *))mos_role_ram_alloc)(0,%d,64,(void *)%d)' % (used,id_at)))
assert allocation == 0, ('original RAM Object allocation failed',allocation)
namespace,slot,generation = struct.unpack('<QII',inferior.read_memory(id_at,16))
# The platform ABI passes a 16-byte ObjectId in two integer registers.
physical = int(gdb.parse_and_eval('((unsigned long (*)(unsigned long,unsigned long,unsigned long))mos_owner_ram_address)(%d,%d,%d)' % (namespace,(generation<<32)|slot,used)))
assert physical != 0, 'original ObjectId did not resolve to RAM'
base = physical + 0xffff888000000000
inferior.write_memory(base,bytes(used))
inferior.write_memory(base+spans[0][0],blob)
inferior.write_memory(base+spans[1][0],activation)
header = struct.pack('<QQII',n,h,int(config['gate_up_type']),int(config['down_type']))
header += b''.join(struct.pack('<QQ',base+offset,size) for offset,size in spans[:6])
header += struct.pack('<iI',123,0)
command = base+spans[6][0]
inferior.write_memory(command,header)
gdb.execute('call ((void (*)(void *))mos_cpu_expert)((void *)%d)' % command)
status = struct.unpack('<i',inferior.read_memory(command+120,4))[0]
output = bytes(inferior.read_memory(base+spans[2][0],spans[2][1]))
hidden = bytes(inferior.read_memory(base+spans[5][0],spans[5][1]))
(root/'output.bin').write_bytes(output); (root/'hidden.bin').write_bytes(hidden)
result = dict(pass_=status==0 and output==reference and hidden==hidden_ref,
    status=status,tokens=nt,input_width=n,hidden_width=h,
    ram_object=dict(namespace=namespace,slot=slot,generation=generation,physical=physical,bytes=used),
    ring0=(int(gdb.parse_and_eval('$cs'))&3)==0,
    output_mismatched_floats=sum(output[i:i+4]!=reference[i:i+4] for i in range(0,len(output),4)),
    hidden_mismatched_floats=sum(hidden[i:i+4]!=hidden_ref[i:i+4] for i in range(0,len(hidden),4)),
    boundary='Real ring-0 production Expert callback invoked through debugger; no GPU, model request or performance claim')
(root/'result.json').write_text(json.dumps(result,indent=2)+'\\n')
assert result['pass_'],result
gdb.execute('set $rsp = %d' % saved_sp)
gdb.execute('detach')
'''.replace('ROOT', repr(str(root)))
    script.write_text('set pagination off\nset confirm off\nset remotetimeout 10\n'
                      f'file {kernel}\ntarget remote {socket}\npython\n{program}\nend\nquit\n')
    with (root / 'debug.log').open('w') as log:
        process = subprocess.run(['gdb', '-nx', '--batch', '-x', str(script)],
                                 stdout=log, stderr=subprocess.STDOUT, timeout=60)
    result = root / 'result.json'
    if process.returncode or not result.is_file():
        raise RuntimeError('CPU Expert debugger call failed; see cpu-expert/debug.log')
    return json.loads(result.read_text())
