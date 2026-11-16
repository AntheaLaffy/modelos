"""Read original Strata CPU layer boundaries in GDB, before shared-row reuse.

Loaded by the existing debugger, never by the engine. No inferior function is
called and no operand, result or model state is written. Breakpoints use the
original exported function entries and the debugger restores their code.
"""
import json
import os
from pathlib import Path
import struct
import gdb

ROOT = Path(os.environ.get('MODELOS_CPU_OBSERVATION','/out/cpu-layers'))
ROOT.mkdir(exist_ok=True)
roles = {}
pending_roles = {}
role_sequence = 0
tiers = {}
plans = {}
windows = []
active = None


def memory(address, count):
    return bytes(gdb.selected_inferior().read_memory(address, count))


def reg(name):
    return int(gdb.parse_and_eval('$'+name))


def words(address, count):
    return list(struct.unpack('<'+'Q'*count,memory(address,count*8)))


def cstring(address):
    data=bytearray()
    for i in range(256):
        c=memory(address+i,1)
        if c == b'\0':return data.decode()
        data.extend(c)
    raise ValueError('Unterminated original role name')


def save():
    (ROOT/'result.json').write_text(json.dumps(dict(windows=windows,
        boundary='Original per-layer CPU input, recorded router IDs/weights and unweighted '
            'CPU pair results before next-layer buffer reuse; no timing or ModelOS execution claim'),indent=2)+'\n')


class Observe(gdb.Breakpoint):
    def __init__(self, name, action):
        self.action=action
        super().__init__(name,internal=True)

    def stop(self):
        try:
            self.action()
        except Exception as error:
            (ROOT/'error.json').write_text(json.dumps(dict(error=repr(error),breakpoint=self.location))+'\n')
            gdb.execute('quit 1')
        return False


def host_role():
    global role_sequence
    name=cstring(reg('rcx'))
    thread=gdb.selected_thread().global_num
    if name.endswith(':h_ids_'):
        role_sequence+=1
        pending_roles[thread]=dict(ids=reg('rdi'),bytes=reg('rsi'),sequence=role_sequence)
    elif name.endswith(':h_w_'):
        pair=pending_roles.pop(thread)
        if pair['bytes'] != reg('rsi'):raise ValueError('Original router role extents differ')
        pair['weights']=reg('rdi')
        roles[pair['ids']]=pair


def tier():
    layer,count,ptr,n=reg('rdi'),reg('rsi'),reg('rdx'),reg('rcx')
    if n != 20 or count != 512:raise ValueError('Original tier ABI differs')
    tiers[layer]=dict(shape=words(ptr,n),experts=count)


def plan():
    if active is None:return
    layer,nt,k,ptr,n=reg('rdi'),reg('rsi'),reg('rdx'),reg('rcx'),reg('r8')
    if n != 20:raise ValueError('Original plan ABI differs')
    plans[layer]=dict(tokens=nt,top=k,info=words(ptr,n))


def window():
    global active
    phase,owner,graph,ptr,n=reg('rdi'),reg('rsi'),reg('rdx'),reg('rcx'),reg('r8')
    if n != 28:raise ValueError('Original window ABI differs')
    info=words(ptr,n)
    if phase == 0:
        if active is not None:raise ValueError('Nested original window')
        if len(windows) >= 3:return
        active=dict(window=len(windows),owner=owner,graph=graph,info=info,layers=[],complete=False)
        windows.append(active)
        plans.clear()
        (ROOT/('window-'+str(active['window']))).mkdir()
    elif phase == 1 and active is not None:
        if owner != active['owner'] or info != active['info']:raise ValueError('Original window identity changed')
        if [r['layer'] for r in active['layers']] != list(range(info[4])):
            raise ValueError('Original window lacks every routed layer')
        active['complete']=True
        active=None
        save()


def dispatch():
    if active is None or reg('rdi') != 1:return
    layer,x,ids,y,nt=reg('rsi'),reg('rdx'),reg('rcx'),reg('r8'),reg('r9')
    k,width=words(reg('rsp')+8,2)
    p=plans[layer];info=p['info'];t=tiers[layer]
    if [nt,k,width] != [p['tokens'],p['top'],info[3]] or [x,ids,y] != info[:3]:
        raise ValueError('Original dispatch/plan operands differ')
    if width != t['shape'][0] or layer != len(active['layers']):raise ValueError('Layer geometry/order differs')
    # GPU-produced IDs/weights are read after the engine's original ready flag;
    # CPU outputs are read after its original pool completion, before release.
    pair_count=nt*k
    counts=list(struct.unpack('<4i',memory(info[4],16)))
    if min(counts[:3])<0 or counts[1]>pair_count:raise ValueError('Invalid original grouping')
    gpu_rows=list(struct.unpack('<'+'i'*counts[1],memory(info[6],4*counts[1])))
    gpu_tokens=list(struct.unpack('<'+'i'*counts[1],memory(info[7],4*counts[1])))
    if len(set(gpu_rows)) != len(gpu_rows) or any(r<0 or r>=pair_count or token != r//k
            for r,token in zip(gpu_rows,gpu_tokens)):raise ValueError('Foreign original GPU rows')
    candidates=[r for r in roles.values() if r['ids']<=ids and ids+pair_count*4<=r['ids']+r['bytes']]
    if not candidates:raise ValueError('Router rows have no original role')
    role=max(candidates,key=lambda r:r['sequence'])
    offset=ids-role['ids']
    path=ROOT/('window-'+str(active['window']))/('layer-'+str(layer))
    path.mkdir()
    blobs={'input.bin':memory(x,nt*width*4),'ids.bin':memory(ids,pair_count*4),
        'weights.bin':memory(role['weights']+offset,pair_count*4),
        'reference.bin':memory(y,pair_count*width*4)}
    expert_ids=struct.unpack('<'+'I'*pair_count,blobs['ids.bin'])
    if any(e>=t['experts'] for e in expert_ids):raise ValueError('Router ID exceeds original bank')
    if any(len(set(expert_ids[token*k:(token+1)*k]))!=k for token in range(nt)):
        raise ValueError('Original top-k row repeats an Expert')
    cpu_rows=[i for i in range(pair_count) if i not in set(gpu_rows)]
    selected={expert_ids[i] for i in cpu_rows}
    if any(expert_ids[i] in selected for i in gpu_rows):raise ValueError('Original Expert split across placements')
    for name,data in blobs.items():(path/name).write_bytes(data)
    row=dict(directory=str(path),layer=layer,tokens=nt,top_k=k,experts=t['experts'],input_width=width,
        hidden_width=t['shape'][1],gate_up_type=t['shape'][2],down_type=t['shape'][3],
        shape=t['shape'],gpu_counts=counts,cpu_rows=cpu_rows,plan=info,
        source='original-strata-dispatch-phase-1-before-return',router_weights_address=role['weights']+offset)
    (path/'inputs.json').write_text(json.dumps(row,indent=2)+'\n')
    active['layers'].append(row)
    save()


ANNOTATIONS = [('modelos_strata_host_role',host_role),('modelos_strata_tier_map',tier),
    ('modelos_strata_plan_binding',plan),('modelos_strata_window_boundary',window),
    ('modelos_strata_dispatch',dispatch)]
installed = False


def install(event):
    global installed
    observer=Path(os.environ['MODELOS_CPU_OBSERVER']).resolve()
    if installed or Path(event.new_objfile.filename).resolve() != observer:return
    # A function-name breakpoint may skip the prologue and invalidate stack
    # arguments. Resolve the published symbol after DSO load, then bind its
    # literal entry address so the original SysV argument registers/stack apply.
    for name,action in ANNOTATIONS:
        address=int(gdb.parse_and_eval('(void *)'+name))
        Observe('*'+hex(address),action)
    installed=True


gdb.events.new_objfile.connect(install)
for obj in gdb.objfiles():
    class Existing: new_objfile=obj
    install(Existing())



last_stop = None
exit_code = None


def stopped(event):
    global last_stop
    last_stop=event


def exited(event):
    global exit_code
    exit_code=getattr(event,'exit_code',None)


gdb.events.stop.connect(stopped)
gdb.events.exited.connect(exited)


def run_original():
    # Globally passing SIGTRAP also passes the loader/debugger's private traps
    # and kills the process at startup. GDB recognizes its own breakpoints;
    # forward only real program SIGTRAP stops, including the published
    # observer's write-watch single steps. SIGSEGV/BUS retain their handlers.
    forwarded=0
    try:
        gdb.execute('run',to_string=True)
        while gdb.selected_inferior().pid:
            # GDB exposes program SIGTRAP as a generic StopEvent on this
            # target. Read its actual Linux siginfo; our breakpoint callbacks
            # return false and never enter this continuation path.
            signal_number=int(gdb.parse_and_eval('$_siginfo.si_signo'))
            if isinstance(last_stop,gdb.BreakpointEvent) or signal_number != 5:
                raise RuntimeError('Unexpected original engine stop: '+repr(last_stop))
            forwarded+=1
            gdb.execute('signal SIGTRAP',to_string=True)
        if exit_code != 0:raise RuntimeError('Original engine exit: '+str(exit_code))
        (ROOT/'debugger.json').write_text(json.dumps(dict(installed=installed,
            forwarded_program_sigtraps=forwarded,exit_code=exit_code))+'\n')
    except Exception as error:
        (ROOT/'error.json').write_text(json.dumps(dict(error=repr(error),
            forwarded_program_sigtraps=forwarded,exit_code=exit_code))+'\n')
        gdb.execute('quit 1')
