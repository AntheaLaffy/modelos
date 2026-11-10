"""Compile an opaque GPU-memory snapshot for the existing native RM bootstrap."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.paths import paths


from array import array
import json
import struct
import subprocess
import time
import importlib.util
import shutil
import re

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(paths['kernels']/'state-image')
MISSING = (1 << 64) - 1


def resource_data(run, image):
    path=run/'streams.json'
    if not path.exists():return ['#define STATE_HAS_CHANNELS 0']
    stream=json.loads(path.read_text())
    mmio={image['cpu_mappings'][str(d['mapping'])].get('memory') for d in image['doorbells'] if not d['auxiliary']}
    assert len(mmio)==1, ('Need separate doorbell adapters',mmio)
    doorbell=next(iter(mmio))
    wanted={0xa06c,0x9067,0xc96f,0xcec0,0xcab5,0xc661}
    resources=[r for r in stream['resources'] if r['cls'] in wanted or r['handle']==doorbell]
    groups={r['handle'] for r in resources if r['cls']==0xa06c}
    contexts=[r for r in resources if r['cls']==0x9067]
    assert contexts
    va=struct.unpack_from('<I',bytes.fromhex(contexts[0]['params']))[0]
    first=resources[0]
    # Root/device/subdevice are platform objects; kernel programs remain opaque.
    old_client=first['client']
    old_device=next(r['parent'] for r in resources if r['cls']==0xa06c)
    old_sub=next(r['parent'] for r in resources if r['handle']==doorbell)
    lines=[f'#define STATE_HAS_CHANNELS 1',f'#define STATE_OLD_CLIENT {old_client}U',
           f'#define STATE_OLD_DEVICE {old_device}U',f'#define STATE_OLD_SUB {old_sub}U',
           f'#define STATE_OLD_VA {va}U',f'#define STATE_DOORBELL_HANDLE {doorbell}U',
           'static const struct state_resource state_resources[]={']
    for r in resources:
        data=bytes.fromhex(r['params'])
        assert len(data)<=376
        lines.append('{%d,%d,%d,%d,{%s}},'%(r['handle'],r['parent'],r['cls'],len(data),','.join(map(str,data))))
    lines+=['};','static const struct state_control state_controls[]={']
    for r in stream['controls']:
        if r['object'] in groups and r['command'] in (0xa06c0101,0xa06c0103):
            data=bytes.fromhex(r['params']);assert len(data)<=8
            lines.append('{%d,%d,%d,{%s}},'%(r['object'],r['command'],len(data),','.join(map(str,data))))
    lines+=['};']
    return lines


def submission_data(run,image,state,selected,mappings):
    path=run/'streams.json'
    if not path.exists():return ['#define STATE_HAS_SUBMISSIONS 0']
    stream=json.loads(path.read_text())
    spec=importlib.util.spec_from_file_location('native_completion_reader',Path(__file__).with_name('image-stream.py'))
    completion_reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(completion_reader)
    used={s['channel'] for s in stream['launches']}
    contexts={r['handle']:struct.unpack_from('<I',bytes.fromhex(r['params']),24)[0]
              for r in stream['resources'] if r['cls']==0xc96f}
    shared={contexts[h] for h in used if contexts[h]}
    setup=[s for s in stream['setup_updates'] if s['channel'] in used or contexts.get(s['channel']) in shared]
    mixed=[s for s in stream['mixed_setup'] if s['channel'] in used or contexts.get(s['channel']) in shared]
    assert not mixed, ('Setup shares an entry with GPU work; preserve it before replay',[(s['seq'],s['channel']) for s in mixed])
    assert setup, 'No copied context setup submissions'
    used.update(s['channel'] for s in setup)
    submissions=setup+stream['launches']
    identities={a['old_memory']:i for i,a in enumerate(selected) if a['old_memory']}
    def gpu(va,count):
        m=next(m for m in mappings if m['va']<=va and va+count<=m['va']+m['bytes'])
        return m['allocation'],m['offset']+va-m['va']
    lines=['#define STATE_HAS_SUBMISSIONS 1','static const struct state_channel state_channels[]={']
    for c in stream['channels']:
        if c['handle'] in used:
            allocation,offset=gpu(c['fifo'],c['entries']*8)
            lines.append('{%d,%d,%d,%dULL,%dULL,%d},'%(c['handle'],allocation,identities[c['userd_memory']],offset,c['userd_offset'],c['entries']))
    lines+=['};']
    chunks,rows,gpu_completions=[],[],[];counter_resets=[]
    with (ROOT/'memory.bin').open('ab') as payload, Path(image['raw']).open('rb') as raw:
        def write(allocation,offset,data):
            start=payload.tell();payload.write(data)
            chunks.append(dict(allocation=allocation,offset=offset,source=start,bytes=len(data)))
        for i,s in enumerate(submissions):
            first=len(chunks)
            for w in ([] if i<len(setup) else s['writes']):
                assert w['memory'] in identities, ('Unrestored CPU write',w)
                raw.seek(w['source']);data=raw.read(w['bytes']);assert len(data)==w['bytes']
                write(identities[w['memory']],w['offset'],data)
            for e in s['entries']:
                data=bytes.fromhex(e['bytes']);a,o=gpu(e['address'],len(data));write(a,o,data)
            entry_source=payload.tell()
            payload.write(b''.join(bytes.fromhex(e['entry']) for e in s['entries']))
            copy_engine=any(r['parent']==s['channel']and r['cls']==0xcab5 for r in stream['resources'])
            completion=completion_reader.completion_packet(s['entries'],copy_engine)
            assert completion is not None,('Unsupported completion packet',s['seq'],s['channel'])
            assert 'completion'in s,('Missing pre-publication completion observation',s['seq'])
            value=completion['expected'];a,o=gpu(completion['va'],16)
            previous=bytes.fromhex(s['completion']['before'])
            assert len(previous)==16 and struct.unpack_from('<I',previous)[0]!=value, ('Ambiguous original completion',s['seq'])
            completion_source=payload.tell();payload.write(previous)
            gpu_first=len(gpu_completions)
            for completion in s['gpu_completions']:
                ca,co=gpu(completion['va'],8)
                before=bytes.fromhex(completion['before'])
                assert len(before)==8 and struct.unpack('<Q',before)[0]!=completion['value']
                cs=payload.tell();payload.write(before)
                gpu_completions.append((ca,co,cs,completion['value'],int(completion.get('reset',True))))
            rows.append((s['channel'],first,len(chunks)-first,entry_source,len(s['entries']),a,o,completion_source,value,i<len(setup),gpu_first,len(gpu_completions)-gpu_first))
        for reset in stream.get('counter_resets',[]):
            ca,co=gpu(reset['va'],8);cs=payload.tell();payload.write(bytes.fromhex(reset['before']));counter_resets.append((ca,co,cs))
        total=payload.tell()
    output=json.loads(next(run.glob('output-*-prompt-a.json')).read_text())['output']
    a,o=gpu(output['va'],output['bytes'])
    gate=next(g for g in image['sampled_output_gate'] if g['phase']=='prompt-a')
    index=gate.get('reference_index',1)
    reference_case=json.loads((run/'reference.json').read_text())[0]
    if isinstance(reference_case['output_ids'][0],list):
        spec=importlib.util.spec_from_file_location('engine_order',Path(__file__).with_name('image-sglang.py'))
        adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
        order=next(g['order'] for g in image['sampled_output_gate'] if g['phase']=='prompt-a')
        reference=reference_case['output_ids'][order[0]][index]
    else:reference=reference_case['output_ids'][index]
    lines += [f'#define STATE_PLAN_REPEATS {4 if index==0 else 1}U',
              'static const NvU64 state_plan_reference[]={%s};'%','.join(str(t)+'ULL' for t in gate['tokens'])]
    output_bytes={'torch.int64':8,'torch.int32':4}[output['dtype']]
    lines += [f'#define STATE_OUTPUT_ALLOCATION {a}U',f'#define STATE_OUTPUT_OFFSET {o}ULL',f'#define STATE_OUTPUT_BYTES {output_bytes}U',f'#define STATE_OUTPUT_EXPECTED {reference}ULL',
              'static const struct state_chunk state_stream_chunks[]={']
    lines += ['{%d,%dULL,%dULL,%dULL},'%(c['allocation'],c['offset'],c['source'],c['bytes']) for c in chunks]
    lines += ['};','static const struct state_submission state_submissions[]={']
    lines += ['{%d,%d,%d,%dULL,%d,%d,%dULL,%dULL,%d,%d,%d,%d},'%r for r in rows]
    lines += ['};','static const struct state_gpu_completion state_gpu_completions[]={']
    lines += ['{%d,%dULL,%dULL,%dULL,%d},'%r for r in gpu_completions]
    lines += ['};','static const struct state_chunk state_counter_resets[]={']
    lines += ['{%d,%dULL,%dULL,8ULL},'%r for r in sorted(counter_resets)]
    lines += ['};']
    return lines


def compile_image(run, root=None):
    global ROOT
    if root is not None:ROOT=Path(root)
    image = json.loads((run / 'image.json').read_text())
    state = next(s for s in image['checkpoints'] if s['label'].endswith('-before'))
    if (run/'unmodified-reference.json').exists():
        state=next(s for s in image['checkpoints'] if s['label']==state['label'][:-6]+'after')
    clients = {m['client'] for m in state['gpu_mappings']}
    if len(clients) != 1:
        raise ValueError('Need separate native address spaces for these recorded RM clients: %r' % clients)
    client = next(iter(clients))
    allocations = {(a['client'], a['memory']): a for a in state['allocations']}
    imports = {(a['client'], a['memory']): a for a in state['imports']}
    template = next(a for a in allocations.values() if a['client'] == client and a['cls'] == 0x3e)
    coverage = {c['mapping']: c for c in state['coverage']}
    maps = {int(k): v for k, v in image['cpu_mappings'].items()}
    selected, mappings, identities = [], [], {}

    def append(key, descriptor, mapping, size):
        if key in identities:
            return identities[key]
        assert coverage[mapping]['missing'] == 0, ('Missing captured pages', mapping)
        index = len(selected)
        identities[key] = index
        selected.append(dict(descriptor, mapping=mapping, size=size, old_memory=key[1] if isinstance(key[0],int) else 0))
        return index

    def sysmem(size):
        p = bytearray.fromhex(template['params'])
        struct.pack_into('<Q', p, 64, size)
        return dict(template, params=p.hex())

    def backing(key):
        if key in identities:return identities[key]
        if key in allocations:
            a = allocations[key]
            size = struct.unpack_from('<Q', bytes.fromhex(a['params']), 64)[0]
            candidates = [identity for identity, view in maps.items() if view.get('memory') == key[1] and view['bytes'] == size and identity in coverage]
            assert candidates, ('No CPU image for GPU allocation', key)
            index = append(key, a, candidates[-1], size)
        elif key in imports:
            a = imports[key]
            size = struct.unpack_from('<Q', bytes.fromhex(a['params']), 32)[0] + 1
            index = append(key, sysmem(size), a['mapping'], size)
        else:
            raise ValueError('No captured backing object %r' % (key,))
        return index

    for m in state['gpu_mappings']:
        mappings.append(dict(m, allocation=backing((m['client'],m['memory']))))
    # Channel error notifiers need their original backing even without a GPU VA.
    for key,a in allocations.items():
        if a['client']==client and a['cls'] in (0x3e,0x40):backing(key)
    for pool in state['semaphore_pools']:
        index = append(('semaphore', pool['va']), sysmem(pool['bytes']), pool['mapping'], pool['bytes'])
        mappings.append(dict(allocation=index, va=pool['va'], bytes=pool['bytes'], offset=0))
    # A pinned CPU alias must share native backing, never silently become a copy.
    host = [(maps[s['mapping']]['cpu'], maps[s['mapping']]['cpu']+s['size']) for s in selected if s['cls']==0x3e]
    for i, (lo, hi) in enumerate(host):
        assert all(hi<=a or lo>=b for a,b in host[:i]), 'Captured host aliases require shared native backing'
    ROOT.mkdir(exist_ok=True)
    chunks = []
    with Path(image['raw']).open('rb') as source, (ROOT / 'memory.bin').open('wb') as payload:
        for index, a in enumerate(selected):
            pages = array('Q')
            with Path(coverage[a['mapping']]['index']).open('rb') as file:
                pages.fromfile(file, coverage[a['mapping']]['pages'])
            for page, position in enumerate(pages):
                assert position != MISSING
                if not position:
                    continue
                offset = page * 4096
                count = min(4096, a['size']-offset)
                source.seek(position)
                data = source.read(count)
                assert len(data) == count
                start = payload.tell()
                payload.write(data)
                if chunks and chunks[-1]['allocation']==index and chunks[-1]['offset']+chunks[-1]['bytes']==offset:
                    chunks[-1]['bytes'] += count
                else:
                    chunks.append(dict(allocation=index, offset=offset, source=start, bytes=count))
    size = (ROOT / 'memory.bin').stat().st_size
    lines = [f'#define STATE_PAYLOAD_BYTES {size}ULL', 'static const struct state_allocation state_allocations[]={']
    for a in selected:
        lines.append('{%d,%d,%d,%d,{%s}},' % (a['cls'], a['client'], a['device'], a['old_memory'], ','.join(map(str,bytes.fromhex(a['params'])))))
    lines += ['};', 'static const struct state_mapping state_mappings[]={']
    lines += ['{%d,%dULL,%dULL,%dULL},' % (m['allocation'],m['va'],m['bytes'],m['offset']) for m in mappings]
    lines += ['};', 'static const struct state_chunk state_chunks[]={']
    lines += ['{%d,%dULL,%dULL,%dULL},' % (c['allocation'],c['offset'],c['source'],c['bytes']) for c in chunks]
    lines += ['};']
    lines += resource_data(run,image)
    lines += submission_data(run,image,state,selected,mappings)
    spec=importlib.util.spec_from_file_location('engine_layout',Path(__file__).with_name('image-sglang.py'))
    adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
    request_contract=adapter.contract(run,image,state,mappings,ROOT/'memory.bin')
    lines += request_contract
    reference_rows=json.loads((run/'reference.json').read_text())[0]['output_ids']
    request_batch=len(reference_rows) if isinstance(reference_rows[0],list) else 1
    request_outputs=(len(reference_rows[0]) if isinstance(reference_rows[0],list) else len(reference_rows)) if '#define STATE_HAS_REQUEST 1' in request_contract else 0
    size=(ROOT/'memory.bin').stat().st_size
    lines += [f'#define STATE_IMAGE_BYTES {size}ULL']
    (ROOT / 'state-data.h').write_text('\n'.join(lines)+'\n')
    (ROOT / 'state.json').write_text(json.dumps(dict(source=str(run),checkpoint=state['label'],payload_bytes=size,allocations=len(selected),mappings=len(mappings),chunks=len(chunks),submissions=len(json.loads((run/'streams.json').read_text())['launches']) if (run/'streams.json').exists() else 0,request_outputs=request_outputs,request_batch=request_batch,plan_repeats=4 if image.get('sampled_output_gate',[{}])[0].get('reference_index')==0 else 1,bindings=[dict(memory=a['old_memory'],allocation=i) for i,a in enumerate(selected)],scope=('stock-prefill snapshot plus consecutive native decode; one warmup and three repeats' if request_outputs else 'opaque setup plus captured engine submission stream and sampler; warmup and three repeats' if (run/'streams.json').exists() else 'memory restore only; stream replay pending')),indent=2)+'\n')
    print('IMAGE_NATIVE_MEMORY_COMPILED', len(selected), len(mappings), size, flush=True)
    return ROOT


def restore(run):
    spec=importlib.util.spec_from_file_location('image_stream',Path(__file__).with_name('image-stream.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.compile_streams(run)
    compile_image(run)
    with (ROOT / 'build.log').open('wb') as log:
        subprocess.run(['bash', str(REPO / 'serve/kernels/build-state-image.sh'),str(ROOT)], cwd=REPO,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess.run(['flock', str(paths['gpu_lock']), 'python3', str(REPO / 'serve/kernels/image.py'),
                    'native', str(ROOT)], check=True)


def run_native(root):
    from guest import BASE, DEVICES, STOP, devices
    spec=importlib.util.spec_from_file_location('native_guest', REPO/'serve/kernels/native-guest.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    before=devices()
    assert not STOP.exists() and before[DEVICES[0]]['vendor']=='0x10de'
    assert all(d['driver']=='vfio-pci' for d in before.values())
    state=json.loads((root/'state.json').read_text())
    output=BASE/(time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'-native-state')
    output.mkdir();shutil.copyfile('/usr/share/OVMF/OVMF_VARS_4M.fd',output/'vars.fd')
    shutil.copyfile(root/'bzImage' if (root/'bzImage').exists() else root/'native/arch/x86/boot/bzImage',output/'bzImage')
    reserved=(state['payload_bytes']+4095)//4096*4096
    qmp=output/'qmp.sock'
    command=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on',
             '-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','24576',
             '-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-net','none',
             '-qmp',f'unix:{qmp},server=on,wait=off','-kernel',str(output/'bzImage'),
             '-append',f'console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 printk.time=1 panic=-1 keep_bootcon efi=noruntime memmap={reserved//1024}K$0x100000000',
             '-drive','if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on',
             '-drive',f'if=pflash,format=raw,unit=1,file={output}/vars.fd',
             '-device',f'loader,file={root}/memory.bin,addr=4294967296,force-raw=on']
    for device in DEVICES:command+=['-device','vfio-pci,host='+device]
    manifest=dict(command=command,before=before,source=state['source'],scope=state['scope'])
    print('IMAGE_NATIVE_START',output,flush=True)
    try:
        with (output/'boot.log').open('wb') as log:
            process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            try:
                deadline=time.monotonic()+600
                while process.poll() is None and time.monotonic()<deadline:
                    text=(output/'boot.log').read_text(errors='replace')
                    if 'MODELOS_READY' in text or 'Kernel panic' in text:break
                    time.sleep(.2)
                if process.poll() is None:helper.quit_guest(qmp)
                manifest['qemu_exit']=process.wait(timeout=15)
            except BaseException:
                process.kill();process.wait();raise
    finally:
        manifest['after']=devices()
        if manifest['after'][DEVICES[0]]['vendor']=='0xffff':STOP.write_text('GPU vendor0xffff after state restore; stop GPU work.\n')
        text=(output/'boot.log').read_text(errors='replace')
        manifest['pass']=('IMAGE_STATE_RESTORED' in text and 'L1_RM_CONTEXT cpl=0 mm=none' in text and 'MODELOS_READY' in text and manifest.get('qemu_exit')==0 and before==manifest['after'])
        if state.get('request_outputs'):
            rows=re.findall(r'IMAGE_REQUEST_REPLAY repeat=(\d+) native_tokens=(\d+) stock_prefill_tokens=(\d+) exact=1 elapsed_ns=(\d+)',text)
            manifest['requests']=[dict(zip(('repeat','native_tokens','stock_prefill_tokens','elapsed_ns'),map(int,row))) for row in rows]
            manifest['pass']=manifest['pass'] and len(rows)==4 and all(r['repeat']==i and r['native_tokens']==state.get('request_batch',1)*(state['request_outputs']-1) and r['stock_prefill_tokens']==state.get('request_batch',1) for i,r in enumerate(manifest['requests'])) and 'IMAGE_REQUEST_PASS' in text
        elif state.get('submissions'):
            rows=re.findall(r'IMAGE_PLAN_REPLAY repeat=(\d+) native_tokens=(\d+) exact=1 graph_ns=(\d+) elapsed_ns=(\d+)',text)
            manifest['plans']=[dict(zip(('repeat','native_tokens','graph_ns','elapsed_ns'),map(int,row))) for row in rows]
            manifest['pass']=manifest['pass'] and len(rows)==state.get('plan_repeats',1) and all(r['repeat']==i and r['native_tokens']==state.get('request_batch',1) for i,r in enumerate(manifest['plans']))
        (output/'result.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print('IMAGE_NATIVE_END',output,manifest['pass'],flush=True)
    raise SystemExit(0 if manifest['pass'] else 1)
