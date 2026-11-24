"""The boot modes: what a functional boot waits for, and what it then claims.

`./modelos test boot` and `./modelos test cpu` are the same entry and the
same controller (`eval/job.py`); this module is that entry's mode table and
the boot wait itself. The table is the whole vocabulary: a mode says what it
waits for, what it claims, and which failures end it, and a mode a lane adds
here is a mode the entry offers. No second list can disagree with it.
"""
import http.client
import json
from pathlib import Path
import subprocess
import sys
import time
from tools.paths import build_locks, paths
from eval.memory import QEMU_OVERHEAD_MIB
ROOT=Path(__file__).resolve().parents[1]

def locks():
    """The one build's two leases, shared: a rebuild waits for this read."""
    return build_locks(paths['build'])

# One table for every mode: what it waits for, and what it then claims. The
# wait and the pass condition are the same list, so a mode cannot stop on
# less than it claims, and a claim cannot be narrower than its wait.
MODES = {
    'control': dict(
        boundary='No-GPU Rust serial/System metadata/control-plane HTTP only; no model arithmetic, parity or performance',
        gpu=False, deadline=90, requires=()),
    'native-image': dict(
        boundary='Actual no-GPU selected Native Image header, directory and body (weights/module bytes) reads plus control-plane HTTP; no model arithmetic, parity or performance',
        gpu=False, deadline=90, requires=(
            'ROLE_NATIVE_IMAGE admitted key=', 'ROLE_NATIVE_BODY disk_steps_complete')),
    'gpu-bootstrap': dict(
        boundary='Actual original GPU bootstrap/private MMU/channel and selected Native Image payload reads and fenced tensor/module/template/local/KV/input initialization and same-Instance native compiler binding plus control-plane HTTP; no model arithmetic, parity or performance',
        gpu=True, deadline=600, requires=(
            'ROLE_GPU_BOOTSTRAP fenced_complete',
            'ROLE_NATIVE_RESOURCES private_space_ready',
            'ROLE_NATIVE_RESOURCES channels_ready',
            'ROLE_NATIVE_IMAGE admitted key=',
            'ROLE_NATIVE_BODY disk_steps_complete',
            'ROLE_NATIVE_UPLOAD tensors_fenced',
            'ROLE_NATIVE_CODE modules_fenced',
            'ROLE_NATIVE_INSTANCE registered id=',
            'ROLE_NATIVE_RESOURCES entries_local_fenced',
            'ROLE_NATIVE_INPUTS pool_inputs_fenced',
            'ROLE_NATIVE_ACCEPTANCE bound instance=')),
}
# The same boot and resource table; this one continues with an original model
# request instead of ending at control-plane readiness.
MODES['native-request'] = dict(MODES['gpu-bootstrap'], native_request=True,
    boundary='Native HTTP model requests; completion is functional evidence, qualified reference IDs/text are report-only; no performance claim',
    requires=MODES['gpu-bootstrap']['requires']+('ROLE_NATIVE_TEXT ready binding=', 'ROLE_NATIVE_ROUNDS work_data_ready'))

# Same guest, reader and request client, with a real placement round trip.
MODES['native-placement'] = dict(MODES['native-request'], native_placement=True,
    boundary='Two original requests around same-Instance Image park/disk activation; reference differences recorded, no performance claim')

# The graph Image the catalogue also carries: same boot, one Flash request.
# Its own markers are what a pass claims, so the wait runs past the native
# Images' bindings instead of stopping at the first one.
MODES['graph-image'] = dict(
    boundary='Actual graph Image (MOSFLS01) read and parse, its Instance registration and one Flash request; no performance claim',
    gpu=True, deadline=900, requires=(
        'ROLE_GPU_BOOTSTRAP fenced_complete',
        'ROLE_NATIVE_CATALOGUE exhausted',
        'ROLE_NATIVE_IMAGE graph_admitted',
        'ROLE_GRAPH_INSTANCE registered',
        # The body stage is the one that reads the Image's own banks, so a
        # pass must reach its own marker: without it the guest stops at the
        # instance registration and says nothing about the reads.
        'ROLE_GRAPH_BODY disk_steps_complete',
        # The body finishing is not the bind: the class arenas are mapped on
        # a pass after the last load, and a mapping's fence finishes on the
        # pass after that. A job that stopped at the body line never saw
        # whether the arena lease was admitted (graph-image-r19 ended with
        # `graph_upload_pending` and no registry line at all). Since the merge
        # into the native path the arenas are mapped in place, then the same
        # Code, Resources and Acceptance bind the Flash Instance.
        'ROLE_GRAPH_RESIDENCY mapped',
        'ROLE_GRAPH_ACCEPTANCE bound'),
    # After the walk, one request to the Flash Instance (the second the
    # catalogue binds): a three-token prompt and four output tokens, so the
    # decode rounds after the prompt run too.
    flash_request=dict(instance=2, prompt=(1, 2, 3), budget=4),
    # Then Flash is parked, activated again on the same Instance, and asked
    # the same request; then one original request to the first native
    # Instance, while Flash is bound beside it on a shared compute channel.
    flash_placement=True,
    native_request=True)

# The same Image and request path with the prompt the packaged Strata worker
# answered in `core-flash-strata-o1` (eval/strata/reference-c1.json): 128
# prompt tokens, consumed one token a round, then the first output token,
# which the receipt sets beside the reference's.
def _strata_reference():
    reference = json.loads((Path(__file__).resolve().parent / 'strata' / 'reference-c1.json').read_text())
    return reference['input_ids'], reference['output_ids']


MODES['graph-image-strata'] = dict(
    MODES['graph-image'],
    boundary='Actual graph Image and one Flash request with the Strata reference prompt (core-flash-strata-o1); '
             'the first output token beside the reference; no performance claim',
    flash_request=dict(instance=2, prompt=tuple(_strata_reference()[0]), budget=1,
                       reference=tuple(_strata_reference()[1][:1]), timeout=600))

# The same prompt on the offload guest of docs/osdi/plan.md (20 vCPUs, the
# CPUs Strata's workers get), so Flash's CPU share runs on the plan's cores.
# Built with kernels/capture/image/inputs-qwen3-0.6b-and-flash.json it is
# Flash's own speed with its cache in VRAM; still diagnostic.
MODES['graph-image-strata-offload'] = dict(
    MODES['graph-image-strata'],
    boundary='Actual graph Image and one Flash request with the Strata reference prompt on the offload guest '
             '(20 vCPUs, docs/osdi/plan.md); the first output token beside the reference; no performance claim',
    profile='offload')

# The same prompt, then 64 decode tokens: the draft head's windows run, and
# their tokens are what a one-token-a-round decode emits (a run's receipt sets
# them beside such a run's).
MODES['graph-image-decode'] = dict(
    MODES['graph-image'],
    boundary='Actual graph Image and one Flash request with the Strata reference prompt and 64 decode tokens; '
             'no performance claim',
    flash_request=dict(instance=2, prompt=tuple(_strata_reference()[0]), budget=64, timeout=900))

# Item 9's focused functional continuation: the same original Flash prompt
# and offload guest, without parking or an unrelated native-model request.
# Raw serial/stream observations establish which prefill path actually ran;
# this mode neither changes benchmark scenes nor produces performance claims.
MODES['graph-prefill'] = dict(
    MODES['graph-image-strata-offload'],
    boundary='Flash-only original prompt and 64 output tokens in the offload GPU guest; '
             'prefill fences and text are retained for functional review, no performance qualification',
    native_request=False, flash_placement=False,
    flash_request=dict(MODES['graph-image-decode']['flash_request'],
                       reference=tuple(_strata_reference()[1][:64])))

# Four clients at once, each the three-token request: Flash runs them in
# slot windows, one state slot each; each client's tokens are set beside the
# lone request's (`graph-image`).
MODES['graph-image-concurrent'] = dict(
    MODES['graph-image'],
    boundary='Actual graph Image and four concurrent Flash requests in slot windows; no performance claim',
    flash_request=dict(instance=2, prompt=(1, 2, 3), budget=8, clients=4, timeout=600),
    flash_placement=False)

# A mode's own failure markers: reaching one ends its wait at once rather than
# at the deadline, so the failing phase is what the receipt records.
FAILURES = {
    'gpu-bootstrap': ('ROLE_GPU_BOOTSTRAP_ERROR', 'ROLE_GPU_BOOTSTRAP prepare_error',
                      'ROLE_NATIVE_RESOURCES private_space_error',
                      'ROLE_NATIVE_RESOURCES channels_error', 'ROLE_NATIVE_IMAGE_ERROR',
                      'ROLE_NATIVE_IMAGE source_error', 'ROLE_NATIVE_BODY_ERROR',
                      'ROLE_NATIVE_UPLOAD_ERROR', 'ROLE_NATIVE_CODE_ERROR', 'ROLE_NATIVE_RESOURCES init_error',
                      'ROLE_NATIVE_ACCEPTANCE bind_error', 'ROLE_NATIVE_ACCEPTANCE prepare_error'),
    'native-image': ('ROLE_NATIVE_IMAGE_ERROR', 'ROLE_NATIVE_IMAGE source_error',
                     'ROLE_NATIVE_BODY_ERROR'),
}

FAILURES['native-request'] = FAILURES['gpu-bootstrap'] + ('ROLE_NATIVE_ROUND prepare_error',)
FAILURES['graph-image'] = FAILURES['gpu-bootstrap'] + (
    'ROLE_NATIVE_IMAGE_ERROR',
    'ROLE_GRAPH_BODY_ERROR',
    'ROLE_GRAPH_RESIDENCY_ERROR',
    'ROLE_GRAPH_CODE_ERROR')
FAILURES['native-placement'] = FAILURES['native-request']
FAILURES['graph-image-strata'] = FAILURES['graph-image']
FAILURES['graph-image-decode'] = FAILURES['graph-image']
FAILURES['graph-image-concurrent'] = FAILURES['graph-image']
FAILURES['graph-image-strata-offload'] = FAILURES['graph-image']

def inputs(mode='control', case_id=None, reference=None, observe_owner=False, requests=None, request_file=None, reactivated_case=None, policy_object=None):
    if observe_owner and mode not in ('native-request','native-placement'):
        raise ValueError('Owner observation requires a native request or placement')
    if request_file is not None and mode not in ('native-request','native-placement','graph-prefill'):
        raise ValueError('--request-file requires a native request or graph-prefill boot mode')
    if reference is not None and mode not in ('native-request','native-placement','graph-prefill'):
        raise ValueError('--reference requires a native request or graph-prefill boot mode')
    if case_id is not None and mode not in ('native-request','native-placement'):
        raise ValueError('--case requires the native-request or native-placement boot mode')
    if policy_object is not None and mode!='graph-prefill':
        raise ValueError('--policy-object requires the graph-prefill functional mode')
    mode=dict(MODES[mode],name=mode)
    build=json.loads((paths['build']/'build-done.json').read_text())
    if not build.get('pass_')or build.get('boot_format')!='uefi-gpt':
        raise ValueError('Run the canonical full build with its one EFI/GPT Image first')
    disk=Path(build['disk']).resolve();kernel=Path(build['kernel']).resolve()
    if not disk.is_file()or not kernel.is_file():raise ValueError('Missing canonical build artifact')
    with disk.open('rb')as stream:
        stream.seek(512)
        if stream.read(8)!=b'EFI PART':raise ValueError('Canonical boot Image has no GPT')
    # The Image is a path that a later build replaces. Record what was there
    # when the job was submitted, so a guest that booted a different Image is
    # visible as such rather than passing for the one that was named.
    # Size and mtime are what changes when a build replaces the file, and they
    # cost one `stat`. No digest: the file is read here only to prove the GPT,
    # never to keep a hash of it (operator quote 140).
    stat=disk.stat()
    image=dict(path=str(disk),bytes=stat.st_size,modified_ns=stat.st_mtime_ns)
    memory=max(26624,build.get('required_memory_mib',0))
    result=dict(suite='boot',mode=mode['name'],boundary=mode['boundary'],
        gpu=mode['gpu'],gpu_passthrough=mode['gpu'],deadline=mode['deadline'],
        requires=list(mode['requires']),failures=list(FAILURES.get(mode['name'],())),
        role_memory_mib=memory,
        build=build,image=image,
        budget_mib=memory+QEMU_OVERHEAD_MIB+8192,host_budget_mib=8192,
        request=dict(method='GET',path='/modelos_stats'),
        source_identity=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    if mode.get('native_placement'):result['native_placement']=True
    if mode.get('flash_request'):
        result['flash_request']=dict(mode['flash_request'])
        if mode['name']=='graph-prefill' and request_file is not None:
            original=Path(request_file).resolve()
            selected=json.loads(original.read_text())
            result['flash_request'].update(prompt=selected['input_ids'],
                budget=selected['output_tokens'],request_path=str(original),case_id=selected.get('case_id'))
            result['flash_request'].pop('reference',None)
        elif mode['name']=='graph-prefill' and reference is not None:
            original=Path(reference).resolve()
            selected=json.loads(original.read_text())
            result['flash_request'].update(prompt=selected['input_ids'],reference=selected['output_ids'],
                budget=len(selected['output_ids']),reference_path=str(original))
    if policy_object is not None:
        result['flash_policy_object']=policy_input(policy_object)
    if mode.get('flash_placement'):result['flash_placement']=True
    # The guest's CPU profile, when the mode names one (eval/guest.py PROFILES).
    if mode.get('profile'):result['profile']=mode['profile']
    if mode.get('native_request'):
        from eval.native_request import inputs as request_inputs
        result['native_request']=request_inputs(case_id, reference, build.get('native_text_catalog',()), requests, request_file)
        if volume:=result['native_request'].get('cache_volume'):
            result['writable_disks']=[volume]
        if reactivated_case is not None:
            result['reactivated_probe']=request_inputs(reactivated_case,reference,build.get('native_text_catalog',()),1)
    result['observe_owner'] = observe_owner
    return result


def policy_input(path):
    """Retain the exact posted object body in this job's input evidence."""
    import base64
    path=Path(path).resolve()
    data=path.read_bytes()
    return dict(source=str(path),bytes=len(data),body_base64=base64.b64encode(data).decode('ascii'))


def attach_policy(vm,deadline,instance,object_):
    """Use the existing live policy-object control route before the request."""
    import base64,http.client
    record=dict(instance=instance,source=object_['source'],bytes=object_['bytes'])
    connection=http.client.HTTPConnection(vm.host,8000,timeout=max(1.0,deadline-time.monotonic()))
    try:
        connection.request('POST','/modelos/control/policy-object/%d'%instance,
            body=base64.b64decode(object_['body_base64']),
            headers={'Content-Type':'application/octet-stream','Connection':'close'})
        response=connection.getresponse()
        record.update(status=response.status,body=response.read().decode('utf-8',errors='replace'))
    except Exception as error:
        record['error']=repr(error)
    finally:
        connection.close()
    return record


def flash_placement(vm, deadline, spec, before):
    """Park the Flash Instance, activate it again from its retained body, and
    send the same request: the same Image and Instance, with the tokens
    compared. The lifecycle controls are the native placement check's."""
    import http.client
    identity = spec['instance']
    record = dict(instance=identity, controls=[])

    def control(action, method='GET'):
        connection = http.client.HTTPConnection(vm.host, 8000, timeout=max(1.0, deadline-time.monotonic()))
        try:
            connection.request(method, '/modelos/control/%s/%d' % (action, identity), headers={'Content-Length': '0'})
            response = connection.getresponse()
            value = json.loads(response.read())
        finally:
            connection.close()
        record['controls'].append(dict(action=action, status=response.status, response=value))
        if response.status != 200 or not value.get('accepted'):
            raise RuntimeError('Lifecycle command refused: ' + str(value))
        return value

    def until(state):
        while time.monotonic() < deadline:
            value = control('state')
            if value.get('state') == state:
                return value
            if value.get('state') == 4:
                raise RuntimeError('Flash placement failed with owners retained')
            time.sleep(.05)
        raise TimeoutError('Flash placement did not complete before the boot deadline')

    try:
        record['park'] = control('park', 'POST')
        record['parked'] = until(5)
        record['activate'] = control('activate', 'POST')
        record['ready'] = until(1)
        after = flash_request(vm, deadline, spec)
        record['after_output_ids'] = after.get('output_ids')
        record['after_status'] = after.get('status')
        record['after_elapsed_seconds'] = after.get('elapsed_seconds')
        record['after_frame_seconds'] = after.get('frame_seconds')
        record['same_tokens'] = after.get('output_ids') is not None and after.get('output_ids') == before.get('output_ids')
    except Exception as error:
        record['error'] = repr(error)
    return record


def flash_request(vm, deadline, spec):
    """One Flash request in the JSON form the native request client sends
    (input IDs, streamed, greedy), with no model name, so the text component
    binds the Instance's own. Its frames carry the token IDs. The HTTP status
    and the stream are evidence only; the guest log says what the round did."""
    import http.client
    prompt = list(spec['prompt'])
    payload = dict(input_ids=prompt, stream=True,
                   sampling_params=dict(temperature=0, max_new_tokens=spec['budget'], ignore_eos=True, stream_interval=1))
    record = dict(instance=spec['instance'], prompt=prompt, budget=spec['budget'], submitted=False)
    if spec.get('reference'):
        record['reference'] = list(spec['reference'])
    remaining = max(1.0, min(float(spec.get('timeout', 120.0)), deadline-time.monotonic()))
    connection = http.client.HTTPConnection(vm.host, 8000, timeout=remaining)
    try:
        # Host wall-clock seconds from the POST: each stream chunk that
        # carries a data frame, and the end. Raw data, not a measurement
        # setting.
        started = time.monotonic()
        connection.request('POST', '/generate/%d' % spec['instance'], body=json.dumps(payload).encode(),
                           headers={'Content-Type': 'application/json', 'Connection': 'close'})
        record['submitted'] = True
        response = connection.getresponse()
        record['status'] = response.status
        # The stream ends when the server closes it; keep whatever arrived
        # before that or the deadline.
        received = bytearray()
        frames = []
        try:
            while len(received) < 65536:
                chunk = response.read1(4096)
                if not chunk:
                    break
                if b'data: {' in chunk:
                    frames.append(round(time.monotonic() - started, 4))
                received += chunk
        except Exception as error:
            record['read_error'] = repr(error)
        record['frame_seconds'] = frames
        record['elapsed_seconds'] = round(time.monotonic() - started, 4)
        record['body'] = received.decode('latin-1')
        # The stream's last data frame names every output token so far.
        for line in record['body'].splitlines():
            if line.startswith('data: {'):
                try:
                    record['output_ids'] = json.loads(line[6:]).get('output_ids', record.get('output_ids'))
                except ValueError:
                    pass
        if 'reference' in record and 'output_ids' in record:
            record['matches_reference'] = record['output_ids'][:len(record['reference'])] == record['reference']
    except Exception as error:
        record['error'] = repr(error)
    finally:
        connection.close()
    # What the guest's owner says about its Instances and Requests after it.
    stats = http.client.HTTPConnection(vm.host, 8000, timeout=10)
    try:
        stats.request('GET', '/modelos_stats', headers={'Connection': 'close'})
        record['stats'] = stats.getresponse().read(65536).decode('latin-1')
    except Exception as error:
        record['stats_error'] = repr(error)
    finally:
        stats.close()
    return record


def run(job, config, result, vm):
    """Wait for the mode's evidence, then judge it, on a launched guest.

    The wait and the pass condition are the same list, so a mode cannot stop
    on less than it claims, and a claim cannot be narrower than its wait.
    Every required line is kept verbatim in the receipt: the guest's own
    words, not this module's summary of them.
    """
    result['real_guest_started']=True;result['qemu_pid']=vm.pid
    # When the guest itself started talking, on the host clock (raw data: the
    # guest's first print, which a reader can order against the host without
    # trusting either clock).
    try:
        result['guest_start']=dict(host_ns=time.monotonic_ns(),
            log_bytes=(job/'guest/eval-boot.log').stat().st_size)
    except OSError:
        result['guest_start']=None
    deadline=time.monotonic()+config['deadline'];observed=None
    while time.monotonic()<deadline:
        log=(job/'guest/eval-boot.log').read_text(errors='replace')
        # A stage-boundary observation, once, without a timeout
        # threshold or another boot. Keep CPU states if the owner
        # never gets as far as the NVMe/HTTP failure collector.
        if 'ROLE_READY cores started' in log and 'ROLE_NVME_READY' not in log and 'after_cores' not in result:
            result['after_cores'] = dict(
                registers=vm.qmp('human-monitor-command',{'command-line':'info registers'}),
                cpus=vm.qmp('human-monitor-command',{'command-line':'info cpus'}))
        if any(marker in log for marker in ('ROLE_EXCEPTION','ROLE_PANIC','ROLE_ABORT','ROLE_SYSTEM_IMAGE_ERROR')):raise RuntimeError('Guest fatal boot state; see retained serial log')
        if vm.poll()is not None:raise RuntimeError('Guest exited before first HTTP response')
        if any(marker in log for marker in config['failures']):
            result['pci']=vm.qmp('human-monitor-command',{'command-line':'info pci'})
            result['registers']=vm.qmp('human-monitor-command',{'command-line':'info registers'})
            raise RuntimeError('Actual GPU resource activation refused; see original serial diagnostic')
        if 'ROLE_BOOT rust entry' in log and 'ROLE_SYSTEM_IMAGE segments=' in log and observed is None:
            connection=http.client.HTTPConnection(vm.host,8000,timeout=.5)
            try:
                result['http_attempts']+=1
                connection.request('GET','/modelos_stats',headers={'Connection':'close'})
                response=connection.getresponse();body=response.read(4096)
                observed=dict(status=response.status,body=body.decode('utf-8',errors='replace'))
                result['http']=observed
            except(OSError,http.client.HTTPException)as error:
                kind=type(error).__name__
                result['http_errors'][kind]=result['http_errors'].get(kind,0)+1
                result['last_http_error']=repr(error)
            finally:connection.close()
        # The mode is done when the answer is in and every line it
        # requires has been written. Nothing narrower stops it: the
        # pass condition below is this same list.
        target_ready=True
        if config.get('native_request'):
            from eval.native_request import ready as request_ready
            target=request_ready(config['native_request'],log)
            target_ready=target is not None
            if target_ready:result['native_request_target']=target
        if observed is not None and all(marker in log for marker in config['requires']) and target_ready:break
        time.sleep(.05)
    if config.get('flash_request') and all(marker in log for marker in config['requires']):
        spec = dict(config['flash_request'])
        # The Flash Instance is whichever the catalogue bound it as: its own
        # acceptance line names it (0.6B and 8B come first when both load).
        import re
        bound = re.search(r'ROLE_GRAPH_ACCEPTANCE bound instance=([0-9a-f]+)', log)
        if bound:
            spec['instance'] = int(bound.group(1), 16)
        if config.get('flash_policy_object'):
            result['flash_policy_object']=attach_policy(vm,deadline,spec['instance'],config['flash_policy_object'])
        if spec.get('clients', 1) > 1:
            # Every client's own connection, sent together.
            import threading
            records = [None] * spec['clients']

            def client(i):
                records[i] = flash_request(vm, deadline, spec)
            threads = [threading.Thread(target=client, args=(i,)) for i in range(spec['clients'])]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            outputs = [r.get('output_ids') if r else None for r in records]
            result['flash_request'] = dict(records[0] or {}, clients=records,
                                           same_tokens=all(o is not None and o == outputs[0] for o in outputs))
        else:
            result['flash_request'] = flash_request(vm, deadline, spec)
        if config.get('flash_placement') and result['flash_request'].get('status') == 200:
            result['flash_placement'] = flash_placement(vm, deadline, spec, result['flash_request'])
        # Give the round's own lines time to reach the serial log.
        time.sleep(3)
    if config.get('native_request'):
        if not all(marker in log for marker in config['requires']):
            result['registers']=vm.qmp('human-monitor-command',{'command-line':'info registers'})
            result['cpus']=vm.qmp('human-monitor-command',{'command-line':'info cpus'})
            raise RuntimeError('No model request before actual round-data readiness')
        from eval.native_request import run as request_check
        target=result.get('native_request_target')
        if target is None:raise RuntimeError('Requested original Image has no completed native binding before deadline')
        selected=dict(config['native_request'],target=target,endpoint='/generate/'+str(target['instance']),
                      observe_owner=config.get('observe_owner',False))
        result['native_request']=request_check(vm,job,selected,deadline)
        if config.get('native_placement'):
            from eval.native_placement import run as placement_check
            if config.get('reactivated_probe'):
                selected['reactivated_probe']=dict(config['reactivated_probe'],
                    target=target,endpoint=selected['endpoint'],observe_owner=selected['observe_owner'])
            result['native_placement']=placement_check(vm,job,selected,result['native_request'],deadline)

        log=(job/'guest/eval-boot.log').read_text(errors='replace')
    result['http']=observed
    result['rust_entry']='ROLE_BOOT rust entry' in log
    result['system_header_read']='ROLE_SYSTEM_IMAGE segments=' in log
    # Every line the mode requires, kept verbatim: the receipt is
    # the guest's own words, not this file's summary of them.
    result['requires_lines']={marker:[row for row in log.splitlines()if marker in row][-1:]
        for marker in config['requires']}
    result['gpu_bootstrap_complete']='ROLE_GPU_BOOTSTRAP fenced_complete' in log
    result['private_space_ready']='ROLE_NATIVE_RESOURCES private_space_ready' in log
    result['native_channels_ready']='ROLE_NATIVE_RESOURCES channels_ready' in log
    result['native_image_admitted']='ROLE_NATIVE_IMAGE admitted key=' in log
    if result['native_image_admitted']:
        result['native_image_line']=[row for row in log.splitlines()if 'ROLE_NATIVE_IMAGE admitted key=' in row][-1]
        result['model_disk_features']=[row for row in log.splitlines()if 'ROLE_MODEL_DISK_FEATURES' in row]
    result['native_bound']='ROLE_NATIVE_ACCEPTANCE bound instance=' in log
    result['native_kv_inputs_initialized']='ROLE_NATIVE_INPUTS pool_inputs_fenced' in log
    result['native_instance_registered']='ROLE_NATIVE_INSTANCE registered id=' in log
    result['native_entries_local_initialized']='ROLE_NATIVE_RESOURCES entries_local_fenced' in log
    if result['native_entries_local_initialized']:
        result['native_resources_line']=[row for row in log.splitlines()if 'ROLE_NATIVE_RESOURCES entries_local_fenced' in row][-1]
    result['native_code_uploaded']='ROLE_NATIVE_CODE modules_fenced' in log
    if result['native_code_uploaded']:
        result['native_code_line']=[row for row in log.splitlines()if 'ROLE_NATIVE_CODE modules_fenced' in row][-1]
    result['native_tensors_uploaded']='ROLE_NATIVE_UPLOAD tensors_fenced' in log
    if result['native_tensors_uploaded']:
        result['native_upload_line']=[row for row in log.splitlines()if 'ROLE_NATIVE_UPLOAD tensors_fenced' in row][-1]
    result['native_body_complete']='ROLE_NATIVE_BODY disk_steps_complete' in log
    if result['native_body_complete']:
        line=[row for row in log.splitlines()if 'ROLE_NATIVE_BODY disk_steps_complete' in row][-1]
        result['native_body_line']=line
        # What the read moved, as its own line states it, so a run
        # that read nothing cannot look like a full read.
        # `t=<ns>` is the guest's own stamp for the line, not a body field.
        result['native_body_bytes']={field.split('=')[0]:int(field.split('=')[1].removesuffix(';'),16)
            for field in line.split()if '=' in field and not field.startswith('t=')}
    # The Image named at submit is the one the guest ran: another
    # build may have replaced the file under it between the two.
    stat=Path(config['image']['path']).stat()
    result['image_unchanged']=(stat.st_size,stat.st_mtime_ns)==(
        config['image']['bytes'],config['image']['modified_ns'])
    result['pass_']=bool(observed and observed['status']==200
        and json.loads(observed['body']).get('control_plane')is True
        and all(row for row in result['requires_lines'].values())
        and result['image_unchanged']
        and (not config.get('native_request')or result['native_request']['pass_'])
        and (not config.get('native_placement')or result['native_placement']['pass_']))
    if not result['pass_']:
        result['registers']=vm.qmp('human-monitor-command',{'command-line':'info registers'})
        if not result['image_unchanged']:
            raise RuntimeError('The Image was replaced while the guest ran; this is not a receipt for the Image the job named')
        if config.get('native_placement'):
            raise RuntimeError('Native Image park/reactivation did not complete; see native-placement.json')
        raise RuntimeError('Required real boot/HTTP/GPU-resource evidence absent at the declared deadline')

    return result
