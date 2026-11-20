# SPDX-License-Identifier: MIT
"""Image park/read/re-activation in the existing functional boot guest.

Management completion and both original requests are functional outcomes;
reference agreement remains a number. Optional peer request files retain both
Stores' disk Snapshots before either readback. There is no separate VM or GPU runner.
"""
import http.client
import json
import time
from eval.result import save
from eval.native_request import run as request, ready as request_ready


def retain_before(job):
    """Move original request bytes once, keeping this same guest's log."""
    saved=job/'before-park';saved.mkdir()
    files=[]
    for path in sorted(job.glob('native-request*')):
        if path.is_file() or path.is_dir():
            target=saved/path.name;path.rename(target);files.append(str(target))
    return files


def completed(row):
    return bool(row.get('complete') and row.get('status')==200)


def committed_spill(line, target):
    if 'ROLE_PREFIX_MOVE committed' not in line or 'from=ram to=disk' not in line:return False
    fields=dict(word.split('=',1) for word in line.split() if '=' in word)
    try:return int(fields['instance'],16)==target
    except (KeyError,ValueError):return False


def run(vm, job, config, before, deadline):
    if config.get('pressure_copies'):
        from eval.native_pressure import run as pressure
        return pressure(vm,job,config,before,deadline)
    result = dict(pass_=False, before=before, controls=[],
        boundary='Same Image/Instance park then disk activation and one more original request; no timing or broader model claim')
    # Preserve every first-request byte before the same client writes its next
    # response. This is a raw-record move, with no copy or overwritten record.
    result['before_files'] = retain_before(job)
    connection = http.client.HTTPConnection(vm.host, 8000,
        timeout=max(1, deadline-time.monotonic()))
    identity = config['target']['instance']

    def control(action, method='GET', target=identity):
        path = '/modelos/control/' + action + '/' + str(target)
        started = time.monotonic_ns()
        connection.request(method, path, headers={'Content-Length':'0'})
        response = connection.getresponse()
        raw = response.read()
        value = json.loads(raw)
        result['controls'].append(dict(path=path, method=method,
            started_monotonic_ns=started, ended_monotonic_ns=time.monotonic_ns(),
            status=response.status, response=value))
        if response.status != 200 or not value.get('accepted') or value.get('instance') != target:
            raise RuntimeError('Lifecycle command refused: ' + str(value))
        return value

    def until(state, target=identity):
        while time.monotonic() < deadline:
            value = control('state',target=target)
            if value['state'] == state:
                return value
            if value['state'] == 4:
                raise RuntimeError('Image placement failed with owners retained')
            time.sleep(.05)
        raise TimeoutError('Image placement did not complete before the original boot deadline')

    try:
        if not completed(before):
            raise RuntimeError('No completed request before park')
        # A completed cohort may leave an owner-initiated capacity rebuild
        # draining. Let that same lifecycle finish before requesting park.
        result['before_state'] = until(1)
        nodes=[(identity,result,job,config)]
        if config.get('cache_peers'):
            result['cache_peers']=[]
            result['boundary']=('Same guest: complete each original model request, spill every saved Snapshot '
                'before any readback, park/reactivate each original Instance, then restore and serve each. '
                'One cache queue; reference differences and Move rates are records, no performance claim.')
        for number,selected in enumerate(config.get('cache_peers',[])):
            while time.monotonic()<deadline:
                target=request_ready(selected,(job/'guest/eval-boot.log').read_text(errors='replace'))
                if target is not None:break
                time.sleep(.05)
            else:raise TimeoutError('Peer model binding did not complete before the original boot deadline')
            directory=job/('cache-peer-%02d'%number);directory.mkdir()
            # Every per-model stream refers to this ONE original guest. No
            # second VM/log copy or overwritten first-request record exists.
            (directory/'guest').symlink_to((job/'guest').resolve(),target_is_directory=True)
            selected=dict(selected,target=target,endpoint='/generate/'+str(target['instance']))
            peer=dict(target=target,model=selected['model'],directory=str(directory))
            result['cache_peers'].append(peer)
            peer['before']=request(vm,directory,selected,deadline)
            if not completed(peer['before']):raise RuntimeError('No completed peer request before spill')
            peer['before_files']=retain_before(directory)
            peer['before_state']=until(1,target['instance'])
            nodes.append((target['instance'],peer,directory,selected))
        for target,record,_,_ in nodes if config.get('spill_prefix') else []:
            # Move the already-saved frame through the same owner/queue. The
            # HTTP acknowledgement selects it; only the original data+flush
            # completion allows this functional workload to proceed to park.
            log=job/'guest/eval-boot.log'
            offset=log.stat().st_size
            record['prefix_spill_accept']=control('prefix-spill','POST',target)
            while time.monotonic()<deadline:
                with log.open('rb') as stream:
                    stream.seek(offset);lines=stream.read().decode(errors='replace').splitlines()
                fences=[line for line in lines if committed_spill(line,target)]
                if fences:
                    record['prefix_spill_fence']=fences[-1];break
                time.sleep(.05)
            else:raise TimeoutError('Prefix Move write/flush did not complete; original owners retained')
        for target,record,_,_ in nodes:
            record['park_accept']=control('park','POST',target)
            record['parked']=until(5,target)
        for target,record,_,_ in nodes:
            record['activate_accept']=control('activate','POST',target)
            record['ready_again']=until(1,target)
        after_config = config
        if config.get('reactivated_probe'):
            # This is the original selected case at B1 on the SAME physical
            # Instance/capacity. Flush original cache lookup so it exercises
            # fresh full prefill, not KV saved by the pressure cohort.
            result['prefix_flush'] = control('prefix-flush', 'POST')
            after_config = config['reactivated_probe']
            result['probe_case'] = after_config['case']['case_id']
            result['boundary'] = ('Original pressure cohort then one original B1 case on the same '
                'parked/reactivated Instance; cached lookup flushed before fresh prefill. '
                'All numerical and logits observations are records, never functional gates.')
        if after_config.get('observe_logits'):
            from eval.observe_logits import Observation
            observed = after_config['observe_logits']
            with Observation(vm, job, observed, deadline) as observation:
                result['after'] = request(vm, job, after_config, deadline)
            result['logits_observation'] = observation.receipt
            step = observed['step']
            actual = result['after'].get('output_ids', [])
            expected = after_config['case'].get('output_ids', [])
            result['logits_observation'].update(history_matches_reference=
                len(actual) >= step and actual[:step] == expected[:step],
                output_token_at_step=actual[step] if step < len(actual) else None)
        else:
            result['after'] = request(vm, job, after_config, deadline)
        for _,record,directory,selected in nodes[1:]:
            record['after']=request(vm,directory,selected,deadline)
        result['pass_']=all(completed(record['after']) for _,record,_,_ in nodes)
    except Exception as error:
        result['error'] = repr(error)
    finally:
        connection.close()
        save(job/'native-placement.json', result)
    return result
