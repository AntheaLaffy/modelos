# SPDX-License-Identifier: MIT
"""One Image park/read/re-activation in the existing functional boot guest.

Management completion and both original requests are functional outcomes;
reference agreement remains a number. There is no separate VM or GPU runner.
"""
import http.client
import json
import time
from eval.result import save
from eval.native_request import run as request


def run(vm, job, config, before, deadline):
    result = dict(pass_=False, before=before, controls=[],
        boundary='Same Image/Instance park then disk activation and one more original request; no timing or broader model claim')
    saved = job / 'before-park'
    saved.mkdir()
    # Preserve every first-request byte before the same client writes its next
    # response. This is a raw-record move, with no copy or overwritten record.
    result['before_files'] = []
    for path in sorted(job.glob('native-request*')):
        if path.is_file() or path.is_dir():
            target = saved / path.name
            path.rename(target)
            result['before_files'].append(str(target))
    connection = http.client.HTTPConnection(vm.host, 8000,
        timeout=max(1, deadline-time.monotonic()))
    identity = config['target']['instance']

    def control(action, method='GET'):
        path = '/modelos/control/' + action + '/' + str(identity)
        started = time.monotonic_ns()
        connection.request(method, path, headers={'Content-Length':'0'})
        response = connection.getresponse()
        raw = response.read()
        value = json.loads(raw)
        result['controls'].append(dict(path=path, method=method,
            started_monotonic_ns=started, ended_monotonic_ns=time.monotonic_ns(),
            status=response.status, response=value))
        if response.status != 200 or not value.get('accepted') or value.get('instance') != identity:
            raise RuntimeError('Lifecycle command refused: ' + str(value))
        return value

    def until(state):
        while time.monotonic() < deadline:
            value = control('state')
            if value['state'] == state:
                return value
            if value['state'] == 4:
                raise RuntimeError('Image placement failed with owners retained')
            time.sleep(.05)
        raise TimeoutError('Image placement did not complete before the original boot deadline')

    try:
        if not before.get('complete') or before.get('status') != 200:
            raise RuntimeError('No completed request before park')
        # A completed cohort may leave an owner-initiated capacity rebuild
        # draining. Let that same lifecycle finish before requesting park.
        result['before_state'] = until(1)
        if config.get('spill_prefix'):
            # Move the already-saved frame through the same owner/queue. The
            # HTTP acknowledgement selects it; only the original data+flush
            # completion allows this functional workload to proceed to park.
            log=job/'guest/eval-boot.log'
            offset=log.stat().st_size
            result['prefix_spill_accept']=control('prefix-spill','POST')
            while time.monotonic()<deadline:
                with log.open('rb') as stream:
                    stream.seek(offset);lines=stream.read().decode(errors='replace').splitlines()
                fences=[line for line in lines if 'ROLE_PREFIX_MOVE committed' in line and 'from=ram to=disk' in line]
                if fences:
                    result['prefix_spill_fence']=fences[-1];break
                time.sleep(.05)
            else:raise TimeoutError('Prefix Move write/flush did not complete; original owners retained')
        result['park_accept'] = control('park', 'POST')
        result['parked'] = until(5)
        result['activate_accept'] = control('activate', 'POST')
        result['ready_again'] = until(1)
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
        result['pass_'] = bool(result['after'].get('complete')
            and result['after'].get('status') == 200)
    except Exception as error:
        result['error'] = repr(error)
    finally:
        connection.close()
        save(job/'native-placement.json', result)
    return result
