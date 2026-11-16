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
        result['park_accept'] = control('park', 'POST')
        result['parked'] = until(5)
        result['activate_accept'] = control('activate', 'POST')
        result['ready_again'] = until(1)
        result['after'] = request(vm, job, config, deadline)
        result['pass_'] = bool(result['after'].get('complete')
            and result['after'].get('status') == 200)
    except Exception as error:
        result['error'] = repr(error)
    finally:
        connection.close()
        save(job/'native-placement.json', result)
    return result
