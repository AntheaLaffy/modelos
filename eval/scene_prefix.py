"""Optional disk-function probe after an unchanged ModelOS scene replay.

The existing Guest, compiled client, control routes and model owner do all work.
The original replay and the one extra probe have separate records.
"""
import json
from pathlib import Path
import time
from urllib.parse import urlsplit
from eval.result import save


def cache_disks(job, mode):
    if mode is None:
        return []
    path = job/'prefix-cache-input.raw'
    with path.open('xb') as volume:
        volume.truncate(mode['cache_bytes'])
    return [path]


def moves(log, offset, instance, source, destination):
    with log.open('rb') as stream:
        stream.seek(offset)
        lines = stream.read().decode(errors='replace').splitlines()
    result = []
    for line in lines:
        if 'ROLE_PREFIX_MOVE committed ' not in line:
            continue
        fields = dict(word.split('=', 1) for word in line.split() if '=' in word)
        if fields.get('from') != source or fields.get('to', '').rstrip(';') != destination:
            continue
        row = {key: int(fields[key].rstrip(';'), 16)
               for key in ('instance', 'object', 'generation', 'bytes')}
        if row['instance'] == instance:
            result.append(dict(row, raw=line))
    return result


def serving_target(stats, case, routes, target):
    """Resolve the original serving URL using the owner's registry order.

    The HTTP body model names an Image; /generate uses first_instance, which
    can be a runtime copy at the registry head. Lifecycle must follow that
    Instance, not the boot model's separately named control row.
    """
    route = routes[case.get('model_id', '')]
    path = urlsplit(route['url']).path
    if path == '/generate':
        row = stats['models'][0]
    elif path.startswith('/generate/') and path.removeprefix('/generate/').isdigit():
        instance = int(path.removeprefix('/generate/'))
        row = next(row for row in stats['models'] if row['instance'] == instance)
    else:
        raise ValueError('Prefix function serving route is unavailable: '+path)
    return row['id'], dict(url=route['url'], requested_target=target,
                           control_target=row['id'], instance=row['instance'])


def probe(job, mode, cases, target, control, requests, wait, timeout, routes=None):
    """One explicit spill, park/wake and original first-row replay, no VM."""
    result = dict(pass_=False, boundary=(
        'Function probe AFTER the original full replay, not an extra timed replay. '
        'One original corpus row is resent unchanged after explicit write/flush '
        'and park/wake. Matching instance/Object/generation/bytes readback plus '
        'model prefix restore is disk evidence; RAM hits alone are not. '
        'No independent numerical reference is invented.'))
    log = job/'guest/eval-boot.log'
    try:
        case = (next(row for row in cases if row['case_id'] == mode['case_id'])
                if mode.get('case_id') else cases[0])
        stats, _ = wait(control, target, 'ready', timeout)
        if routes is not None:
            original_target = target
            target, result['serving_route'] = serving_target(stats, case, routes, target)
            if target != original_target:
                stats, _ = wait(control, target, 'ready', timeout)
        instance = next(row['instance'] for row in stats['models'] if row['id'] == target)
        result['instance'] = instance
        offset = log.stat().st_size
        def post(action):
            reply = control('POST', '/modelos/control/%s/%d' % (action, instance))
            result[action] = reply
            if not reply.get('accepted') or reply.get('instance') != instance:
                raise RuntimeError('Prefix function control refused: '+action+' '+json.dumps(reply))
        post('prefix-spill')
        deadline = time.monotonic()+timeout
        while True:
            writes = moves(log, offset, instance, 'ram', 'disk')
            if writes:
                result['write_flush'] = writes[0]
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('No committed prefix write/flush after explicit spill')
            time.sleep(.05)
        post('park')
        result['parked'], _ = wait(control, target, 'retained', timeout)
        post('activate')
        result['ready_again'], _ = wait(control, target, 'ready', timeout)
        path = job/'prefix-probe-corpus.jsonl'
        with path.open('x') as corpus:
            corpus.write(json.dumps(case)+'\n')
        result['case_id'] = case['case_id']
        result['probe_corpus'] = str(path)
        probe_offset = log.stat().st_size
        result['traffic'] = requests('prefix-probe', str(path))
        if result['traffic'].get('complete') != 1:
            raise RuntimeError('Prefix function probe request did not complete')
        reads = moves(log, probe_offset, instance, 'disk', 'ram')
        identity = lambda row: tuple(row[key] for key in ('instance', 'object', 'generation', 'bytes'))
        matching = [row for row in reads if identity(row) == identity(result['write_flush'])]
        result['readbacks'] = reads
        if not matching:
            raise RuntimeError('Completed probe has no readback of the spilled Object/generation')
        with log.open('rb') as stream:
            stream.seek(probe_offset)
            restores = [line for line in stream.read().decode(errors='replace').splitlines()
                        if 'ROLE_PREFIX restored ' in line]
        result['model_restores'] = restores
        if not restores:
            raise RuntimeError('Disk readback has no completed model prefix restore')
        result['readback'] = matching[0]
        result['pass_'] = True
        return result
    except Exception as error:
        result['error'] = repr(error)
        raise
    finally:
        save(job/'prefix-function.json', result)
