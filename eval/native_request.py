# SPDX-License-Identifier: MIT
"""One unchanged original Native smoke case through the unified boot guest.

This is a functional request/reference observation, not a benchmark or another
boot runner. The original HTTP client and stream parser own the wire; the
Oracle records numerical differences.
"""
import http.client
import json
import time
from pathlib import Path
from eval.boundary import parse_stream
from eval.gates import Oracle
from eval.result import save

REFERENCE = Path(__file__).resolve().parents[1] / 'bench/corpora/qwen3-0.6b-smoke-reference.json'


def first_divergence(expected, actual):
    """Where two token lists first differ, and how long the shared prefix is.

    Recorded, not compared: it says how far a run agrees with the reference,
    which is what a reader needs when the count of mismatches is not zero."""
    for at,(want,got) in enumerate(zip(expected or [], actual or [])):
        if want != got:
            return dict(index=at, expected=want, actual=got, shared_prefix=at)
    short = min(len(expected or []), len(actual or []))
    return dict(index=None, expected=None, actual=None, shared_prefix=short)


def inputs(case_id=None, reference=None, catalog=()):
    reference=Path(reference or REFERENCE).resolve()
    oracle = Oracle(reference)
    case = oracle.cases[0] if case_id is None else next(
        (row for row in oracle.cases if row['case_id'] == case_id), None)
    if case is None:
        raise ValueError('Unknown original smoke case: ' + str(case_id))
    if len(case['input_ids']) != 128 or len(case['output_ids']) != 128:
        raise ValueError('Original smoke case is not 128/128; no witness was submitted')
    model=oracle.provenance.get('model')
    matches=[row for row in catalog if row.get('catalog',{}).get('name')==model]
    if len(matches)!=1 or matches[0].get('comparison')!='literal bytes equal to boot tokenizer':
        raise ValueError('Reference model needs one actually admitted Native text/catalogue binding')
    key=matches[0]['catalog']['key']
    if type(key) is not int or key<=0:raise ValueError('Invalid admitted Image identity')
    # No digest of the reference (operator quote 140): its path and its own
    # recorded provenance identify it, and a reader checks the file directly.
    return dict(reference=str(reference),
                provenance=oracle.provenance, case=case, model=model,image_key=key,
                boundary='ONE original128/128 request; the reference is a recorded number beside it, '
                    'no gate, no performance or broader model claim')


def boot_log_mtime(job):
    """When the retained boot log was LAST written, on the host's wall clock.

    This is a file mtime, not when the guest started: the log grows for the
    whole run, so its mtime is the end of the guest's output. It used to be
    called `guest_start_ns`, which named a different fact. Cold start's
    monotonic instant is `boot.run`'s `guest_start`; this is only an order
    record beside the SSE events.
    """
    log = job/'guest/eval-boot.log'
    try:
        return dict(host_wall_ns=log.stat().st_mtime_ns, bytes=log.stat().st_size)
    except OSError:
        return None


def ready(config, log):
    """The actual completed binding supplies the endpoint, not an ordinal guess."""
    found=None
    for line in log.splitlines():
        # Every boot line now begins `t=<ns> `, the guest's own stamp.
        head, _, body = line.partition(' ')
        if head.startswith('t=') and head[2:].isdigit():line = body
        if not line.startswith('ROLE_NATIVE_ROUNDS work_data_ready instance=') or not line.endswith('; model_execution_pending'):
            continue
        words=dict(word.split('=',1) for word in line.split() if '=' in word)
        try:instance=int(words['instance'],16);image=int(words['image'],16)
        except (KeyError,ValueError):continue
        if image==config['image_key'] and instance>0:
            found=dict(instance=instance,image_key=image,line=line)
    return found


def run(vm, job, config, deadline):
    """Retain the actual request, raw dechunked SSE and the original comparison."""
    case = config['case']
    payload = dict(model=config['model'], input_ids=case['input_ids'], stream=True,
                   sampling_params=dict(temperature=0, max_new_tokens=len(case['output_ids']),
                                        ignore_eos=True, stream_interval=1))
    save(job/'native-request-inputs.json', config)
    save(job/'native-request-body.json', payload)
    result = dict(pass_=False, boundary=config['boundary'], reference=config['reference'],
                  case_id=case['case_id'], request_submitted=False, complete=False)
    connection = None
    owner_progress = None
    raw = bytearray()
    result['connect_attempts'] = []
    try:
        # Establish TCP before handing http.client any POST bytes. A busy boot
        # can miss ARP while initializing another Image; connect refusal is
        # not a submitted Request. The original boot deadline bounds this wait.
        while connection is None:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError('No TCP connection before the original boot deadline')
            attempt = dict(started_monotonic_ns=time.monotonic_ns())
            candidate = http.client.HTTPConnection(vm.host, 8000, timeout=max(.001, remaining))
            try:
                candidate.connect()
            except OSError as error:
                candidate.close()
                attempt.update(error=repr(error), ended_monotonic_ns=time.monotonic_ns())
                result['connect_attempts'].append(attempt)
                if time.monotonic() >= deadline:
                    raise
                time.sleep(min(.05, max(0, deadline-time.monotonic())))
            else:
                connection = candidate
                attempt.update(connected=True, ended_monotonic_ns=time.monotonic_ns())
                result['connect_attempts'].append(attempt)
        # Once POST begins its outcome can be uncertain even if send raises.
        # Never retry that logical Request or misreport it as never attempted.
        result['request_submitted'] = True
        result['post_started_monotonic_ns'] = time.monotonic_ns()
        connection.request('POST', config['endpoint'], json.dumps(payload),
                           headers={'Content-Type':'application/json','Connection':'close'})
        response = connection.getresponse()
        result['headers_monotonic_ns'] = time.monotonic_ns()
        result['status'] = response.status
        result['headers'] = response.getheaders()
        if config.get('observe_owner'):
            try:
                from tests.owner_progress import OwnerProgress
                owner_progress = OwnerProgress(vm, job).start()
                result['owner_progress'] = str(owner_progress.path)
            except Exception as error:
                result['owner_progress_error'] = repr(error)
        # A host time for every SSE line as it arrives, and for the guest's
        # own start: raw data, no timing claim (the guest's clock and this
        # one are different clocks, and the numbers are kept so a reader can
        # see order and gaps without trusting either).
        events = []
        opened = time.monotonic_ns()
        with (job/'native-request.sse').open('wb') as evidence:
            while True:
                line = response.readline()
                if not line:
                    break
                if owner_progress is not None and line.startswith(b'data: '):
                    owner_progress.first_event()
                evidence.write(line); evidence.flush(); raw.extend(line)
                arrived = time.monotonic_ns()
                # A position in the SAME raw serial stream relates this
                # token to another Image's activation records. Missing serial
                # evidence changes no request/comparison/pass outcome.
                try:
                    serial_bytes = (job/'guest/eval-boot.log').stat().st_size
                except OSError:
                    serial_bytes = None
                events.append(dict(host_ns=arrived - opened, received_monotonic_ns=arrived,
                                   bytes=len(line), serial_bytes=serial_bytes,
                                   kind='event' if line.startswith(b'data: ') else 'other'))
                if len(raw)>16<<20:
                    raise ValueError('Response exceeds the retained functional request budget')
        result['sse_events'] = events
        result['boot_log_mtime'] = boot_log_mtime(job)
        output, text, counts, available = parse_stream(raw.splitlines(), 1, len(case['output_ids']), 'sglang')
        result.update(output_ids=output[0], output_text=text[0], completion_tokens=counts[0],
                      complete=available and counts[0]==len(case['output_ids']))
        result['comparison'] = Oracle(config['reference']).check(
            case['output_ids'], case['output_text'], output[0], text[0])
        # The reference is a number beside the run, never a gate (operator
        # quote 157; design: "it blocks nothing"). A job passes when the
        # request completes; how far its tokens agree is recorded next to it.
        result['comparison']['first_divergence'] = first_divergence(
            case['output_ids'], output[0])
        result['pass_'] = bool(response.status==200 and result['complete'])
    except BaseException as error:
        result['error'] = repr(error)
    finally:
        if owner_progress is not None:
            try:
                owner_progress.close()
            except Exception as error:
                result['owner_progress_error'] = repr(error)
        if connection is not None:
            connection.close()
        result['serial_tail'] = (job/'guest/eval-boot.log').read_text(errors='replace')[-12000:]
        save(job/'native-request.json', result)
    return result
