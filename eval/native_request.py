# SPDX-License-Identifier: MIT
"""Native requests through the unified boot guest and original HTTP parser.

Unchanged original cases keep their numerical observations. Explicit functional
shape files supply completion budgets without inventing a numerical reference.
"""
import http.client
import json
import socket
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from eval.boundary import parse_stream
from eval.gates import Oracle
from eval.result import save

REFERENCE = Path(__file__).resolve().parents[1] / 'eval/bench/corpora/qwen3-0.6b-smoke-reference.json'


def first_divergence(expected, actual):
    """Where two token lists first differ, and how long the shared prefix is.

    Recorded, not compared: it says how far a run agrees with the reference,
    which is what a reader needs when the count of mismatches is not zero."""
    for at,(want,got) in enumerate(zip(expected or [], actual or [])):
        if want != got:
            return dict(index=at, expected=want, actual=got, shared_prefix=at)
    short = min(len(expected or []), len(actual or []))
    return dict(index=None, expected=None, actual=None, shared_prefix=short)


def output_tokens(case):
    """A functional budget or the unchanged original reference output length."""
    return case['output_tokens'] if 'output_tokens' in case else len(case['output_ids'])


def inputs(case_id=None, reference=None, catalog=(), requests=None, request_file=None):
    functional = request_file is not None
    if functional:
        request_file=Path(request_file).resolve()
        specification=json.loads(request_file.read_text())
        available=specification['requests'];model=specification['model']
        provenance=specification.get('provenance',{})
        reference=None
    else:
        reference=Path(reference or REFERENCE).resolve()
        oracle=Oracle(reference);available=oracle.cases
        model=oracle.provenance.get('model');provenance=oracle.provenance
    selected=[case_id] if isinstance(case_id,str) else case_id
    selected=selected or ([row['case_id'] for row in available] if functional else [available[0]['case_id']])
    cases=[]
    for identity in selected:
        case=next((row for row in available if row['case_id']==identity),None)
        if case is None:raise ValueError('Unknown request case: '+str(identity))
        cases.append(case)
    count=len(cases) if requests is None else requests
    if type(count)is not int or count<1:raise ValueError('A request cohort needs a positive client count')
    matches=[row for row in catalog if row.get('catalog',{}).get('name')==model]
    if len(matches)!=1 or matches[0].get('comparison')!='literal bytes equal to boot tokenizer':
        raise ValueError('Request model needs one actually admitted Native text/catalogue binding')
    key=matches[0]['catalog']['key']
    if type(key)is not int or key<=0:raise ValueError('Invalid admitted Image identity')
    cohort=[cases[i%len(cases)] for i in range(count)]
    result = dict(reference=str(reference) if reference is not None else None,
                request_file=str(request_file) if functional else None,provenance=provenance,
                case=cohort[0],cases=cohort,request_count=count,model=model,image_key=key,
                boundary=('Functional input shapes through the same HTTP/owner/parser; output lengths '
                          'are observed, no qualified numerical reference or performance claim' if functional else
                          'Original cases through independent HTTP connections on the same owner; '
                          'all requested streams complete for functional evidence; per-request reference '
                          'differences and actual dispatched shapes are report-only, no performance claim'))

    if functional and specification.get('spill_prefix') is True:
        result['spill_prefix']=True
    if functional and 'pressure_copies' in specification:
        copies=specification['pressure_copies'];device=specification.get('pressure_source_device')
        if type(copies)is not int or copies<1 or type(device)is not int or device<1:
            raise ValueError('Pressure copies need a positive count and an actual Image device')
        result.update(pressure_copies=copies,pressure_source_device=device)
    if functional and specification.get('cache_peers'):
        result['cache_peers']=[inputs(request_file=request_file.parent/peer,catalog=catalog)
            for peer in specification['cache_peers']]
    if functional and specification.get('cache_volume'):
        volume=Path(specification['cache_volume'])
        if not volume.is_absolute():volume=request_file.parent/volume
        volume=volume.resolve()
        result['cache_volume']=dict(path=str(volume),bytes=volume.stat().st_size)
    return result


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
        if head.startswith('t='):line = body
        if not line.startswith('ROLE_NATIVE_ROUNDS work_data_ready instance=') or not line.endswith('; model_execution_pending'):
            continue
        words=dict(word.split('=',1) for word in line.split() if '=' in word)
        try:instance=int(words['instance'],16);image=int(words['image'],16)
        except (KeyError,ValueError):continue
        if image==config['image_key'] and instance>0:
            found=dict(instance=instance,image_key=image,line=line)
    return found


def _stream_observation(result, raw, case, reference):
    """Record any received prefix, including a stream interrupted by timeout."""
    output, text, counts, available = parse_stream(raw.splitlines(), 1, output_tokens(case), 'sglang')
    result.update(output_ids=output[0], output_text=text[0], completion_tokens=counts[0])
    if reference is None:
        result['comparison']=None
        result['comparison_boundary']='No qualified reference for these functional input shapes'
    else:
        result['comparison'] = Oracle(reference).check(
            case['output_ids'], case['output_text'], output[0], text[0])
        result['comparison']['first_divergence'] = first_divergence(case['output_ids'], output[0])
    return available and counts[0] == output_tokens(case)



def _request(vm, job, config, deadline, *, serial_job=None, barrier=None, progress=None):
    """Retain the request, raw SSE and a qualified comparison when supplied."""
    serial_job = serial_job or job
    case = config['case']
    payload = dict(model=config['model'], input_ids=case['input_ids'], stream=True,
                   sampling_params=dict(temperature=0, max_new_tokens=output_tokens(case),
                                        ignore_eos=True, stream_interval=1))
    save(job/'native-request-inputs.json', config)
    save(job/'native-request-body.json', payload)
    result = dict(pass_=False, boundary=config['boundary'], reference=config['reference'],
                  case_id=case['case_id'], request_submitted=False, complete=False)
    connection = None
    owner_progress = progress
    owns_progress = False
    raw = bytearray()
    events = []
    deadline_timer = None
    expired = threading.Event()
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
        if barrier is not None:
            barrier.wait(timeout=max(.001, deadline-time.monotonic()))
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Original request deadline before POST')
        # Socket timeouts bound individual reads, so arriving SSE bytes can
        # extend them past the original overall deadline. Retain this exact
        # connected socket even if getresponse transfers it to the response.
        connected_socket = getattr(connection, 'sock', None)
        def expire():
            expired.set()
            if connected_socket is not None:
                try:
                    connected_socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        deadline_timer = threading.Timer(remaining, expire)
        deadline_timer.daemon = True
        deadline_timer.start()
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
        if config.get('observe_owner') and owner_progress is None:
            try:
                from tests.owner_progress import OwnerProgress
                owner_progress = OwnerProgress(vm, serial_job).start()
                owns_progress = True
                result['owner_progress'] = str(owner_progress.path)
            except Exception as error:
                result['owner_progress_error'] = repr(error)
        # A host time for every SSE line as it arrives, and for the guest's
        # own start: raw data, no timing claim (the guest's clock and this
        # one are different clocks, and the numbers are kept so a reader can
        # see order and gaps without trusting either).
        opened = time.monotonic_ns()
        with (job/'native-request.sse').open('wb') as evidence:
            while True:
                line = response.readline()
                if not line:
                    if expired.is_set():
                        raise TimeoutError('Original request deadline during HTTP response')
                    break
                if owner_progress is not None and line.startswith(b'data: '):
                    owner_progress.event()
                evidence.write(line); evidence.flush(); raw.extend(line)
                arrived = time.monotonic_ns()
                # A position in the SAME raw serial stream relates this
                # token to another Image's activation records. Missing serial
                # evidence changes no request/comparison/pass outcome.
                try:
                    serial_bytes = (serial_job/'guest/eval-boot.log').stat().st_size
                except OSError:
                    serial_bytes = None
                events.append(dict(host_ns=arrived - opened, received_monotonic_ns=arrived,
                                   bytes=len(line), serial_bytes=serial_bytes,
                                   kind='event' if line.startswith(b'data: ') else 'other'))
                if expired.is_set():
                    raise TimeoutError('Original request deadline during HTTP response')
                if len(raw)>16<<20:
                    raise ValueError('Response exceeds the retained functional request budget')
        result['sse_events'] = events
        result['boot_log_mtime'] = boot_log_mtime(serial_job)
        result['complete'] = _stream_observation(result, raw, case, config['reference'])
        # Reference observations never decide functional completion.
        result['pass_'] = bool(response.status==200 and result['complete'])
    except BaseException as error:
        if expired.is_set():
            result['deadline_transport_error'] = repr(error)
            error = TimeoutError('Original request deadline during HTTP response')
        result['error'] = repr(error)
        if raw:
            try:
                # Keep the received prefix but retain the original failure and
                # incomplete state; receiving data does not finish a stream.
                _stream_observation(result, raw, case, config['reference'])
            except Exception as observation_error:
                result['stream_observation_error'] = repr(observation_error)
        if barrier is not None and not result['request_submitted']:
            barrier.abort()
    finally:
        if deadline_timer is not None:
            deadline_timer.cancel()
        result['sse_events'] = events
        if owns_progress:
            try:
                owner_progress.close()
            except Exception as error:
                result['owner_progress_error'] = repr(error)
        if connection is not None:
            connection.close()
        result['serial_tail'] = (serial_job/'guest/eval-boot.log').read_text(errors='replace')[-12000:]
        save(job/'native-request.json', result)
    return result


def run(vm, job, config, deadline):
    """One request or one connected cohort through the SAME client/parser.

    Connecting precedes the common POST barrier. Each logical POST is sent at
    most once; an uncertain client does not retry or hide the other streams.
    Client count is not a GPU batch-size assertion. Original cases may have
    unequal prompts/output lengths; the runtime owns chunking and row plans.
    """
    count = config.get('request_count', 1)
    if count == 1:
        return _request(vm, job, config, deadline)
    save(job/'native-request-inputs.json', config)
    cases = config['cases']
    barrier = threading.Barrier(count)
    progress = None
    observation_error = None
    if config.get('observe_owner'):
        try:
            from tests.owner_progress import OwnerProgress
            progress = OwnerProgress(vm, job).start()
        except Exception as error:
            observation_error = repr(error)
    def client(index):
        directory = job/'native-requests'/('request-%04d' % index)
        directory.mkdir(parents=True)
        selected = dict(config, case=cases[index], cases=[cases[index]], request_count=1,
                        cohort_index=index, cohort_size=count, observe_owner=False)
        return _request(vm, directory, selected, deadline,
                        serial_job=job, barrier=barrier, progress=progress)
    try:
        with ThreadPoolExecutor(max_workers=count) as clients:
            futures = []
            launch_error = None
            for index in range(count):
                try:
                    futures.append(clients.submit(client, index))
                except Exception as error:
                    launch_error = repr(error)
                    # The missing participants can never reach this barrier.
                    # Release connected clients now and keep their receipts.
                    barrier.abort()
                    break
            results = [future.result() for future in futures]
            for index in range(len(futures), count):
                directory = job/'native-requests'/('request-%04d' % index)
                directory.mkdir(parents=True)
                row = dict(pass_=False, complete=False, request_submitted=False,
                           case_id=cases[index]['case_id'], error=launch_error,
                           client_started=False, boundary=config['boundary'],
                           reference=config['reference'])
                save(directory/'native-request.json', row)
                results.append(row)
    finally:
        if progress is not None:
            try:
                progress.close()
            except Exception as error:
                observation_error = repr(error)
    result = dict(pass_=all(row['pass_'] for row in results),
                  complete=all(row['complete'] for row in results),
                  status=200 if all(row.get('status') == 200 for row in results) else None,
                  request_submitted=any(row['request_submitted'] for row in results),
                  boundary=config['boundary'], reference=config['reference'],
                  request_count=count, requests=results,
                  submitted_requests=sum(row['request_submitted'] for row in results),
                  completed_requests=sum(row['complete'] for row in results),
                  completion_tokens=sum(row.get('completion_tokens',0) for row in results),
                  comparisons=[dict(case_id=row['case_id'], available=row.get('comparison') is not None, **(row.get('comparison') or {})) for row in results],
                  serial_tail=(job/'guest/eval-boot.log').read_text(errors='replace')[-12000:])
    if observation_error is not None:
        result['owner_progress_error'] = observation_error
    save(job/'native-request.json', result)
    return result
