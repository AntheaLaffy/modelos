# SPDX-License-Identifier: MIT
"""One unchanged original 0.6B smoke case through the unified boot guest.

This is a functional request/reference check, not a benchmark or another boot
runner. The original HTTP client, stream parser and Oracle own the wire/gate.
"""
import http.client
import json
import time
from pathlib import Path
from eval.boundary import parse_stream
from eval.gates import Oracle
from eval.result import save

REFERENCE = Path(__file__).resolve().parents[1] / 'bench/corpora/qwen3-0.6b-smoke-reference.json'


def inputs(case_id=None):
    oracle = Oracle(REFERENCE)
    case = oracle.cases[0] if case_id is None else next(
        (row for row in oracle.cases if row['case_id'] == case_id), None)
    if case is None:
        raise ValueError('Unknown original smoke case: ' + str(case_id))
    if len(case['input_ids']) != 128 or len(case['output_ids']) != 128:
        raise ValueError('Original smoke case is not 128/128; no witness was submitted')
    return dict(reference=str(REFERENCE), provenance=oracle.provenance, case=case,
                model='Qwen3-0.6B', endpoint='/generate/1',
                boundary='ONE original128/128 request; exact IDs and final text, no performance or broader model claim')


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
    connection = http.client.HTTPConnection(vm.host, 8000, timeout=max(1, deadline-time.monotonic()))
    raw = bytearray()
    try:
        # No retry of a submitted POST: it is one logical Request.
        connection.request('POST', config['endpoint'], json.dumps(payload),
                           headers={'Content-Type':'application/json','Connection':'close'})
        result['request_submitted'] = True
        response = connection.getresponse()
        result['status'] = response.status
        result['headers'] = response.getheaders()
        with (job/'native-request.sse').open('wb') as evidence:
            while True:
                line = response.readline()
                if not line:
                    break
                evidence.write(line); evidence.flush(); raw.extend(line)
                if len(raw)>16<<20:
                    raise ValueError('Response exceeds the retained functional request budget')
        output, text, counts, available = parse_stream(raw.splitlines(), 1, len(case['output_ids']), 'sglang')
        result.update(output_ids=output[0], output_text=text[0], completion_tokens=counts[0],
                      complete=available and counts[0]==len(case['output_ids']))
        result['comparison'] = Oracle(config['reference']).check(
            case['output_ids'], case['output_text'], output[0], text[0])
        result['pass_'] = bool(response.status==200 and result['complete']
                               and result['comparison']['exact_tokens']
                               and result['comparison']['exact_text'])
    except BaseException as error:
        result['error'] = repr(error)
    finally:
        connection.close()
        result['serial_tail'] = (job/'guest/eval-boot.log').read_text(errors='replace')[-12000:]
        save(job/'native-request.json', result)
    return result
