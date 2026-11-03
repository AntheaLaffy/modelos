#!/usr/bin/env python3
"""Account the unchanged current L1 image using its existing per-domain counters."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import math

p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args()
m=json.loads((a.run/'manifest.json').read_text());data=json.loads((a.run/'native-counters.json').read_text())
accounts={r['id']:r for r in data['accounts']};rows=[]
for cohort in json.loads((a.run/'native-metrics.json').read_text()):
    requests=[]
    for r in cohort['requests']:
        if r['error']:continue
        c=accounts[r['id']];wall=(r['done']-r['sent'])*1e9
        assert c['steps']==(cohort['prompt_tokens']+15)//16+cohort['requested_output_tokens']-1
        assert c['output']==r['output_tokens'] and c['canaries']==32
        parts={'gpu_body':c['gpu_ns'],'cpu_submission':c['submit_ns'],
            'submission_mutex_wait':c['submit_queue_wait_ns'],
            'completion_and_loop_remainder':c['compute_ns']-c['gpu_ns']-c['submit_ns']-c['submit_queue_wait_ns'],
            'scheduler_ready_wait':c['scheduler_wait_ns'],'token_send_calls':c['send_ns'],'descriptor_allocation':c['alloc_ns'],
            'unattributed_boundary':wall-c['compute_ns']-c['scheduler_wait_ns']-c['send_ns']-c['alloc_ns']}
        assert abs(sum(parts.values())-wall)<1
        requests.append({'id':r['id'],'client_wall_ns':wall,'phase_ns':parts,'counter':c,
            'counter_partition_nonnegative':all(v>=0 for v in parts.values()),
            'gpu_body_per_graph_step_ns':c['gpu_ns']/c['steps'],
            'client_connection_seconds':r.get('client_connection_seconds'),
            'client_request_send_seconds':r.get('client_request_send_seconds')})
    gpu=sum(r['phase_ns']['gpu_body'] for r in requests);wall=cohort['elapsed_seconds']*1e9
    connections=sorted(r['client_connection_seconds'] for r in cohort['requests'] if r.get('client_connection_seconds') is not None)
    rows.append({'serving_measurement_status':'one real cohort; tail uncertainty stated' if requests else 'all rejected; no serving throughput measurement',
        'client_connection_p50_seconds':connections[math.ceil(.5*len(connections))-1] if connections else None,
        'client_connection_p99_seconds':connections[math.ceil(.99*len(connections))-1] if connections else None,
        'client_connection_observations':len(connections),
        'shape':[cohort['prompt_tokens'],cohort['requested_output_tokens']],'batch':cohort['batch'],
        'completed':len(requests),'errors':cohort['errors'],'cohort_wall_ns':cohort['elapsed_seconds']*1e9,
        'serialized_gpu_body_sum_ns':gpu,'gpu_fraction_of_cohort':gpu/wall,
        'gpu_reduction_needed_for_1_3x_at_fixed_other_cohort_time':(1-1/1.3)*wall/gpu if gpu else None,
        'all_non_gpu_cohort_time_deletion_ceiling':wall/gpu if gpu else None,
        'request_mean_phase_ns':{k:statistics.mean(r['phase_ns'][k] for r in requests) for k in requests[0]['phase_ns']} if requests else {},
        'request_mean_wall_ns':statistics.mean(r['client_wall_ns'] for r in requests) if requests else None,
        'requests':requests})
copies=[]
for line in (a.run/'console.log').read_text().splitlines():
    if 'L1_MODEL_COPY ' in line:copies.append(dict(re.findall(r'(\w+)=([^\s]+)',line.split('L1_MODEL_COPY ',1)[1])))
receipt={'machine':m['machine'],'date_utc':m['date_utc'],'image_sha256':m['image_sha256'],
    'analysis_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'tools':'Existing L1_TCP_ACCOUNT: GPU globaltimer and kernel ktime; client host monotonic endpoints. No instrumentation or image change.',
    'cohorts':rows,'boot_weight_copy_outside_request_boundary':copies,
    'limits':'Per-domain states are algebraically separated with completion/loop and boundary residuals explicit. Different clock rates can yield small negative residuals; flag them. GPU bodies are serialized by service_lock, so their durations can be summed. GPU body includes VRAM traffic. Completion remainder is not pure OS overhead. Boundary residual includes unmeasured parsing, TCP, admission, arena metadata, final frame and account-lock waiting; it is not pure networking. KV/mapped-control traffic bytes and fault-service duration remain unknown. One cohort per cell does not establish tail distributions.'}
(a.run/'native-decomposition.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
print(json.dumps([{k:v for k,v in r.items() if k!='requests'} for r in rows]))
