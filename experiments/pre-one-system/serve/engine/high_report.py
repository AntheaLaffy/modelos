"""Summarize high-concurrency runs without mixing decode-only and HTTP rates."""
import argparse
import collections
import json
import statistics
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('runs',nargs='+',type=Path)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
report={}
for run in a.runs:
    record={}
    path=run/'result.json'
    if path.exists():
        value=json.loads(path.read_text())
        record.update(qualified=value['qualified'],checked_tokens=value.get('checked_tokens'),
            matched_tokens=value.get('matched_tokens'),informational_only=value.get('informational_only',False),
            rates=[{'batch':r['batch'],'output_tok_s':r['tok_s']}for r in value['rates']])
    path=run/'matched-traffic/closed-summary.json'
    if path.exists():
        groups=collections.defaultdict(list)
        for r in json.loads(path.read_text()):
            if r['repeat']:groups[(r['protocol'],r['batch'])].append(r)
        record['matched_protocols']=[]
        for (protocol,batch),rows in groups.items():
            assert len(rows)==3
            rate=[r['metrics']['overall_throughput']/2 if protocol=='native-batch'
                  else r['output_throughput']for r in rows]
            record['matched_protocols'].append({'protocol':protocol,'batch':batch,
                'full_http_tok_s':statistics.median(rate),
                'server_cpu_seconds':statistics.median(r['server_cpu_seconds']for r in rows),
                'client_cpu_seconds':statistics.median(r['client_cpu_seconds']for r in rows)})
    path=run/'arrivals/summary.json'
    if path.exists():
        groups=collections.defaultdict(list)
        for r in json.loads(path.read_text()):groups[r['nominal_requests_per_second']].append(r)
        record['arrivals']=[]
        for rate,rows in groups.items():
            if len(rows)!=3:continue
            row={'nominal_rps':rate,'repeats':3}
            for field in ['goodput_lower_bound_tokens_per_second','goodput_upper_bound_tokens_per_second',
                    'ttft_p99_seconds','itl_p99_seconds','client_dispatch_delay_p99_seconds',
                    'realized_requests_per_second','response_drain_seconds']:
                row[field]=statistics.median(r[field]for r in rows)
            row.update(errors=sum(r['errors']for r in rows),
                unobservable_requests=sum(r['slo_unobservable_requests']for r in rows),
                slo_pass_fraction=statistics.median(r['slo_passing_requests']/r['requests']for r in rows))
            record['arrivals'].append(row)
    report[run.name]=record
a.out.write_text(json.dumps(report,indent=2)+'\n')
for name,r in report.items():
    print(name,r.get('rates',[]))
    for row in r.get('arrivals',[]):
        print('SLO',row['nominal_rps'],round(row['goodput_lower_bound_tokens_per_second'],2),
              round(row['goodput_upper_bound_tokens_per_second'],2),
              round(row['ttft_p99_seconds']*1000,3),round(row['itl_p99_seconds']*1000,3),
              round(row['slo_pass_fraction']*100,2),row['errors'],row['unobservable_requests'])
