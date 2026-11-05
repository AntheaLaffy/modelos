#!/usr/bin/env python3
"""Audit immutable samples; distinguish positive continuation from controls."""
import hashlib,json,re,statistics,sys
from pathlib import Path
base=Path(sys.argv[1]);gold=json.loads((Path(__file__).resolve().parents[2]/'docs/minimal-serve/reference.json').read_text())['cases'][0]
rows=[]
for p in sorted(base.glob('*/result.json')):
 r=json.loads(p.read_text());t=(p.parent/'boot.log').read_text(errors='replace')
 q=re.findall(r'KEXEC_LIVE_QUARANTINE bytes=(\d+) scratch=(\d+)',t)
 source=re.findall(r'KEXEC_LIVE_SOURCE_PROBE status=(\d+) command=(\d+) ack=(\d+) token=(\d+) expected=(\d+) error=(\d+)',t)
 before=re.findall(r'KEXEC_LIVE_PREJUMP_PROBE status=(\d+) command=(\d+) ack=(\d+) token=(\d+) expected=(\d+) error=(\d+)',t)
 source_tokens=[tuple(map(int,m))for m in re.findall(r'KEXEC_LIVE_SOURCE_TOKEN index=(\d+) token=(\d+) expected=(\d+)',t)]
 expected=[(i,gold['output_ids'][i],gold['output_ids'][i])for i in range(8)]
 rows.append(dict(name=p.parent.name,mode=r['mode'],pass_=r['pass'],control_pass=r.get('control_pass',False),ram_validated=r['ram_validated'],gpu_continued=r['gpu_continued'],source_tokens_match=source_tokens==expected,observed=r['observed'],target_sha256=r['target_sha256'],initrd_sha256=r['initrd_sha256'],quarantine_bytes=int(q[-1][0])if q else None,scratch_bytes=int(q[-1][1])if q else None,source_probe=[int(x)for x in source[-1]]if source else None,prejump_probe=[int(x)for x in before[-1]]if before else None,pci_master_kept='KEXEC_LIVE_KEEP_MASTER'in t,timeout='KEXEC_LIVE_TIMEOUT'in t,kexec_first_token_seconds=r.get('kexec_first_token_seconds'),pause_first_token_seconds=r.get('pause_first_token_seconds'),cpl0='MODELOS_PRIVILEGE cpl=0'in t,mm_none='pid1_mm=none'in t,after_vendor=r['after_vendor'],qemu_exit=r['qemu_exit'],normalized_log_sha256=hashlib.sha256(t.encode()).hexdigest()))
positive=[r for r in rows if r['mode']=='continuous']
controls={r['name']:r for r in rows}
checks={'three_independent_continuations':len(positive)==3 and all(r['pass_']and r['source_tokens_match']and r['gpu_continued']for r in positive),'same_final_inputs':len({(r['target_sha256'],r['initrd_sha256'])for r in positive+[r for r in rows if r['mode']in ('gap','teardown')]})==1,'positive_source_and_prejump_acks':all(r['source_probe']==[1,34,34,16566,16566,0]and r['prejump_probe']==[1,35,35,16566,16566,0]for r in positive),'cpl0_no_user_mm':all(r['cpl0']and r['mm_none']for r in positive),'all_guests_exited_vendor_ok':all(r['after_vendor']=='0x10de'and r['qemu_exit']==0 for r in rows),'cpu_canaries_and_corrupt_reject':controls.get('cpu-final',{}).get('pass_',False)and controls.get('cpu-corrupt-final',{}).get('control_pass',False)}
for name in ['gap-control','teardown-control']:
 r=controls.get(name,{})
 checks[name]=bool(r.get('source_probe')==[1,34,34,16566,16566,0]and r.get('prejump_probe',[None])[0]==2 and r.get('timeout')and not r.get('gpu_continued')and r.get('ram_validated'))
summary={'role':'C2 live data-plane continuity mechanism; not complete RM adoption or C1 best-OS comparison','samples':rows,'checks':checks,'validation_pass':all(checks.values())}
for key in ['kexec_first_token_seconds','pause_first_token_seconds']:
 vals=[r[key]for r in positive if r[key]is not None]
 if vals:summary[key]={'median':statistics.median(vals),'min':min(vals),'max':max(vals),'n':len(vals),'resolution_seconds':.1}
print(json.dumps(summary,indent=2))
raise SystemExit(0 if summary['validation_pass']else 1)
