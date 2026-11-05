"""Archive exact linked artifacts and counters for a tested native variant."""
import argparse,hashlib,json,re,shutil,subprocess
from pathlib import Path
from artifacts import store
parser=argparse.ArgumentParser();parser.add_argument('variant');parser.add_argument('--gate',choices=('replay','dps'),default='replay');parser.add_argument('--expect-failure',action='store_true');parser.add_argument('--base',default='/workspaces/l2/native');parser.add_argument('--failure-marker',default='L2_DIRECT_COMPUTE');a=parser.parse_args()
assert re.fullmatch('[a-z0-9-]+',a.variant)
base=Path(a.base);b=base/'build';root=Path('/workspaces/traces/l2/native')
r=json.loads((root/f'l1-{a.gate}-{a.variant}-result.json').read_text());assert not r['needs_host_reboot']
assert hashlib.sha256((b/'arch/x86/boot/bzImage').read_bytes()).hexdigest()==r['image_sha256'], 'build changed since the guest ran'
log=(root/f'l1-{a.gate}-{a.variant}.log').read_text()
admitted=bool(r['pass'] and 'L1_RM_FREE status=0x00000000' in log and 'L1_RM_PROBE_FAIL' not in log and 'L1_REPLAY_RETAIN' not in log and 'L2_WATCHDOG_TIMEOUT' not in log and 'L2_CPU_HANDLER_UNSUPPORTED' not in log and 'L2_FIFO_REPLAY_REJECT' not in log and 'L2_BIF_REPLAY_REJECT' not in log and 'L2_QUEUE_REJECT' not in log)
bar2=re.search(r'L2_BAR2_DIRECT calls=(\d+) entry=0x[0-9a-f]+ shift=\d+ status=(0x[0-9a-f]+)',log)
if bar2 and int(bar2[1]):admitted=admitted and int(bar2[1])==1 and int(bar2[2],16)==0
assert (not admitted) if a.expect_failure else admitted
if a.expect_failure:assert a.failure_marker in log and ('L1_RM_PROBE_FAIL' in log or 'L1_REPLAY_RETAIN' in log or 'Oops: Oops:' in log), 'no evidence that the proposed removal was exercised'
else:assert 'L2_NATIVE_COUNTS' in log and 'L1_RM_FREE status=0x00000000' in log
out=root/a.variant;out.mkdir(exist_ok=True)
artifacts={};storage={}
for name,p in [('vmlinux',b/'vmlinux'),('bzImage',b/'arch/x86/boot/bzImage'),('nvidia-core.o',base/'nvidia/kernel-open/nvidia/nv-kernel.o_binary')]:
 storage[name]=store(p,out/name,hashlib.sha256(p.read_bytes()).hexdigest(),name in ('vmlinux','nvidia-core.o'))
 artifacts[name]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
 'sections':subprocess.check_output(['size','-A',str(p)],text=True)}
counts=re.search(r'L2_NATIVE_COUNTS sends=(\d+) replies=(\d+) reads=(\d+) writes=(\d+) overflow=(\d+)',log)
assert a.expect_failure or (counts and counts[5]=='0'), 'native counter overflow: this run cannot qualify the register inventory'
core=base/'nvidia/src/nvidia/_out/Linux_x86_64'
objects=sorted(str(p.relative_to(core)) for p in core.rglob('*.o') if p.name!='nv-kernel.o')
shutil.copyfile(root/f'l1-{a.gate}-{a.variant}.log',out/'boot.log')
summary=dict(variant=a.variant,expected_failure=a.expect_failure,admission_pass=admitted,artifacts=artifacts,guest=r,core_compilation_objects=objects,
 counters=[line.split('] ',1)[-1] for line in log.splitlines() if 'L2_NATIVE_' in line],
 rm_calls=[line.split('] ',1)[-1] for line in log.splitlines() if 'L1_REPLAY_CALL' in line or 'L1_RM_CALL' in line])
(out/'storage.json').write_text(json.dumps(storage,indent=2)+'\n')
(out/'measurement.json').write_text(json.dumps(summary,indent=2)+'\n')
print('ARCHIVED',a.variant,[(n,v['bytes']) for n,v in artifacts.items()])
