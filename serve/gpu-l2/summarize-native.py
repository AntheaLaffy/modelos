"""Small review capsule from archived native artifacts; raw evidence stays on PVC."""
import argparse,hashlib,json,re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('variant');p.add_argument('--driver',required=True);p.add_argument('--kernel',default='6a108415b0178979ecf77b337cbe02581a78d65b');a=p.parse_args()
assert re.fullmatch('[a-z0-9-]+',a.variant) and re.fullmatch('[0-9a-f]{40}',a.driver)
root=Path('/workspaces/traces/l2/native')/a.variant
m=json.loads((root/'measurement.json').read_text());art={}
for name,x in m['artifacts'].items():
 sizes={}
 for line in x['sections'].splitlines():
  fields=line.split()
  if len(fields)==3 and fields[0].startswith('.'):sizes[fields[0]]=int(fields[1])
 art[name]={'bytes':x['bytes'],'sha256':x['sha256'],'sections':{prefix:sum(v for n,v in sizes.items() if n==prefix or n.startswith(prefix+'.')) for prefix in ('.text','.rodata','.data','.bss')}}
classes=[]
for line in m['counters']:
 match=re.fullmatch(r'L2_NATIVE_CLASS id=(0x[0-9a-f]+) cpu_created=(\d+) alloc_rpc=(\d+) gpu_ok=(\d+) gpu_failed=(\d+)(?: info_lookups=(\d+))?(?: info_misses=(\d+))?',line)
 if match:classes.append(dict(id=match[1],**dict(zip(('cpu_created','alloc_rpc','gpu_ok','gpu_failed'),map(int,match.groups()[1:5]))),info_lookups=int(match[6] or 0),info_misses=int(match[7] or 0)))
regs=sorted(line.split()[1] for line in m['counters'] if line.startswith('L2_NATIVE_REG '))
log=(root/'boot.log').read_text();counts=re.search(r'L2_NATIVE_COUNTS sends=(\d+) replies=(\d+) reads=(\d+) writes=(\d+) overflow=(\d+)',log)
assert (counts and counts[5]=='0') or m.get('expected_failure')
d=dict(variant=a.variant,driver_commit=a.driver,kernel_commit=a.kernel,passed=m.get('admission_pass',m['guest']['pass']),raw_runner_pass=m['guest']['pass'],
 artifacts=art,host_after=m['guest']['after'],counts=dict(zip(('sends','replies','reads','writes','overflow'),map(int,counts.groups()))) if counts else None,
 rpc_counts=[x for x in m['counters'] if x.startswith('L2_NATIVE_RPC ')],control_counts=[dict(zip(('cmd','sends','replies','failed','params_min','params_max'),[int(x[0],16)]+list(map(int,x[1:])))) for x in re.findall(r'L2_NATIVE_CTRL cmd=(0x[0-9a-f]+) sends=(\d+) replies=(\d+) failed=(\d+) params_min=(\d+) params_max=(\d+)',log)],method_lookups=[dict(class_id=int(x[0],16),cmd=int(x[1],16),hits=int(x[2]),misses=int(x[3])) for x in re.findall(r'L2_NATIVE_METHOD class=(0x[0-9a-f]+) cmd=(0x[0-9a-f]+) hits=(\d+) misses=(\d+)',log)],launch_phases=[dict(zip(('sends','replies','rm_reads','rm_writes'),map(int,x))) for x in re.findall(r'L2_LAUNCH_DELTA sends=(\d+) replies=(\d+) rm_reads=(\d+) rm_writes=(\d+)',log)],resource_classes=classes,
 cpu_created=sum(c['cpu_created'] for c in classes),cpu_classes=sum(c['cpu_created']>0 for c in classes),
 gpu_alloc_ok=sum(c['gpu_ok'] for c in classes),gpu_alloc_failed=sum(c['gpu_failed'] for c in classes),
 lookup_classes=sum(c['info_lookups']>0 for c in classes),catalog_entries=[int(x) for x in re.findall(r'L2_RESOURCE_CATALOG entries=(\d+)',log)],register_offsets=len(regs),register_set_sha256=hashlib.sha256('\n'.join(regs).encode()).hexdigest(),
 core_compilation_products=len(m['core_compilation_objects']),boot_sha256=hashlib.sha256((root/'boot.log').read_bytes()).hexdigest(),
 witnesses=[x.split('] ',1)[-1] for x in log.splitlines() if any(k in x for k in ('L2_QUEUE','L2_BAR2','L2_BIF','L2_FIRMWARE','L2_SM','L2_FLUSH','L2_LAUNCH','L2_GOLDEN','L2_WATCHDOG','L2_CONTEXT','L2_DIRECT','L1_RM_FREE','L1_RM_PROBE_FAIL','L1_RM_PROBE_PASS','L1_REPLAY_PERSISTENT','L1_REPLAY_REQUEST','MODELOS_PRIVILEGE','pid1_mm=none'))])
gmc=re.search(r'L2_NATIVE_GMC sends=(\d+) replies=(\d+)',log)
d['gmc_counts']=dict(sends=int(gmc[1]),replies=int(gmc[2])) if gmc else None
d['unsupported_handlers']=[x for x in log.splitlines() if 'L2_CPU_HANDLER_UNSUPPORTED' in x]
assert not d['passed'] or not d['unsupported_handlers'], 'unsupported CPU handler masked by fallback'
d['firmware_used']=[dict(name=x[0],bytes=int(x[1])) for x in re.findall(r'L2_FIRMWARE_USED name=(\S+) bytes=(\d+)',log)]
d['method_executions']=[dict(site=int(x[0]),class_id=int(x[1],16),cmd=int(x[2],16),calls=int(x[3])) for x in re.findall(r'L2_NATIVE_EXEC site=(\d+) class=(0x[0-9a-f]+) cmd=(0x[0-9a-f]+) calls=(\d+)',log)]
h=re.search(r'L2_NATIVE_EXEC_CENSUS enabled=1 sites=(\d+) dispatches=(\d+)',log)
d['execution_census']=dict(sites=int(h[1]),dispatches=int(h[2])) if h else None
if h:assert int(h[1])==3 and sum(x['calls'] for x in d['method_executions'])==int(h[2]),'incomplete execution census'
if not classes:
 for field in ('cpu_created','cpu_classes','gpu_alloc_ok','gpu_alloc_failed','lookup_classes'):d[field]=None
if not counts:
 for field in ('cpu_created','cpu_classes','gpu_alloc_ok','gpu_alloc_failed','register_offsets','register_set_sha256','lookup_classes'):d[field]=None
if (root/'context.json').exists():d['context']=json.loads((root/'context.json').read_text())
(root/'summary.json').write_text(json.dumps(d,indent=2)+'\n')
print(root/'summary.json');print('PASS',d['passed'],'CPU',d['cpu_created'],'classes',d['cpu_classes'],'GPU',d['gpu_alloc_ok'],d['gpu_alloc_failed'],'registers',d['register_offsets'])
