"""Identical-cubin, identical-protocol batch OS comparison after token gates."""
import argparse,hashlib,json,re,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--linux',default='dps-batch-matched-linux');p.add_argument('--native',default='l1-parallel-batch-contract-native');p.add_argument('--record',default='dps-batch-qualified-native-record');p.add_argument('--build',default='batch-native-qualified');p.add_argument('--kernel',default='/workspaces/megakernel/batch/native');p.add_argument('--out',default='short-os-pair.json');a=p.parse_args()
repo=Path(__file__).resolve().parents[2];public=repo/'docs/megakernel';root=public/'batching';build=Path('/workspaces/megakernel/batch')/a.build;kernel=Path(a.kernel)
sha=lambda f:hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
def result(n):
 d=json.loads((root/n/'result.json').read_text());assert d['qualified'] and d['rate_eligible']
 return d
linux,native,record=map(result,(a.linux,a.native,a.record))
assert linux['config']['cubin_sha256']==native['config']['cubin_sha256']==record['config']['cubin_sha256']==sha(build/'parallel.cubin')
for key in ('policy','max_batch','shapes','pool_pages','scratch_bytes','model','source_sha256'):
 assert linux['host_config'][key]==native['host_config'][key]==record['host_config'][key],key
lm=json.loads((public/(a.linux+'-result.json')).read_text());nm=json.loads((public/(a.native+'-result.json')).read_text());rm=json.loads((public/(a.record+'-result.json')).read_text())
assert not lm['recording'] and rm['recording'] and nm['pass'] and nm['parallel_pass']
assert '-initrd'not in nm['command'] and '-drive'not in nm['command'] and '-drive'not in lm['command']
vfio=lambda m:sorted(x for x in m['command']if x.startswith('vfio-pci,'))
assert vfio(lm)==vfio(nm) and all('rombar=0'in x for x in vfio(nm))
assert nm['image_sha256']==sha(kernel/'arch/x86/boot/bzImage')
text=(public/(a.native+'.log')).read_text()
assert 'L1_RM_CONTEXT cpl=0 mm=none'in text and 'L1_BATCH_CONTEXT cpl=0 mm=none'in text
assert 'no_libcuda=1'in text
scratch=linux['host_config']['scratch_bytes']
assert re.search(r'L1_REPLAY_MEMORY class=0x40 bytes='+str(scratch)+r' gpu=0x60000000',text)
assert 'command_memory=vram'in text
for filename,digest in linux['host_config']['source_sha256'].items():
 if filename=='reference.c':continue
 assert sha(kernel/'init/modelos_l1'/filename)==digest,filename
audit=json.loads((kernel/'entry-audit.json').read_text())
assert not audit['remaining_user_entry_symbols'] and not audit['cpu_syscall_return_instructions']
assert all(v=='0x0'for v in audit['default_user_gdt'].values())
lc={(r['batch'],r['shape']):r for r in linux['cells']};nc={(r['batch'],r['shape']):r for r in native['cells']};assert lc.keys()==nc.keys()
cells=[]
for key in sorted(lc):
 l,n=lc[key],nc[key];ratio=n['median_output_tokens_per_second']/l['median_output_tokens_per_second']
 cells.append(dict(batch=key[0],shape=key[1],linux_output_tokens_per_second=l['median_output_tokens_per_second'],modelos_output_tokens_per_second=n['median_output_tokens_per_second'],modelos_over_linux=ratio,observed_percent_difference=100*(ratio-1),linux_request_ns=l['request_ns_median'],native_request_ns=n['request_ns_median'],linux_gpu_ns=l['gpu_ns_median'],native_gpu_ns=n['gpu_ns_median']))
out=dict(pass_=True,cubin_sha256=sha(build/'parallel.cubin'),native_image_sha256=nm['image_sha256'],native_entry_audit=audit,linux=linux['name'],native=native['name'],record=record['name'],token_comparisons_per_os=linux['token_comparisons'],cells=cells,config=linux['config'],host_config=linux['host_config'],scope='Warm GPU request: admission/page allocation + prefill + generated-ID delivery + page reclamation; 4 vCPU/24 GiB, BIOS, ROM disabled, same FP16 cubin. No TCP, tokenization, model loading or boot in rates.',attribution='Observed matched-engine OS delta, not causal: sequential boots and unlocked clocks. The separate TMA/emulated-copy gap is an engine compatibility-path cost on Linux too. Signed CPU/GPU residuals use different clocks and are not pure OS time.')
out['pass']=out.pop('pass_');out['token_comparisons_each']={r['name']:r['token_comparisons']for r in (linux,native,record)};out['native_artifact_directory']=str(kernel)
(root/a.out).write_text(json.dumps(out,indent=2)+'\n');print('BATCH_OS_PAIR',[(r['batch'],r['shape'],round(r['linux_output_tokens_per_second'],3),round(r['modelos_output_tokens_per_second'],3),round(r['observed_percent_difference'],3))for r in cells])
