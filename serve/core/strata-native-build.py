#!/usr/bin/env python3
"""Build the existing native RM bootstrap with reference-backed restore."""
import argparse,atexit,fcntl,json,os,shutil,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--build-root',type=Path,default=Path('/workspaces/build/core-strata/native-restore'));p.add_argument('--channels',action='store_true');p.add_argument('--cpu-banks',action='store_true');p.add_argument('--dispatch-cpu',action='store_true');p.add_argument('--dispatch-plan',action='store_true');p.add_argument('--graph-window',action='store_true');p.add_argument('--ple-disk',action='store_true');p.add_argument('--decode-loop',action='store_true');p.add_argument('--full-prompt',action='store_true');p.add_argument('--tcp',action='store_true');p.add_argument('--chunked-prefill',action='store_true');p.add_argument('--high-res-timers',action='store_true');p.add_argument('--end-marker',type=Path);a=p.parse_args();a.full_prompt=a.full_prompt or a.tcp or a.chunked_prefill;a.decode_loop=a.decode_loop or a.full_prompt;a.ple_disk=a.ple_disk or a.decode_loop;a.graph_window=a.graph_window or a.ple_disk;a.channels=a.channels or a.graph_window;a.dispatch_cpu=a.dispatch_cpu or a.dispatch_plan or a.graph_window;a.cpu_banks=a.cpu_banks or a.dispatch_cpu
repo=Path(__file__).resolve().parents[2];state=Path('/workspaces/build/core-strata');root=a.build_root.resolve();assert root.is_relative_to(state)
build_ok=False
if a.end_marker:
 assert a.end_marker.resolve().is_relative_to(state/'jobs') and not a.end_marker.exists()
 def finish_build():
  temporary=a.end_marker.with_suffix('.new');temporary.write_text(json.dumps(dict(returncode=0 if build_ok else 1,build_root=str(root)))+'\n');temporary.replace(a.end_marker)
 atexit.register(finish_build)
assert a.run.resolve().is_relative_to(state/'runs');root.mkdir(exist_ok=True)
plan=json.loads((a.run/'capture/native-plan.json').read_text());raw=Path(plan['raw'])
if a.graph_window:
 image=json.loads((a.run/'capture/image.json').read_text());window=next((w for w in image['windows'] if w['phase']==0 and w['info'][1]==1),image['windows'][0])
 before=next(c for c in image['checkpoints'] if c['label']==window['checkpoint']);coverage={c['mapping']:c for c in before['coverage']}
 for allocation in plan['allocations']:
  assert allocation['mapping'] in coverage and not coverage[allocation['mapping']]['missing']
  allocation['index']=coverage[allocation['mapping']]['index']
assert plan['host_bank_bytes']+raw.stat().st_size+(256<<20)<32768<<20,'restore metadata exceeds the RAM budget before kernel admission'
if a.cpu_banks:
 subprocess.run(['python3',str(repo/'serve/core'/('strata-dispatch-build.py' if a.dispatch_cpu else 'strata-cpu-build.py'))],check=True)
if a.ple_disk:subprocess.run(['python3',str(repo/'serve/core/strata-ple-build.py')],check=True)
with (state/'cpu-build.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if a.cpu_banks:
  subprocess.run(['python3',str(repo/'serve/core/strata-tier-build.py'),'--run',str(a.run),'--out',str(root)],check=True)
  if a.graph_window:subprocess.run(['python3',str(repo/'serve/core/strata-window-build.py'),'--run',str(a.run),'--out',str(root)]+(['--ple-disk'] if a.ple_disk else [])+(['--decode-loop'] if a.decode_loop else [])+(['--full-prompt'] if a.full_prompt else [])+(['--tcp'] if a.tcp else [])+(['--chunked-prefill'] if a.chunked_prefill else []),check=True)
  else:subprocess.run(['python3',str(repo/'serve/core'/('strata-dispatch-prepare.py' if a.dispatch_cpu else 'strata-native-cpu-prepare.py')),'--run',str(a.run),'--out',str(root)]+(['--plan'] if a.dispatch_plan else []),check=True)
 if a.chunked_prefill:
  subprocess.run(['python3',str(repo/'serve/core/strata-window-build.py'),'--run',str(a.run),'--out',str(root),'--template','prefill'],check=True)
  decode=json.loads((root/'window-component.json').read_text());prefill=json.loads((root/'prefill-window-component.json').read_text())
  assert decode['channels']==prefill['channels'] and decode['protocol'][6:25]==prefill['protocol'][6:25],'templates do not share one verifier protocol'
  masks=sorted(set(tuple(m) for m in decode['masks']+prefill['masks']))
  (root/'strata-mask-union.h').write_text('static const struct strata_window_mask strata_mask_union[]={'+','.join('{'+','.join(str(v)+'ULL' for v in m)+'}' for m in masks)+'};\n')
 if a.ple_disk:subprocess.run(['python3',str(repo/'serve/core/strata-ple-prepare.py'),'--run',str(a.run),'--out',str(root)]+(['--full-prompt'] if a.full_prompt else [])+(['--first-window-rows','8'] if a.chunked_prefill else []),check=True)
 if a.full_prompt:subprocess.run(['python3',str(repo/'serve/core/strata-initial-build.py'),'--run',str(a.run),'--out',str(root)],check=True)
 if a.channels:
  subprocess.run(['python3',str(repo/'serve/core/strata-resources.py'),'--run',str(a.run),'--out',str(root/'channels')],check=True)
 lines=[f'#define STATE_PAYLOAD_BYTES {raw.stat().st_size}ULL',*(((root/'channels/channels-data.h').read_text().splitlines()) if a.channels else ['#define STATE_HAS_CHANNELS 0']),
        '#define STATE_HAS_SUBMISSIONS 0','#define STATE_HAS_REQUEST 0',
        'static const struct state_allocation state_allocations[]={']
 for item in plan['allocations']:
  data=bytes.fromhex(item['params']);assert len(data)==128
  lines.append('{%d,%d,%d,%d,{%s}},'%(item['cls'],item['client'],item['device'],item['old_memory'],','.join(map(str,data))))
 lines+=['};','static const struct state_mapping state_mappings[]={']
 for m in plan['mappings']:lines.append('{%d,%dULL,%dULL,%dULL},'%(m['allocation'],m['va'],m['bytes'],m['offset']))
 lines+=['};','static const struct state_chunk state_chunks[]={};']
 (root/'state-data.h').write_text('\n'.join(lines)+'\n')
 files=json.loads(Path(plan['file_extents']).read_text())['files'];extra=[]
 for key,info in sorted(plan['files'].items(),key=lambda x:int(x[0])):
  ext=files['/'+info['path'][len('/model/'):]]
  extra+=['static const struct mos_strata_extent strata_extents_'+key+'[]={']
  for e in ext['extents']:extra.append('{%dULL,%dULL,%dULL},'%(e['offset'],e['sector'],e['bytes']))
  extra+=['};']
 extra+=['static const struct mos_strata_file strata_files[]={']
 assert sorted(map(int,plan['files']))==list(range(1,len(plan['files'])+1))
 for key,info in sorted(plan['files'].items(),key=lambda x:int(x[0])):
  extra.append('{%dULL,strata_extents_%s,ARRAY_SIZE(strata_extents_%s)},'%(info['bytes'],key,key))
 extra+=['};','struct strata_page_image {u64 offset,pages;};','static const struct strata_page_image strata_page_images[]={']
 offsets={}
 with (root/'page-indices.bin').open('wb') as bundle:
  for item in plan['allocations']:
   path=Path(item['index'])
   if str(path) not in offsets:
    offsets[str(path)]=bundle.tell()
    with path.open('rb') as source:shutil.copyfileobj(source,bundle,1<<20)
   assert path.stat().st_size==((item['size']+4095)//4096)*8
   extra.append('{%dULL,%dULL},'%(offsets[str(path)],(item['size']+4095)//4096))
 initial_offset=(root/'page-indices.bin').stat().st_size
 if a.full_prompt:
  with (root/'page-indices.bin').open('ab') as bundle,(root/'initial-overlay.bin').open('rb') as source:shutil.copyfileobj(source,bundle,1<<20)
 initial_count=(root/'initial-overlay.bin').stat().st_size//40 if a.full_prompt else 0
 extra+=['};',f'#define STRATA_INITIAL_OFFSET {initial_offset}ULL',f'#define STRATA_INITIAL_CHUNKS {initial_count}ULL','#define STRATA_INDEX_PHYS 0x300000000ULL',f'#define STRATA_INDEX_BYTES {(root/"page-indices.bin").stat().st_size}ULL']
 (root/'strata-files-data.h').write_text('\n'.join(extra)+'\n')
 # Preserve the existing RM allocation/mapping code and substitute only its
 # payload consumer; channels and CPU-bank jobs are explicit options.
 text=(repo/'serve/kernels/image-restore.h').read_text();begin=text.index('static NV_STATUS state_copy_snapshot(');end=text.index('\n#if STATE_HAS_CHANNELS',begin)
 text=text[:begin]+'#include "strata-pages.h"\n'+text[end:]
 if a.cpu_banks:text+='\n#include "strata-native-tiers.h"\n#include "'+('strata-native-window.h' if a.graph_window else 'strata-native-dispatch.h' if a.dispatch_cpu else 'strata-native-cpu.h')+'"\n'
 if a.tcp:text+='\n#include "strata-native-tcp.h"\n'
 (root/'strata-restore.h').write_text(text)
 src=root/'linux';out=root/'native'
 if not src.exists():subprocess.run(['cp','-al','/workspaces/kernels/linux',str(src)],check=True)
 if not out.exists():
  subprocess.run(['cp','-a','--reflink=auto','/workspaces/kernels/native',str(out)],check=True)
  for name in ['Makefile','source']:(out/name).unlink(missing_ok=True)
 subprocess.run(['python3',str(repo/'serve/core/strata-storage-install.py'),str(src)],check=True)
 target=out/'init/modelos_l1';target.mkdir(parents=True,exist_ok=True)
 for name in (['strata-window-abi.h'] if a.graph_window else [])+(['strata-native-tcp.h'] if a.tcp else [])+(['strata-native-ple.h','strata-ple.h'] if a.ple_disk else [])+['strata-pages.h']+(['strata-native-cpu.h','strata-native-tiers.h','strata-tier.h','strata-cpu.h','strata-cpu-worker.h','strata-cpu-pool.h'] if a.cpu_banks else [])+([('strata-native-window.h' if a.graph_window else 'strata-native-dispatch.h'),'strata-dispatch-native.h','strata-dispatch.h'] if a.dispatch_cpu else []):shutil.copyfile(repo/'serve/core'/name,target/name)
 if a.ple_disk:shutil.copyfile(root/'strata-ple-data.h',target/'strata-ple-data.h')
 if a.chunked_prefill:
  for name in ('strata-prefill-data.h','strata-mask-union.h'):shutil.copyfile(root/name,target/name)
 if a.cpu_banks:
  for name in [('strata-window-data.h' if a.graph_window else 'strata-dispatch-data.h' if a.dispatch_cpu else 'strata-native-cpu-data.h'),'strata-tier-data.h']:shutil.copyfile(root/name,target/name)
 shutil.copyfile(root/'strata-files-data.h',target/'strata-files-data.h')
 for name in ['strata-image.h','strata-storage.h','strata-recorded-hash.h']:shutil.copyfile(src/'init/modelos_strata'/name,target/name)
 subprocess.run(['python3',str(repo/'serve/core/strata-tcp-install.py'),str(src)]+(['--tcp'] if a.tcp else []),check=True)
 subprocess.run([str(src/'scripts/config'),'--file',str(out/'.config'),'-e' if a.tcp else '-d','MODELOS_STRATA_TCP','-e' if a.high_res_timers else '-d','HIGH_RES_TIMERS','--set-val','NR_CPUS','20'],check=True)
 subprocess.run([str(src/'scripts/config'),'--file',str(out/'.config'),'-d','BLOCK','-d','BLK_DEV','-e','VIRTIO','-e','VIRTIO_PCI','-d','VIRTIO_BLK','-e','MODELOS_STRATA_STORAGE','-e' if a.cpu_banks else '-d','MODELOS_STRATA_CPU','-e' if a.dispatch_cpu else '-d','MODELOS_STRATA_DISPATCH','-e' if a.ple_disk else '-d','MODELOS_STRATA_PLE'],check=True)
 script=(repo/'serve/kernels/build-state-image.sh').read_text()
 script=script.replace('cd "$(dirname "$0")/../.."','cd '+str(repo))
 old='cp serve/kernels/image-restore.h "$root/state-data.h" "$out/init/modelos_l1/"'
 assert old in script
 script=script.replace(old,'cp "$root/strata-restore.h" "$out/init/modelos_l1/image-restore.h"\ncp "$root/state-data.h" "$out/init/modelos_l1/state-data.h"')
 if a.cpu_banks:
  old_return='return state_image_restore(&c);'
  assert script.count(old_return)==1
  script=script.replace(old_return,'NV_STATUS strata_status=state_image_restore(&c); if(strata_status!=NV_OK)return strata_status; return '+('strata_native_tcp_prepare(&c)' if a.tcp else 'strata_native_window(&c)' if a.graph_window else 'strata_native_dispatch()' if a.dispatch_cpu else 'strata_native_cpu()')+';' )
 (root/'build.sh').write_text(script)
 env=dict(os.environ,TMPDIR=str(state/'tmp'),PATH='/workspaces/serve/toolchain/usr/lib/llvm-19/bin:'+str(state/'root/usr/bin')+':'+os.environ['PATH'],
          LD_LIBRARY_PATH='/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu:'+str(state/'root/usr/lib/x86_64-linux-gnu'),
          BISON_PKGDATADIR=str(state/'root/usr/share/bison'),
          HOSTCFLAGS='-I/workspaces/serve/toolchain/usr/include',HOSTLDFLAGS='-L/workspaces/serve/toolchain/usr/lib/x86_64-linux-gnu')
 subprocess.run(['bash',str(root/'build.sh'),str(root)],env=env,check=True)
 (root/'restore.json').write_text(json.dumps(dict(raw=str(raw),indices=str(root/'page-indices.bin'),memory_mib=32768,
   channels=a.channels,cpu_banks=a.cpu_banks,dispatch_cpu=a.dispatch_cpu,dispatch_plan=a.dispatch_plan,graph_window=a.graph_window,ple_disk=a.ple_disk,decode_loop=a.decode_loop,full_prompt=a.full_prompt,tcp=a.tcp,high_res_timers=a.high_res_timers,chunked_prefill=a.chunked_prefill,boundary=('native serialized Strata token-ID TCP; IQ3_S/IQ4_NL, 32768 MiB, full prompt, greedy T8-prefill/T1 decode when chunked_prefill=true, frozen placement, no MTP; external production HTTP/tokenizer frontend has a separate gate' if a.tcp else 'native Strata full-prompt token-ID pipe; IQ3_S/IQ4_NL, 32768 MiB, greedy T1, frozen placement, no MTP or TCP; output-reference gate separate' if a.full_prompt else 'copied source Strata IQ3_S verify graph, 32768 MiB, captured graph-input rows, live ring-0 CPU routing/plan; PLE adapter selected explicitly, no prefill/TCP/request-token gate' if a.graph_window else 'native RM fixed-VA memory, optional production channels and Image-bound production CPU jobs/plan publication; no GPU compute submission, TCP or LLM token gate')))+'\n')
 print('STRATA_NATIVE_RESTORE_BUILT',root,flush=True)

build_ok=True
