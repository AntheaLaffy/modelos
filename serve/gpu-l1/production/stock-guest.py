#!/usr/bin/env python3
"""Bounded stock-driver CUDA Graph control. Caller holds gpu.lock."""
import argparse,importlib.util,json,shutil,subprocess,sys,time
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--capture-prefill',action='store_true');parser.add_argument('--prefill-lengths',action='store_true');parser.add_argument('--compare-resources',action='store_true');parser.add_argument('--split-table',action='store_true');parser.add_argument('--resume-prefill',type=Path);parser.add_argument('--shared-buckets');parser.add_argument('--family',action='store_true');parser.add_argument('--family-config',type=Path);parser.add_argument('--family-reference',type=Path);parser.add_argument('--family-timeout',type=int,default=1800);args=parser.parse_args()
if args.family_config:args.family=True
if args.resume_prefill:args.prefill_lengths=True
if args.prefill_lengths:args.capture_prefill=True
repo=Path(__file__).resolve().parents[3];sys.path.insert(0,str(repo/'serve/kernels'));from image_platform import OVMF_CODE,OVMF_VARS,REFERENCE_KERNEL,TMP
spec=importlib.util.spec_from_file_location('kernel_guest',repo/'serve/kernels/guest.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
base=Path('/workspaces/serve/generic-stock' if args.family else '/workspaces/serve/shared-stock' if args.shared_buckets else '/workspaces/serve/split-stock' if args.split_table else '/workspaces/serve/length-stock' if args.prefill_lengths else '/workspaces/serve/launch-stock');base.mkdir(exist_ok=True);before=g.devices();assert not g.STOP.exists() and before[g.DEVICES[0]]['vendor']=='0x10de'
root=base/'init-root'
if not root.exists():shutil.copytree('/workspaces/kernels/init-root',root,symlinks=True)
script=(root/'init').read_text().replace('/workspaces/kernels/job.sh',str(base/'job.sh'));script=script.replace('/tmp/modelos-perf','/workspaces/serve/guest-local');(root/'init').write_text(script)
subprocess.run(['bash','-c','cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(root),str(base/'init.cpio.gz')],check=True)
run=base/time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());run.mkdir()
cu=Path('/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/nvidia/cu13')
job=f'set -e\nexport TMPDIR={TMP}\nexport LD_LIBRARY_PATH={cu}/lib:/workspaces/venvs/perf-sglang/lib/python3.12/site-packages/torch/lib:/usr/lib\n'
if args.family:
 (run/'home').mkdir()
 job+='export CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13 PATH=/workspaces/build/perf/cuda/nvidia/cu13/bin:/workspaces/venvs/perf-sglang/bin:/usr/bin:/bin\n'
 job+=f'export HOME={run}/home TORCHINDUCTOR_CACHE_DIR={run}/inductor TRITON_CACHE_DIR={run}/triton OMP_NUM_THREADS=4 MAX_JOBS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1\n'
 if args.family_config:job+=f'export MODELOS_FAMILY_CONFIG={args.family_config.resolve()}\n'
 if args.family_reference:job+=f'export MODELOS_FAMILY_REFERENCE={args.family_reference.resolve()}\n'
 job+=f'exec /workspaces/venvs/perf-sglang/bin/python {Path(__file__).parent.parent / "generic/capture.py"} {run}\n'
elif args.shared_buckets:
 (run/'phase').write_text('startup');(run/'home').mkdir()
 job+=f'export MODELOS_KERNEL_CAPTURE={run} LD_PRELOAD=/workspaces/kernels/capture.so PYTHONPATH={repo}/serve/kernels HOME={run}/home TORCHINDUCTOR_CACHE_DIR={run}/inductor TRITON_CACHE_DIR={run}/triton OMP_NUM_THREADS=4 MAX_JOBS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1\nexport PATH=/workspaces/build/perf/cuda/nvidia/cu13/bin:/workspaces/venvs/perf-sglang/bin:/usr/bin:/bin\nexport CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13\nexec /workspaces/venvs/perf-sglang/bin/python {Path(__file__).with_name("shared-capture.py")} {run} --buckets {args.shared_buckets}\n'
elif args.split_table:
 (run/'home').mkdir()
 job+=f'export HOME={run}/home TORCHINDUCTOR_CACHE_DIR={run}/inductor TRITON_CACHE_DIR={run}/triton OMP_NUM_THREADS=4 MAX_JOBS=4\nexport PATH=/workspaces/build/perf/cuda/nvidia/cu13/bin:/workspaces/venvs/perf-sglang/bin:/usr/bin:/bin\nexport CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13\n'
 job+=f'exec /workspaces/venvs/perf-sglang/bin/python {Path(__file__).with_name("split_plan.py")} {run}\n'
elif args.capture_prefill:
 (run/'phase').write_text('startup')
 job+=('' if args.resume_prefill else f'export MODELOS_KERNEL_CAPTURE={run} LD_PRELOAD=/workspaces/kernels/capture.so\n')
 job+=f'export PATH=/workspaces/build/perf/cuda/nvidia/cu13/bin:/workspaces/venvs/perf-sglang/bin:/usr/bin:/bin\nexport CUDA_HOME=/workspaces/build/perf/cuda/nvidia/cu13 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=4\nexport HOME=/workspaces/build/perf/home-sglang\nexec /workspaces/venvs/perf-sglang/bin/python {Path(__file__).with_name("prefill-lengths.py" if args.prefill_lengths else "capture-prefill.py")} {run}{" --resume "+str(args.resume_prefill) if args.resume_prefill else ""}\n'
elif args.compare_resources:
 for batch,root in [(1,Path('/workspaces/serve/production64')),(4,Path('/workspaces/serve/launch-b4-copy'))]:
  for policy in ['', '32']:
   dest=run/f'b{batch}-{policy or "default"}'
   job+=f'/workspaces/venvs/perf-sglang/bin/python {Path(__file__).with_name("stock-graph.py")} {dest} {root} {policy}\n'
 job+=f"/workspaces/venvs/perf-sglang/bin/python - <<'PYTHON'\nfrom pathlib import Path\nimport json\np=Path({str(run)!r});rows=[json.loads(f.read_text()) for f in p.glob('b*/result.json')];assert len(rows)==4 and all(r['pass_'] for r in rows);(p/'result.json').write_text(json.dumps(dict(pass_=True,controls=rows),indent=2))\nPYTHON\n"
else:
 job+=f'exec /workspaces/venvs/perf-sglang/bin/python {Path(__file__).with_name("stock-graph.py")} {run} /workspaces/kernels/bundles/20261103T042109Z-native-compose\n'
(base/'job.sh').write_text(job)

shutil.copyfile(OVMF_VARS,run/'vars.fd')
cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','24576','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-net','none','-kernel',str(REFERENCE_KERNEL),'-initrd',str(base/'init.cpio.gz'),'-append','console=ttyS0 panic=-1 efi=noruntime','-virtfs','local,path=/workspaces/build/perf/root,mount_tag=perfroot,security_model=none,readonly=on','-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none','-virtfs',f'local,path={base},mount_tag=perflocal,security_model=none','-drive',f'if=pflash,format=raw,unit=0,file={OVMF_CODE},readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={run}/vars.fd']
for d in g.DEVICES:cmd+=['-device','vfio-pci,host='+d]
try:
 with (run/'boot.log').open('wb') as log:p=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,timeout=args.family_timeout if args.family else 1800 if args.capture_prefill or args.shared_buckets else 600)
finally:
 after=g.devices()
 if after[g.DEVICES[0]]['vendor']=='0xffff':g.STOP.write_text('GPU vendor 0xffff after stock graph; stop GPU work.\n')
print('STOCK_GRAPH_GUEST',run,'healthy',before==after,flush=True)

passed=((run/'result.json').exists() and json.loads((run/'result.json').read_text()).get('family_capture',False) if args.family else ((run/'result.json').exists() and json.loads((run/'result.json').read_text()).get('resident_kv_preserved',False) if args.shared_buckets else ((all((run/('sglang-%d.json'%n)).exists()for n in [512,1024,4096]) if args.prefill_lengths else (run/'sglang-64.json').exists()) if args.capture_prefill else (run/'result.json').exists() and json.loads((run/'result.json').read_text()).get('pass_',False)))) and before==after and 'PERF_JOB_EXIT=0' in (run/'boot.log').read_text(errors='replace')
print('PRODUCTION_PREFILL_PASS' if args.capture_prefill else 'STOCK_GRAPH_PASS',passed,flush=True)
raise SystemExit(0 if passed else 1)
