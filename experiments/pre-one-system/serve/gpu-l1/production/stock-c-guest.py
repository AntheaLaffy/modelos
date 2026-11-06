#!/usr/bin/env python3
"""Stock Linux C/CUDA Graph control, exactly the serve HTTP/TCP client boundary."""
import argparse,asyncio,json,re,shutil,subprocess,sys,time
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path('/workspaces/serve/linux-c64'));parser.add_argument('--image',type=Path,default=Path('/workspaces/serve/production64'));args=parser.parse_args()
repo=Path(__file__).resolve().parents[3];base=args.root;runner=Path(__file__).with_name('run.py')
subprocess.run([sys.executable,str(Path(__file__).with_name('stock-c-prepare.py')),str(args.image),str(base)],check=True)
sys.argv=[str(runner),'--root',str(args.image),'--shape','64/1','--repeats','5','--launch','cached','--command-memory','vram','--metadata','copy']
source=runner.read_text();ns={'__file__':str(runner),'__name__':'stock_c_control','base':base}
exec(compile(source.split("result={'boundary'")[0].replace('run=a.root/','run=base/'),str(runner),'exec'),ns)
run,port,qmp=ns['run'],ns['port'],ns['qmp'];root=base/'init-root'
if not root.exists():shutil.copytree('/workspaces/serve/launch-stock/init-root',root,symlinks=True)
for module in ['kernel/net/core/failover','kernel/drivers/net/net_failover','kernel/drivers/net/virtio_net']:
 dest=root/(Path(module).name+'.ko')
 if not dest.exists():
  with dest.open('wb')as f:subprocess.run(['xz','-dc','/lib/modules/6.12.113+deb13-amd64/'+module+'.ko.xz'],stdout=f,check=True)
s=Path('/workspaces/serve/launch-stock/init-root/init').read_text().replace('/workspaces/serve/launch-stock/job.sh',str(base/'job.sh'))
s=s.replace('ip link set lo up','ip link set lo up\ninsmod /failover.ko\ninsmod /net_failover.ko\ninsmod /virtio_net.ko\nip addr add 10.0.2.15/24 dev eth0\nip link set eth0 up\nip route add default via 10.0.2.2')
(root/'init').write_text(s)
(base/'job.sh').write_text('set -e\nexport LD_LIBRARY_PATH=/usr/lib\nexec '+str(base/'stock-c-server')+'\n')
subprocess.run(['bash','-c','cd "$1";find . -print0 | cpio --null -o -H newc 2>/dev/null | gzip -n -1 > "$2"','bash',str(root),str(base/'init.cpio.gz')],check=True)
cmd=['qemu-system-x86_64','-machine','q35,accel=kvm','-cpu','host,host-phys-bits=on','-global','q35-pcihost.pci-hole64-size=128G','-smp','4','-m','24576','-nodefaults','-display','none','-serial','stdio','-no-reboot','-monitor','none','-qmp',f'unix:{qmp},server=on,wait=off','-kernel','/boot/vmlinuz-6.12.113+deb13-amd64','-initrd',str(base/'init.cpio.gz'),'-append','console=ttyS0 panic=-1 efi=noruntime','-netdev',f'user,id=n,hostfwd=tcp:127.0.0.1:{port}-:7373','-device','virtio-net-pci,netdev=n','-virtfs','local,path=/workspaces/build/perf/root,mount_tag=perfroot,security_model=none,readonly=on','-virtfs','local,path=/workspaces,mount_tag=workspace,security_model=none','-virtfs',f'local,path={base},mount_tag=perflocal,security_model=none','-drive','if=pflash,format=raw,unit=0,file=/usr/share/OVMF/OVMF_CODE_4M.fd,readonly=on','-drive',f'if=pflash,format=raw,unit=1,file={run}/vars.fd']
for d in ns['DEVICES']:cmd+=['-device','vfio-pci,host='+d]
result={'boundary':'same serve HTTP/SSE client -> same token gateway -> same QEMU TCP -> stock Linux C server -> CUDA Graph; identical B1 cubins and snapshot; tokenizer/cold bind excluded','pass':False,'command':cmd};ns['result']=result
functions=source[source.index('async def control('):source.index("boot=run/'boot.log'")]
functions=functions.replace("result['stats']['live']==result['stats']['user_tasks']==0", "result['stats']['live']==0 and result['stats']['user_tasks']>0")
exec(compile(functions,str(runner),'exec'),ns)
boot=run/'boot.log'
try:
 with boot.open('wb')as f:
  vm=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
  try:
   deadline=time.monotonic()+600
   while 'SERVE_READY port=7373'not in boot.read_text(errors='replace'):
    if vm.poll()is not None or time.monotonic()>deadline:raise RuntimeError('Linux C service not ready')
    time.sleep(.2)
   asyncio.run(ns['benchmark']());result['pass']=True
  finally:
   if vm.poll()is None and result['pass']:
    try:vm.wait(timeout=5)
    except subprocess.TimeoutExpired:pass
   if vm.poll()is None:
    try:ns['helper'].quit_guest(qmp)
    except Exception:vm.kill()
   result['qemu_exit']=vm.wait(timeout=20)
except BaseException as e:result['error']=repr(e)
finally:
 result['accounts']=re.findall(r'STOCK_C_(?:ACCOUNT|REQUEST)[^\n]+',boot.read_text(errors='replace'))
 result['after']=ns['devices']()
 if result['after'][ns['DEVICES'][0]]['vendor']=='0xffff':ns['STOP'].write_text('GPU vendor 0xffff after Linux C TCP control.\n')
 result['pass']=result['pass'] and ns['before']==result['after'] and result.get('qemu_exit')==0
 (run/'result.json').write_text(json.dumps(result,indent=2)+'\n');print('STOCK_C_TCP_RESULT',run,json.dumps({k:result[k]for k in ['pass','error','gate_tokens','stats']if k in result}),flush=True)
 if result['pass']:print('STOCK_C_TCP_RATES',[round(r['whole_request_tokens_per_second'],3)for r in result['rows']],flush=True)
raise SystemExit(0 if result['pass']else 1)
