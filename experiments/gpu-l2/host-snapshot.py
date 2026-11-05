"""Collect only this guest's QEMU mappings. Never reads device BAR contents."""
from pathlib import Path
import json,os,socket

def snapshot(pid,root,label):
 proc=Path('/proc')/str(pid)
 text=(proc/'maps').read_text();(root/f'host-maps-{label}.txt').write_text(text)
 selected=[];fd=os.open(proc/'pagemap',os.O_RDONLY)
 try:
  for line in text.splitlines():
   parts=line.split();left,right=(int(x,16) for x in parts[0].split('-'))
   is_vfio=len(parts)>5 and 'vfio' in parts[-1]
   is_ram=right-left>=64*1024**2 and parts[1].startswith('rw') and len(parts)==5
   if not(is_vfio or is_ram):continue
   n=(right-left)//4096*8
   name=f'host-pagemap-{label}-{len(selected)}.bin'
   with (root/name).open('wb') as out:
    for off in range(0,n,1024**2):
     data=os.pread(fd,min(n-off,1024**2),left//4096*8+off)
     if not data:raise RuntimeError(('short pagemap',line,off))
     out.write(data)
   selected.append(dict(hva_start=left,hva_end=right,permissions=parts[1],
                        file_offset=int(parts[2],16),source=parts[5:] or ['anonymous'],pagemap=name))
 finally:os.close(fd)
 resources={}
 for d in ('0000:02:00.0','0000:02:00.1','0000:00:0d.0','0000:00:0d.2'):
  resources[d]=(Path('/sys/bus/pci/devices')/d/'resource').read_text()
 (root/f'host-addresses-{label}.json').write_text(json.dumps(dict(pid=pid,mappings=selected,pci_resources=resources),indent=2)+'\n')
 # MMIO readback happens through this VM's QMP, not via guest user mappings.
 dumps=[]
 with socket.socket(socket.AF_UNIX) as sock:
  sock.settimeout(30);sock.connect(str(root/'snapshot-qmp.sock'))
  stream=sock.makefile('rwb',buffering=0);json.loads(stream.readline())
  def command(name,args=None):
   request={'execute':name}
   if args is not None:request['arguments']=args
   stream.write((json.dumps(request)+'\n').encode())
   while True:
    response=json.loads(stream.readline())
    if 'return' in response or 'error' in response:return response
  command('qmp_capabilities')
  for line in (root/f'remaps-{label}.tsv').read_text().splitlines():
   gva,gpa,size=(int(x,16) for x in line.split())
   if size!=65536:continue
   name=f'mmio-readback-{label}-{gva:x}.bin'
   result=command('pmemsave',{'val':gpa,'size':size,'filename':str(root/name)})
   dumps.append(dict(gva=gva,gpa=gpa,size=size,file=name,result=result))
 (root/f'mmio-readbacks-{label}.json').write_text(json.dumps(dumps,indent=2)+'\n')
 (root/f'ack-{label}').write_text('captured\n')
