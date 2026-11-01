"""Join guest NVIDIA mappings to VFIO RAM mappings/BARs, preserving unknowns."""
import json,struct,sys,re,hashlib
from pathlib import Path
sys.path.insert(0,'/workspaces/repository/serve/gpu-l1')
from decode import records
from normalize import store_value
root=Path('/workspaces/traces/l2')/sys.argv[1]
assert root.parent==Path('/workspaces/traces/l2')
maps={};stores=[];phases=[];coverage={};gap=[];finish=None
for r in records(root/'user.bin'):
 k=r['kind'];seq=r['seq'];d=r['data']
 if k==5:
  prot,flags,fd,_,off=struct.unpack('<iiiiQ',d)
  maps[r['c']]={'id':r['c'],'guest_virtual':r['a'],'bytes':r['b'],'prot':prot,'mmap_offset':off}
 elif k==14:
  width,value=store_value(d);stores.append(dict(seq=seq,map=r['b'],address=r['a'],width=width,value=value))
 elif k==7:phases.append((seq,d.decode()))
 elif k==8:coverage[(seq,r['b'])]=coverage.get((seq,r['b']),0)+len(d)
 elif k==9:gap.append({k:v for k,v in r.items() if k!='data'})
 elif k==16:finish=[r['a'],r['b']]
assert not gap,gap
assert finish==[len(stores),len(stores)],finish
ram=[]
for line in (root/'vfio.log').read_text().splitlines():
 m=re.search(r'region_add \[ram\] (0x[\da-f]+) - (0x[\da-f]+) \[(0x[\da-f]+)\]',line)
 if m:ram.append(tuple(int(x,16) for x in m.groups()))
kernel_ranges=[]
b=(root/'tape.bin').read_bytes();off=0
while off<len(b):
 _,_,pid,k,n=struct.unpack_from('<QQQII',b,off);off+=32
 if k==12:
  va,gpa,size,access_start,access_size=struct.unpack_from('<5Q',b,off)
  kernel_ranges.append((va,gpa,size,pid))
 off+=n
dma_log=root/'vfio-dma.log'
if dma_log.exists():
 ram=[]
 for line in dma_log.read_text().splitlines():
  vals=dict(item.split('=') for item in line.split()[1:])
  if vals['result']=='0' and int(vals['size'],16)%4096==0 and int(vals['flags'],16) in (1,2,3):
   lo=int(vals['iova'],16);size=int(vals['size'],16);ram.append((lo,lo+size-1,int(vals['hva'],16)))
report={'run':root.name,'all_stores_completed_and_flushed':True,'stores':len(stores),'gaps':gap,'phases':[]}
for seq,label in phases:
 host=json.loads((root/f'host-addresses-{label}.json').read_text())
 entries={int(a,16):int(b,16) for a,b in (line.split() for line in (root/f'pages-{label}.tsv').read_text().splitlines())}
 guestbars={};device=None
 for line in (root/f'guest-resources-{label}.txt').read_text().splitlines():
  if line.startswith('RESOURCE '):device=line.split('/')[-2];guestbars[device]=[]
  else:guestbars[device].append(tuple(int(v,16) for v in line.split()))
 gpu=next(d for d,bs in guestbars.items() if len(bs)>1 and bs[1][1]-bs[1][0]+1==32*1024**3)
 hbars=[tuple(int(v,16) for v in line.split()) for line in host['pci_resources']['0000:02:00.0'].splitlines()]
 # Device BAR regions can appear in QEMU's RAM-listener attempt log too.
 guest_ram=[x for x in ram if not any(lo and lo<=x[0]<=hi for lo,hi,flags in guestbars[gpu][:6])]

 selected=[]
 for mid,m in maps.items():
  if m['prot']!=2 and m['bytes']!=40*1024**2:continue
  p=m['guest_virtual'];n=m['bytes'];addresses=[]
  for va in range(p,p+n,4096):
   entry=entries.get(va,0);gpa=((entry&((1<<55)-1))<<12) if entry>>63 else None
   source='guest pagemap' if gpa is not None else 'unknown'
   if gpa is None:
    matches=[(lo,pa,size,pid) for lo,pa,size,pid in kernel_ranges if lo<=va<lo+size]
    if matches:
     assert len(set(pa+va-lo for lo,pa,size,pid in matches))==1,matches
     lo,pa,_,_=matches[-1];gpa=pa+va-lo;source='successful driver IO remap'
   row={'gva':va,'pagemap':entry,'gpa_source':source,'gpa':gpa,'hva':None,'hpa':None,'translation':None}
   if gpa is not None:
    for lo,hi,hva in guest_ram:
     if lo<=gpa<=hi:
      row['hva']=hva+gpa-lo;row['translation']='successful VFIO MAP_DMA' if dma_log.exists() else 'QEMU RAM-listener evidence (DMA ioctl not captured)'
      for hm in host['mappings']:
       if hm['hva_start']<=row['hva']<hm['hva_end']:
        off=(row['hva']-hm['hva_start'])//4096*8
        with (root/hm['pagemap']).open('rb') as f:f.seek(off);raw=struct.unpack('<Q',f.read(8))[0]
        row['host_pagemap']=raw;row['hpa']=(raw&((1<<55)-1))<<12 if raw>>63 and raw&((1<<55)-1) else None
      break
    else:
     for bar,(lo,hi,flags) in enumerate(guestbars[gpu][:6]):
      if lo and lo<=gpa<=hi:
       row['translation']=f'VFIO PCI BAR{bar}: MMIO, not a RAM DMA IOVA'
       row['hpa']=hbars[bar][0]+gpa-lo
       candidates=[hm for hm in host['mappings'] if hm['file_offset']==bar*(1<<40) and hm['hva_end']-hm['hva_start']>=hi-lo+1 and any('vfio' in value for value in hm['source'])]
       if len(candidates)==1:row['hva']=candidates[0]['hva_start']+gpa-lo
       break
   addresses.append(row)
  name=f'mapping-{mid}-{label}.json';(root/name).write_text(json.dumps(addresses,indent=2)+'\n')
  item=dict(m,checkpoint=label,address_file=name,resolved_guest_pages=sum(x['gpa'] is not None for x in addresses),guest_pagemap_present_pages=sum(bool(x['pagemap']>>63) for x in addresses),
            resolved_host_pages=sum(x['hpa'] is not None for x in addresses),snapshot_bytes=coverage.get((seq,mid),0))
  if m['prot']==2:
   shadow=bytearray(n);valid=bytearray(n)
   ops=[x for x in stores if x['map']==mid and x['seq']<seq]
   for op in sorted(ops,key=lambda x:x['seq']):
    at=op['address']-p;w=op['width'];assert 0<=at<=n-w
    shadow[at:at+w]=op['value'].to_bytes(w,'little');valid[at:at+w]=b'\1'*w
   (root/f'shadow-{mid}-{label}.bin').write_bytes(shadow)
   (root/f'shadow-valid-{mid}-{label}.bin').write_bytes(valid)
   item.update(completed_stores=len(ops),known_shadow_bytes=sum(valid),contents='completed-store shadow with valid-byte mask; independent QMP readback is an observation, not replay writes')
  else:assert item['snapshot_bytes']==n,item
  if m['prot']==2 and (root/f'mmio-readbacks-{label}.json').exists():
   reads=json.loads((root/f'mmio-readbacks-{label}.json').read_text())
   found=[x for x in reads if x['gva']==p]
   assert len(found)==1,found
   read=found[0];assert 'return' in read['result'],read
   data=(root/read['file']).read_bytes();assert len(data)==n
   item['host_readback']={'file':read['file'],'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),
                          'offset_0x90':struct.unpack_from('<I',data,0x90)[0]}
  selected.append(item)
 report['phases'].append({'seq':seq,'label':label,'mappings':selected})
lo,hi=[s for s,l in phases if l in ('prelaunch','completed')]
report['launch_stores']=[s for s in stores if lo<s['seq']<hi]
(root/'mapping-evidence.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
