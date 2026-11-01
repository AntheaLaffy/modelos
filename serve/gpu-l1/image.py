#!/usr/bin/env python3
"""Extract a typed, address-free workload image from the captured L1 witness."""
import argparse,hashlib,json,struct
from pathlib import Path
from decode import records
from normalize import find_qmd,u32

def extract(raw,cubin,output):
 calls={};phase=None;qmds=[]
 for r in records(raw):
  k=r['kind'];seq=r['seq'];d=r['data']
  if k==1:calls[seq]={'cmd':r['b']&255,'input':{},'output':{}}
  elif k in (11,12):calls[seq]['input' if k==11 else 'output'][r['c']]=d
  elif k==7:phase=d.decode()
  elif k==8 and phase=='persistent-launched-idle':qmds.extend(q for _,q,_ in find_qmd(d))
 assert len(qmds)==1
 alloc={}
 for seq,c in calls.items():
  t=c['output'].get(0,b'')
  if c['cmd']==0x2b and len(t) in (32,48):
   client,parent,h,cls=struct.unpack_from('<4I',t)
   alloc[h]={'class':cls,'parent':parent,'body':c['input'].get(1,b''),'seq':seq}
 channels=[(h,a) for h,a in alloc.items() if a['class']==0xc96f]
 ch,a=channels[0];fifo=a['body'];assert len(fifo)==376
 # The persistent launch uses the first compute channel; later channels are copies.
 ctx=alloc[u32(fifo,24)];va=alloc[u32(ctx['body'],0)]
 memory=alloc[u32(fifo,36)];err=alloc[u32(fifo,0)]
 group=alloc[a['parent']]
 sysmem=next(a for a in alloc.values() if a['class']==0x3e and len(a['body'])==128 and u32(a['body'],4)==0)
 virtual=next(a for a in alloc.values() if a['class']==0x50a0)
 doorbell=next(a for a in alloc.values() if a['class']==0xc661 and a['body']==b'\x01\x00')
 compute=next(v for v in alloc.values() if v['parent']==ch and v['class']==0xcec0)
 q=bytearray(qmds[0]);n=int.from_bytes(q,'little')
 fields=[(1055,1024),(1076,1056),(511,480),(536,512),(1936,1920),(1919,1888),(1887,1856)]
 fields += [(1375+i*64,1344+i*64) for i in range(8)]+[(1394+i*64,1376+i*64) for i in range(8)]
 # Clear addresses and all constant-valid bits; the consumer enables only cbuf0.
 for hi,lo in fields:n &= ~(((1<<(hi-lo+1))-1)<<lo)
 q=n.to_bytes(384,'little')
 blob=Path(cubin).read_bytes();assert blob[:4]==b'\x7fELF'
 shoff=struct.unpack_from('<Q',blob,40)[0];ents,count,strings=struct.unpack_from('<3H',blob,58)
 sections=[struct.unpack_from('<IIQQQQIIQQ',blob,shoff+i*ents) for i in range(count)]
 names=blob[sections[strings][4]:sections[strings][4]+sections[strings][5]]
 selected={}
 for i,sec in enumerate(sections):
  name=names[sec[0]:].split(b'\0',1)[0].decode()
  if name in ('.text.persistent','.nv.constant0.persistent'):selected[name]=(i,sec)
 textidx,text=selected['.text.persistent'];_,const=selected['.nv.constant0.persistent']
 assert not any(s[1] in (4,9) and s[7]==textidx for s in sections),'text has relocations'
 control_data={}
 for seq,c in calls.items():
  top=c['input'].get(0,b'')
  if c['cmd']==0x2a and len(top)==32 and u32(top,8) in (0xa06c0101,0xc36f0108):
   if u32(top,8)==0xa06c0101 and c['input'][3][0]!=1:continue
   control_data.setdefault(hex(u32(top,8)),{'source_call':seq,'params':c['input'][3].hex()})
 data={'control_calls':control_data,'format':1,'raw_sha256':hashlib.sha256(Path(raw).read_bytes()).hexdigest(),
       'cubin_sha256':hashlib.sha256(blob).hexdigest(),'classes':{'memory':memory['class'],'system':sysmem['class'],'error':err['class']},
       'allocation_calls':{},'resource_classes':{},
       'payloads':{'doorbell':doorbell['body'].hex(),'code':blob[text[4]:text[4]+text[5]].hex(),'constant0':blob[const[4]:const[4]+const[5]].hex(),'qmd':q.hex()}}
 for name,obj in [('fifo',a),('ctxshare',ctx),('vaspace',va),('local_memory',memory),('system_memory',sysmem),('error_memory',err),('group',group)]:
  data['allocation_calls'][name]=obj['seq'];data['resource_classes'][name]=obj['class']
  b=bytearray(obj['body'])
  # Only bytes with declared SDK handle/address semantics are cleared.
  ranges={'fifo':[(0,16),(24,112),(140,4)],'ctxshare':[(0,4)],'local_memory':[(0,4),(80,24),(108,4)],'system_memory':[(0,4),(80,24),(108,4)],'error_memory':[(0,4),(80,24),(108,4)],'virtual':[(0,len(b))]}.get(name,[])
  for off,size in ranges:b[off:off+size]=bytes(size)
  data['payloads'][name]=b.hex()
 for name,obj in [('usermode',doorbell),('compute',compute)]:
  data['allocation_calls'][name]=obj['seq'];data['resource_classes'][name]=obj['class']
 Path(output).write_text(json.dumps(data,indent=2)+'\n')
 print('L1_IMAGE_EXTRACTED',data['classes'],{k:len(bytes.fromhex(v)) for k,v in data['payloads'].items()})

def header(image,out,qwen=None):
 d=json.loads(Path(image).read_text());
 if qwen:d['payloads'].update(json.loads(Path(qwen).read_text())['payloads'])
 lines=['/* Generated from the normalized L1 workload image. */']
 if qwen:
  meta=json.loads(Path(qwen).read_text());lines += [f'#define L1_QWEN_REGISTERS {meta["registers"]}',f'#define L1_QWEN_SHARED_BYTES {meta["shared_bytes"]}']
 for name,hexdata in d['payloads'].items():
  b=bytes.fromhex(hexdata);lines.append('static const unsigned char l1_'+name+'[] = {')
  lines += [','.join(f'0x{x:02x}' for x in b[i:i+16])+',' for i in range(0,len(b),16)]
  lines.append('};')
 Path(out).write_text('\n'.join(lines)+'\n')
def golden(reference,out):
 ref=json.loads(Path(reference).read_text());lines=[]
 for i,c in enumerate(ref['cases']):
  for key,name in [('input_ids','input'),('output_ids','output')]:
   lines.append('static const unsigned l1_%s_%d[] = {%s};'%(name,i,','.join(map(str,c[key]))))
 lines.append('static const struct {const unsigned *input,*output;unsigned inputs,outputs;} l1_cases[]={')
 for i,c in enumerate(ref['cases']):lines.append('{l1_input_%d,l1_output_%d,%d,%d},'%(i,i,len(c['input_ids']),len(c['output_ids'])))
 lines.append('};')
 Path(out).write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
 p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
 a=s.add_parser('extract');a.add_argument('raw');a.add_argument('cubin');a.add_argument('output')
 a=s.add_parser('header');a.add_argument('image');a.add_argument('output');a.add_argument('--qwen')
 a=s.add_parser('golden');a.add_argument('reference');a.add_argument('output')
 a=p.parse_args()
 if a.cmd=='extract':extract(a.raw,a.cubin,a.output)
 elif a.cmd=='header':header(a.image,a.output,a.qwen)
 else:golden(a.reference,a.output)