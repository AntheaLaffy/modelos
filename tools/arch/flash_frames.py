# SPDX-License-Identifier: MIT
"""Decode actual Flash push/QMD arguments; native recipe evidence, not source binding."""
import argparse,collections,json,struct
from pathlib import Path
def decode(path):
 r=json.loads(path.read_text());entries={e['program']:e for e in r['registry_entries']};programs=[]
 for a in r['attempts']:
  if a['error'] is not None:continue
  raw=(path.parent/a['descriptor_file']).read_bytes();push=(path.parent/a['push_file']).read_bytes()
  words=struct.unpack('<'+'I'*(len(push)//4),push);roots=[];cursor=0;rec=a['recording']
  while cursor<len(words):
   h=words[cursor];count=(h>>16)&0x1fff
   if h>>29!=1 or count==0 or cursor+count>=len(words):raise ValueError('invalid original push packet')
   if h==0x200120ad:roots.append(words[cursor+1]<<8)
   cursor+=count+1
  if len(roots)!=rec['roots'] or roots and roots[0]!=rec['first_root']:raise ValueError('original root count/address differs')
  calls=[];seen=set()
  for address in roots:
   while address is not None:
    if address in seen:raise ValueError('duplicate/cyclic QMD')
    seen.add(address);off=address-r['frame_base']
    if off<0 or off+384>len(raw):raise ValueError('QMD outside frame')
    q=struct.unpack_from('<96I',raw,off)
    if q[14]&255!=0xa4:raise ValueError('unexpected QMD version')
    e=entries[(q[32]<<4)|((q[33]&0x1fffff)<<36)]
    cb=(q[42]<<6)|((q[43]&0x7ffff)<<38);header=cb-r['frame_base']
    start=header+e['parameter_base'];end=start+e['parameter_bytes']
    if not 0<=header<=start<=end<=len(raw):raise ValueError('arguments outside frame')
    if struct.unpack_from('<Q',raw,header+0x348)[0]!=r['frame_base']+start:raise ValueError('CB0 argument pointer differs')
    calls.append(dict(qmd_address=address,index=e['index'],name=e['name'],grid=[q[39],q[40]&65535,q[41]&65535],
     block=[q[34]&65535,q[34]>>16,q[35]&255],constant0_address=cb,parameter_bytes=end-start,parameters_hex=raw[start:end].hex()))
    address=q[12]<<8 if q[10]&(1<<16) else None
  if len(calls)!=rec['kernels']:raise ValueError('original kernel count differs')
  programs.append(dict(layer=a['layer'],segment=a['segment'],recording=rec,roots=roots,calls=calls))
 counts=collections.Counter((a['segment'],a['error'] or 'constructed') for a in r['attempts'])
 return dict(scope=__doc__,source_cut_bound=False,report_path=str(path),attempts=r['attempts'],programs=programs,
  plans=r['plans'],activation_fixture=r['activation_fixture'],head_weights=r['head_weights'],
  summary=dict(attempts=len(r['attempts']),constructed=len(programs),refused=len(r['attempts'])-len(programs),kernel_calls=sum(len(p['calls']) for p in programs),
   family_outcomes=[dict(segment=s,outcome=o,count=n) for (s,o),n in sorted(counts.items())]))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
 r=decode(a.report);a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r['summary']))
