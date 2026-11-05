#!/usr/bin/env python3
"""Admit one observed MTP transaction with original command/page references.

This compiles metadata only. Draft IDs/probabilities are qualification targets,
never runtime inputs. Native replay and its request-token gate remain separate.
"""
import argparse,importlib.util,json,subprocess,sys
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--run',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--kind',choices=('prefill','draft'),required=True)
p.add_argument('--rows',type=int,choices=range(1,9),required=True)
p.add_argument('--prepared-stream',action='store_true')
a=p.parse_args();code=Path(__file__).resolve().parent;root=code.parents[1]
assert a.run.resolve().is_relative_to('/workspaces/build/core-strata/runs')
assert a.out.resolve().is_relative_to('/workspaces/build/core-strata')
template='mtp-'+a.kind;stem=template+'-'+str(a.rows)
if not a.prepared_stream:
 subprocess.run(['python3',str(code/'strata-stream.py'),'--run',str(a.run),
                 '--template',template,'--rows',str(a.rows)],check=True)
capture=a.run/'capture';image=json.loads((capture/'image.json').read_text())
stream=json.loads((capture/('strata-stream-'+stem+'.json')).read_text())
kind=int(a.kind=='draft');transactions=image['mtp_transactions']
pair=next(i for i,t in enumerate(transactions) if not t['phase'] and t['info'][1:3]==[kind,a.rows])
before,after=transactions[pair:pair+2];info=before['info']
assert stream['source']==image['raw'] and stream['before']==before['checkpoint'] and stream['after']==after['checkpoint']
assert after['phase']==1 and info[:37]==after['info'][:37]
assert info[3]==8 and info[7]==24 and info[19:21]==[4,2560]
assert info[23:25]==[0,0],'coupled or forcing graphs require a separate Image contract'
assert stream['channels'] and stream['setups'] and not any(s['work'] for s in stream['setups'])
assert len(stream['launches'])==after['info'][37] if kind else 1<=len(stream['launches'])<=2

def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path)
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

reader=module('reader',code/'strata-image-reader.py')
contract=module('contract',code/'strata-qmd-contract.py')
packets=module('packets',root/'serve/kernels/image-stream.py')
sys.path.insert(0,str(root/'serve/gpu-l1'))
decoder=module('decoder',root/'serve/gpu-l1/normalize.py')
with reader.ImageReader(a.run,before['checkpoint'],allow_late=True) as pre,reader.ImageReader(a.run,after['checkpoint'],allow_late=True) as post:
 seen,releases,contracts=contract.admit(stream,pre,post,packets,decoder)
 bindings={}
 for name,index,size in (('tokens',8,8*4),('steps',9,16*16),
                        ('positions',10,16*24*4),('row',11,8),
                        ('drafts',12,8*4),('probabilities',13,8*4)):
  allocation,offset=pre.binding(info[index],size)
  # Explicitly read the declared span: a later global-plan allocation must
  # not stand in for a buffer absent at this transaction's own checkpoint.
  pre.read(allocation,offset,size)
  bindings[name]=dict(allocation=allocation,offset=offset,bytes=size)
 identities={x['old_memory']:i for i,x in enumerate(pre.plan['allocations']) if x['old_memory']}
 channels=[]
 for c in stream['channels']:
  allocation,offset=pre.gpu_binding(c['fifo'],c['entries']*8)
  channels.append(dict(c,fifo_allocation=allocation,fifo_offset=offset,
                       userd_allocation=identities[c['userd_memory']]))
 masks=[dict(allocation=pre.gpu_binding(va,width)[0],offset=pre.gpu_binding(va,width)[1],bytes=width)
        for va,width in sorted(releases.items())]
 for c in contracts.values():
  c['allocation'],c['offset']=pre.gpu_binding(c['va'],c['width'])
 submissions=[]
 for s in stream['setups']+stream['launches']:
  assert len(s['entries'])==1 and 'completion' in s,'multi-entry publication not yet admitted by the native adapter'
  c=dict(s['completion']);c['allocation'],c['offset']=pre.gpu_binding(c['va'],16)
  masks.append(dict(allocation=c['allocation'],offset=c['offset'],bytes=16))
  e=s['entries'][0];allocation,offset=pre.gpu_binding(e['address'],len(bytes.fromhex(e['bytes'])))
  chunks=[dict(allocation=identities[w['memory']],offset=w['offset'],source=w['source'],bytes=w['bytes']) for w in s['writes']]
  submissions.append(dict(seq=s['seq'],channel=s['channel'],setup=s in stream['setups'],
      allocation=allocation,offset=offset,push=e['bytes'],entry=e['entry'],completion=c,chunks=chunks))
 reference=None
 if kind:
  n=after['info'][37]
  reference=dict(ids=post.cpu(info[12],n*4).hex(),probabilities=post.cpu(info[13],n*4).hex(),
                 use='component qualification only; never restored into serving buffers')
 output=dict(format='modelos-strata-mtp-template-v1',kind=a.kind,rows=a.rows,
     before=before['checkpoint'],after=after['checkpoint'],protocol=info,
     qmds=len(seen),contracts=list(contracts.values()),bindings=bindings,
     channels=channels,masks=masks,submissions=submissions,reference=reference,
     boundary='opaque production MTP transaction admission; no native execution, HTTP, TCP or request-token result')
 a.out.mkdir(parents=True,exist_ok=True)
 (a.out/(stem+'-component.json')).write_text(json.dumps(output,indent=2)+'\n')
 print('STRATA_MTP_ADMITTED',stem,len(seen),'QMDs',len(contracts),'observed completion contracts; metadata only',flush=True)
