"""Compare ordered MMIO witnesses without treating them as replay semantics."""
import argparse,collections,hashlib,json,re,struct
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('left');p.add_argument('right');a=p.parse_args()
base=Path('/workspaces/traces/l2');h=struct.Struct('<QQQII')
def load(run):
 assert re.fullmatch('[a-z0-9-]+',run)
 reads=collections.Counter();writes=collections.defaultdict(collections.Counter);order=[];sha=hashlib.sha256();size=serial=0
 with (base/run/'tape.bin').open('rb') as f:
  while raw:=f.read(32):
   assert len(raw)==32
   seq,_,address,kind,n=h.unpack(raw);b=f.read(n);assert seq==serial+1 and len(b)==n
   serial=seq;size+=32+n;sha.update(raw);sha.update(b)
   if kind in(3,4):
    assert n in(1,2,4,8)
    if kind==3:reads[address]+=1
    else:writes[(address,n)][int.from_bytes(b,'little')]+=1;order.append((address,n))
 c=dict(x.split('=') for x in (base/run/'counters.txt').read_text().split());assert c['dropped']=='0' and c['frozen']=='1' and int(c['records'])==serial and int(c['bytes'])==size
 return dict(run=run,sha256=sha.hexdigest(),read_events=sum(reads.values()),read_offsets=len(reads),observed_offsets=len(set(reads)|{a for a,_ in writes}),non_pramin_observed_offsets=len({a for a in set(reads)|{a for a,_ in writes} if not 0x700000<=a<=0x7fffff}),write_events=len(order),write_offset_widths=len(writes),pramin_write_offset_widths=sum(0x700000<=a<=0x7fffff for a,_ in writes),pramin_read_offsets=sum(0x700000<=a<=0x7fffff for a in reads)),writes,order
left,x,xo=load(a.left);right,y,yo=load(a.right);rows=[]
for offset,width in sorted(x.keys()|y.keys()):
 xx=x[(offset,width)];yy=y[(offset,width)];same=set(xx)==set(yy)
 state='same_single_observed_value' if same and len(xx)==1 else 'same_multiple_observed_values' if same else 'different_or_missing_values'
 rows.append(dict(offset=hex(offset),width=width,left_count=sum(xx.values()),right_count=sum(yy.values()),left_unique=len(xx),right_unique=len(yy),classification=state,counts_equal=xx==yy,
 left_values=[dict(value=hex(v),count=n) for v,n in sorted(xx.items())],right_values=[dict(value=hex(v),count=n) for v,n in sorted(yy.items())]))
prefix=0
for u,v in zip(xo,yo):
 if u!=v:break
 prefix+=1
result=dict(left=left,right=right,same_write_offset_order=xo==yo,common_write_offset_prefix=prefix,offset_width_classes=dict(collections.Counter(c['classification'] for c in rows)),
 caveat='Observed value sets only. A repeated constant can still be an address or state-dependent command. Different write/poll counts and order need protocol rules, not replaying a fixed loop count. No reset or RM-free replay is qualified.',registers=rows)
out=base/f'mmio-diff-{a.left}-{a.right}.json';out.write_text(json.dumps(result,indent=2)+'\n');print(out);print(json.dumps({k:v for k,v in result.items() if k!='registers'},indent=2))
