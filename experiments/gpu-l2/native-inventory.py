"""Measure retained RM-origin named functions in linked native images.

This is a symbol-based lower bound, not source attribution for anonymous
rodata, assembly, padding, inlining, or the firmware. Exact artifacts must
already have been archived by native-measure.py.
"""
import argparse,json,subprocess
from pathlib import Path
from artifacts import materialize
p=argparse.ArgumentParser();p.add_argument('baseline');p.add_argument('candidate');a=p.parse_args()
root=Path('/workspaces/traces/l2/native')
def functions(path):
    out=[]
    for line in subprocess.check_output(['nm','-S','--defined-only',str(path)],text=True).splitlines():
        q=line.split()
        if len(q)==4 and q[2] in ('T','t') and int(q[1],16):out.append((q[3],int(q[0],16),int(q[1],16)))
    return out
def union_bytes(intervals):
    end=total=0
    for x,y in sorted(intervals):
        if y>end:total+=y-max(x,end);end=y
    return total
def inventory(tag):
    d=root/tag
    with materialize(d/'nvidia-core.o') as path:core={n for n,_,_ in functions(path)}
    with materialize(d/'vmlinux') as path:linked=[(n,x,s) for n,x,s in functions(path) if n in core]
    return dict(variant=tag,core_defined_function_names=len(core),linked_core_function_names=len({n for n,_,_ in linked}),
        linked_named_rm_text_bytes=union_bytes([(x,x+s) for _,x,s in linked]),
        caveat='Core-defined symbol names matched in final vmlinux; overlapping ranges counted once. Excludes unnamed or transformed code, data and firmware.'),linked
b,bs=inventory(a.baseline);c,cs=inventory(a.candidate)
old={n:s for n,_,s in bs};new={n:s for n,_,s in cs}
result=dict(baseline=b,candidate=c,removed_functions=sorted([dict(name=n,baseline_bytes=s) for n,s in old.items() if n not in new],key=lambda x:-x['baseline_bytes']),added_functions=sorted([dict(name=n,candidate_bytes=s) for n,s in new.items() if n not in old],key=lambda x:-x['candidate_bytes']),
 retained_named_text_fraction=c['linked_named_rm_text_bytes']/b['linked_named_rm_text_bytes'])
out=root/a.candidate/'rm-inventory.json';out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('removed_functions','added_functions')},indent=2))
print('REMOVED',len(result['removed_functions']),'ADDED',len(result['added_functions']))
