#!/usr/bin/env python3
"""Inspect the framing and coverage of a raw L1 recording, without a GPU."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

HEADER=struct.Struct('<IIQQQQqII')

def records(path):
    with Path(path).open('rb') as stream:
        while True:
            position=stream.tell()
            raw=stream.read(HEADER.size)
            if not raw:
                return
            if len(raw)!=HEADER.size:
                raise ValueError(f'truncated record at {position}')
            magic,kind,seq,a,b,c,result,error,size=HEADER.unpack(raw)
            if magic!=0x31544c4d or size>1024*1024:
                raise ValueError(f'invalid header at {position}')
            data=stream.read(size)
            if len(data)!=size:
                raise ValueError(f'truncated payload at {position}')
            yield dict(position=position,kind=kind,seq=seq,a=a,b=b,c=c,
                       result=result,error=error,data=data)

def inspect(path):
    counts=Counter();calls={};maps=[];gaps=[];phases=[];snapshot_bytes=0
    for r in records(path):
        counts[r['kind']]+=1
        if r['kind']==1:
            calls[r['seq']]={'device':r['data'].decode(),'request':hex(r['b']),
                             'command':hex(r['b']&255),'buffers':{}}
        elif r['kind'] in (11,12):
            call=calls.get(r['seq'])
            if call is not None:
                key=('input' if r['kind']==11 else 'output')+f":{r['c']}"
                call['buffers'][key]={'bytes':len(r['data']),'sha256':hashlib.sha256(r['data']).hexdigest()}
                if r['c']==0 and call['command']=='0x2b' and len(r['data']) in (32,48):
                    call['root'],call['parent'],call['object'],call['class']=struct.unpack_from('<4I',r['data'])
        elif r['kind']==2:
            calls[r['seq']].update(result=r['result'],errno=r['error'])
        elif r['kind']==5:
            prot,flags,fd,_,offset=struct.unpack('<iiiiQ',r['data'])
            maps.append(dict(id=r['c'],address=hex(r['a']),bytes=r['b'],prot=prot,
                             flags=flags,fd=fd,offset=hex(offset),result=r['result']))
        elif r['kind']==7:
            phases.append(r['data'].decode())
        elif r['kind']==8:
            snapshot_bytes+=len(r['data'])
        elif r['kind']==9:
            gaps.append({k:v for k,v in r.items() if k!='data'})
    summary={'record_counts':dict(counts),'ioctl_calls':len(calls),
             'ioctl_return_records':counts[2],'buffer_capture_gaps':gaps,
             'phases':phases,'mappings':maps,'snapshot_bytes':snapshot_bytes,
             'ioctl_request_counts':dict(Counter((c['device']+':'+c['request']) for c in calls.values())),
             'alloc_classes':dict(Counter(hex(c['class']) for c in calls.values() if 'class' in c))}
    if len(calls)!=counts[2]:
        summary['incomplete_ioctl_calls']=True
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw')
    parser.add_argument('--output')
    args=parser.parse_args()
    summary=inspect(args.raw)
    text=json.dumps(summary,indent=2)+'\n'
    if args.output:
        Path(args.output).write_text(text)
    print(text)
