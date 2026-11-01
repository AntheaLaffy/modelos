#!/usr/bin/env python3
"""Symbolize observed RM objects and submission data; expose unresolved state.

This emits a candidate image contract, not a claim that kernel replay passed.
Raw addresses and handles needed to check reversibility stay in the raw run's
witness.json. Never infer semantic irrelevance from an absent graph edge.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct
from decode import records,inspect

REGISTERS=(13,14,12,11,15,10,9,8,0,1,2,3,4,5,6,7)

def store_value(data):
    if len(data)!=240 or struct.unpack_from('<I',data,232)[0]!=1:
        raise ValueError('incomplete x86 store record')
    registers=struct.unpack_from('<23Q',data,32)
    code=data[216:232];i=0;rex=0;small=False
    while code[i] in (0x66,0x67) or 0x40<=code[i]<=0x4f:
        if code[i]==0x66:small=True
        if 0x40<=code[i]<=0x4f:rex=code[i]
        i+=1
    opcode=code[i];i+=1
    if opcode==0x0f and code[i]==0xc3:opcode=0x89;i+=1  # MOVNTI
    if opcode not in (0x88,0x89):
        raise ValueError(f'unsupported MMIO store opcode: {code.hex()}')
    modrm=code[i]
    if modrm>>6==3:
        raise ValueError('MMIO fault instruction has no memory destination')
    reg=((modrm>>3)&7)+(8 if rex&4 else 0)
    width=1 if opcode==0x88 else 8 if rex&8 else 2 if small else 4
    if width==1 and not rex and 4<=reg<8:
        value=registers[REGISTERS[reg-4]]>>8
    else:
        value=registers[REGISTERS[reg]]
    return width,value&((1<<(8*width))-1)

def u32(data,offset):return struct.unpack_from('<I',data,offset)[0]
def bits(data,hi,lo):return (int.from_bytes(data,'little')>>lo)&((1<<(hi-lo+1))-1)

def find_qmd(data,any_geometry=False):
    """Recognize SET_INLINE_QMD_ADDRESS_A/B + 96 words, not aligned copies."""
    at=-4
    while True:
        at=data.find(bytes.fromhex("c6206220"),at+4)
        if at<0 or at+396>len(data):break
        if at%4:continue
        header=u32(data,at)
        # Increasing packet, compute subchannel 1, method 0x318, 98 words.
        if header!=0x206220c6:
            continue
        qmd=data[at+12:at+396]
        if bits(qmd,471,468)!=5:
            continue
        if not any_geometry and tuple(bits(qmd,hi,lo) for hi,lo in ((1103,1088),(1119,1104),(1127,1120)))!=(32,1,1):
            continue
        if not any_geometry and tuple(bits(qmd,hi,lo) for hi,lo in ((1279,1248),(1295,1280),(1327,1312)))!=(1,1,1):
            continue
        address=(((u32(data,at+4)&0x1ff)<<32)|u32(data,at+8))<<8
        yield at,qmd,address

def main(raw,output):
    raw=Path(raw);output=Path(output)
    calls={};maps={};objects={};object_values={};phase=None;stores=[];qmds=[]
    scalar_values={};witness={};phases=[]
    for r in records(raw):
        k=r['kind'];seq=r['seq'];data=r['data']
        if k==1:
            calls[seq]={'seq':seq,'device':data.decode(),'request':r['b'],
                        'command':r['b']&255,'input':{},'output':{}}
        elif k in (11,12):
            calls[seq]['input' if k==11 else 'output'][r['c']]={'address':r['a'],'data':data}
        elif k==2:
            calls[seq]['return']=r['result'];calls[seq]['errno']=r['error']
            call=calls[seq];top=call['output'].get(0,{}).get('data',b'')
            if call['command']==0x2b and len(top) in (32,48) and u32(top,len(top)-8 if len(top)==48 else 28)==0:
                client,parent,value,cls=struct.unpack_from('<4I',top)
                if value:
                    name=f'h{len(objects)}';object_values[value]=name
                    objects[name]={'class':cls,'allocation_call':seq,'parent_raw':parent,'client_raw':client}
                    witness[name]=value
            if call['command']==0x2a and len(top)==32 and u32(top,28)==0:
                body=call['output'].get(3,{}).get('data',b'')
                if u32(top,8)==0xc36f0108 and len(body)==4:
                    obj=u32(top,4);name=f'work_token_{object_values.get(obj,hex(obj))}'
                    scalar_values[u32(body,0)]=name
                    witness[name]=u32(body,0)
        elif k==5:
            prot,flags,fd,_,offset=struct.unpack('<iiiiQ',data)
            name=f'map{r["c"]}'
            maps[r['c']]={'symbol':name,'bytes':r['b'],'prot':prot,'flags':flags,
                         'fd':fd,'offset':offset,'raw_address':r['a']}
            witness[name]=r['a']
        elif k==7:
            phase=data.decode();phases.append({'seq':seq,'name':phase})
        elif k==14:
            width,value=store_value(data)
            stores.append({'seq':seq,'phase':phase,'mapping':r['b'],'address_raw':r['a'],
                           'width':width,'raw_value':value})
        elif k==8 and phase=='persistent-launched-idle':
            for at,qmd,address in find_qmd(data):
                qmds.append({'mapping':r['b'],'packet_offset':r['c']+at,
                             'descriptor_address':address,'raw':qmd})
    for obj in objects.values():
        obj['parent']=object_values.get(obj.pop('parent_raw'),None)
        obj['client']=object_values.get(obj.pop('client_raw'),None)

    unresolved=[];program=[]
    for call in calls.values():
        args={'seq':call['seq'],'device':call['device'],'command':call['command'],
              'request':call['request'],'return':call.get('return'),'errno':call.get('errno')}
        top=call['input'].get(0,{}).get('data',b'')
        if call['command'] in (0x2b,0x2a,0x29,0x4e,0x4f,0x57,0x58) and len(top)>=8:
            args['client']=object_values.get(u32(top,0),'null' if not u32(top,0) else 'unresolved')
        if call['command']==0x2a and len(top)==32:
            args['object']=object_values.get(u32(top,4),'unresolved')
            args['control']=u32(top,8)
        buffers=[]
        for direction in ('input','output'):
            for role,buffer in call[direction].items():
                blob=bytearray(buffer['data']);patches=[]
                # Typed outer headers only. Opaque SDK bodies are retained by
                # hash until their fields receive schemas, not blindly patched.
                offsets=range(0,12,4) if role==0 and call['command'] in (0x2b,0x29,0x4e,0x4f) else range(0,8,4) if role==0 and call['command']==0x2a else ()
                for offset in offsets:
                    if offset+4<=len(blob) and (value:=u32(blob,offset)) in object_values:
                        patches.append({'offset':offset,'width':4,'symbol':object_values[value]})
                        blob[offset:offset+4]=bytes(4)
                pointer_offsets=(16,24) if role==0 and call['command']==0x2b and len(blob)==48 else (16,) if role==0 and call['command']==0x2a and len(blob)==32 else ()
                for offset in pointer_offsets:
                    value=struct.unpack_from('<Q',blob,offset)[0]
                    if not value:continue
                    target=next((f'buffer_{call["seq"]}_{other_role}' for other_role,b in call[direction].items() if other_role!=0 and b['address']==value),None)
                    if target:
                        patches.append({'offset':offset,'width':8,'symbol':target});blob[offset:offset+8]=bytes(8)
                    else:unresolved.append({'call':call['seq'],'role':role,'field_offset':offset,'reason':'unknown pointee schema'})
                entry={'symbol':f'buffer_{call["seq"]}_{role}',
                       'direction':direction,'role':role,'bytes':len(blob),
                       'sha256':hashlib.sha256(buffer['data']).hexdigest(),'relocations':patches}
                if role==0:entry['hex']=blob.hex()
                else:entry['opaque_body_requires_schema']=True
                buffers.append(entry)
        args['buffers']=buffers;program.append(args)
    doorbells=[]
    for store in stores:
        mapping=maps[store['mapping']];value=store['raw_value'];symbol=scalar_values.get(value)
        if not symbol:unresolved.append({'store':store['seq'],'reason':'doorbell value has no work-token producer'})
        doorbells.append({'seq':store['seq'],'mapping':mapping['symbol'],
                          'offset':store['address_raw']-mapping['raw_address'],
                          'width':store['width'],'value_symbol':symbol})
    launch=None
    if len(qmds)==1:
        qmd=qmds[0];image=bytearray(qmd['raw']);relocations=[]
        # Address fields from tinygrad's pinned nv_615.py QMDv5 definitions.
        address_fields=[('program',1055,1024,1076,1056,4),
                        ('release0',511,480,536,512,0),('program_prefetch',1919,1888,1936,1920,8)]
        address_fields += [(f'constant{i}',1375+i*64,1344+i*64,1394+i*64,1376+i*64,6) for i in range(8)]
        number=int.from_bytes(image,'little')
        for name,hi,lo,hi2,lo2,shift in address_fields:
            value=(bits(image,hi,lo)|(bits(image,hi2,lo2)<<(hi-lo+1)))<<shift
            if not value:continue
            symbol=f'gpu_{name}';witness[symbol]=value
            for a,b in ((hi,lo),(hi2,lo2)):number &= ~(((1<<(a-b+1))-1)<<b)
            relocations.append({'symbol':symbol,'lower':[hi,lo],'upper':[hi2,lo2],'shift':shift})
        witness['gpu_qmd']=qmd['descriptor_address']
        launch={'format':'NVCEC0 QMDv5, 384-byte inline descriptor',
                'source_mapping':maps[qmd['mapping']]['symbol'],
                'source_packet_offset':qmd['packet_offset'],
                'descriptor_symbol':'gpu_qmd','hex':number.to_bytes(384,'little').hex(),
                'address_relocations':relocations,'grid':[1,1,1],'block':[32,1,1]}
        # Check that every normalized address can be restored exactly.
        restored=number
        for rel in relocations:
            value=witness[rel['symbol']]>>rel['shift'];hi,lo=rel['lower'];hi2,lo2=rel['upper']
            restored |= (value&((1<<(hi-lo+1))-1))<<lo
            restored |= (value>>(hi-lo+1))<<lo2
        assert restored.to_bytes(384,'little')==qmd['raw']
    else:unresolved.append({'reason':'persistent inline QMD not unique','candidates':len(qmds)})
    clean_maps=[]
    for mapping in maps.values():
        clean_maps.append({k:v for k,v in mapping.items() if k!='raw_address'})
    result={'format':1,'replay_ready':False,
            'status':'candidate; opaque alloc/control bodies and memory dependencies still require schemas and replay validation',
            'raw_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'target':{'gpu':'RTX 5090','sm':120,'driver':'615.78.08'},
            'objects':objects,'mappings':clean_maps,'phases':phases,'ioctls':program,
            'doorbell_writes':doorbells,'launch_descriptor':launch,
            'unresolved':unresolved,'opaque_body_count':sum(b.get('opaque_body_requires_schema',False) for c in program for b in c['buffers'])}
    output.write_text(json.dumps(result,indent=2)+'\n')
    (raw.parent/'witness.json').write_text(json.dumps(witness,indent=2)+'\n')
    print(json.dumps({'objects':len(objects),'calls':len(program),'mappings':len(maps),
                      'doorbells':len(doorbells),'qmd_candidates':len(qmds),
                      'opaque_bodies':result['opaque_body_count'],'unresolved':len(unresolved)},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw');parser.add_argument('output')
    options=parser.parse_args();main(options.raw,options.output)
