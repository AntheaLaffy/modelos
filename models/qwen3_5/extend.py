# SPDX-License-Identifier: MIT
"""Append address-free compiled facts inside the sole hybrid Image's padding.

Preserve model weight/program bytes and bank offsets. Both existing build writer
leases exclude readers. Small plan/metadata receipts are retained before the
header is invalidated, and the valid common v3 header is published last.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import struct
from models.qwen3_5.image import HEADER,TEMPLATE,META_NAME
from models.qwen3_5.specializations import HEADER as SPEC_HEADER,RECORD,OPS
from kernels.capture.image import native_descriptor,native_image
from kernels.capture.image.metadata import producer_commit
from tools.paths import paths,build_locks

def prepare(directory,bank):
    directory=Path(directory);bank=Path(bank);raw=bank.read_bytes()
    if len(raw)<SPEC_HEADER.size:raise ValueError('Truncated compiled facts')
    magic,version,count=SPEC_HEADER.unpack_from(raw)
    if magic!=b'MOSSPC01' or version!=1 or len(raw)!=SPEC_HEADER.size+count*RECORD.size:raise ValueError('Invalid compiled facts')
    manifest=json.loads((directory/'image.json').read_text());layout=manifest['layout'];meta=manifest['hybrid_metadata']
    kernel_ids={i for i,p in enumerate(layout['programs']) if not p.get('function_only',False)};seen=set()
    for i in range(count):
        op,program,*_=RECORD.unpack_from(raw,SPEC_HEADER.size+i*RECORD.size)
        if op>=len(OPS) or program not in kernel_ids or program in seen:raise ValueError('Compiled facts differ from Image Programs')
        seen.add(program)
    if seen!=kernel_ids:raise ValueError('Compiled facts omit an Image Program')
    with (directory/'image.bin').open('rb') as stream:
        native_descriptor.read_published(manifest,stream);stream.seek(meta['offset']);old=stream.read(meta['bytes'])
        h=HEADER.unpack_from(old)
        if h[:3]!=(b'MOSHYB01',1,HEADER.size) or h[3]!=len(old):raise ValueError('Expected existing version-one hybrid metadata')
        fields=h[4:];end=fields[15]+fields[14]*TEMPLATE.size
        for i in range(fields[14]):
            row=TEMPLATE.unpack_from(old,fields[15]+i*TEMPLATE.size);end=max(end,row[5]+row[6])
        if end!=len(old):raise ValueError('Unknown hybrid metadata tail')
        updated=bytearray(old+raw);struct.pack_into('<I',updated,8,2);struct.pack_into('<Q',updated,16,len(updated))
        limit=layout['weights_offset']+layout['weights_bytes']
        for t in layout['tensors']:
            if meta['offset']<t['offset']<limit:limit=t['offset']
        if meta['offset']+len(updated)>limit:raise ValueError('Compiled facts exceed existing metadata padding')
        stream.seek(meta['offset']+len(old));padding=stream.read(len(raw))
        if padding!=bytes(len(raw)):raise ValueError('Extension would replace non-padding bytes')
    new=copy.deepcopy(manifest);new['producer_commit']=producer_commit()
    tensors=[t for t in new['layout']['tensors'] if t['name']==META_NAME]
    if len(tensors)!=1 or tensors[0]['offset']!=meta['offset'] or tensors[0]['bytes']!=len(old):raise ValueError('Hybrid common span differs')
    tensors[0]['bytes']=len(updated);new['hybrid_metadata'].update(bytes=len(updated),compiled_records=count)
    if 'inline_bytes' in tensors[0]:
        tensors[0]['inline_bytes']=updated.hex();new['hybrid_metadata']['inline_bytes']=len(updated)
    new['inputs']['specializations']=str(bank.resolve())
    body_bytes=native_image.align(layout['programs_offset']+layout['programs_bytes']);base=dict(new,layout=dict(new['layout'],bytes=body_bytes))
    page,descriptor,info=native_descriptor.publication(base,native_image.transport_header(base))
    if info['offset']!=new['runtime_descriptor']['offset']:raise ValueError('Extension moves the common directory')
    new['layout']['bytes']=info['image_bytes'];new['payload']['bytes']=info['image_bytes'];new['runtime_descriptor']['bytes']=info['bytes']
    report=dict(format='modelos-qwen35-compiled-extension-v1',image=str(directory/'image.bin'),image_bytes=info['image_bytes'],metadata_offset=meta['offset'],
        old_metadata_bytes=len(old),metadata_bytes=len(updated),compiled_bytes=len(raw),compiled_records=count,padding_remaining=limit-meta['offset']-len(updated),
        boundary='Only private metadata and common tensor-span directory change in the sole Image; model weight/program bytes and bank offsets stay fixed; no GPU/inference qualification')
    return new,page,descriptor,bytes(updated),report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--receipt',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    with build_locks(paths['build'],exclusive=not a.dry_run):
        manifest,page,descriptor,schema,report=prepare(a.directory,a.bank)
        a.receipt.mkdir(exist_ok=False)
        for name,blob in [('header.bin',page),('directory.bin',descriptor),('schema.bin',schema)]: (a.receipt/name).write_bytes(blob)
        (a.receipt/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(a.receipt/'plan.json').write_text(json.dumps(report,indent=2)+'\n')
        if not a.dry_run:
            with (a.directory/'image.bin').open('r+b') as stream:
                stream.seek(0);stream.write(bytes(8));stream.flush();os.fsync(stream.fileno())
                stream.seek(report['metadata_offset']);stream.write(schema)
                stream.seek(manifest['runtime_descriptor']['offset']);stream.write(descriptor)
                stream.write(bytes(report['image_bytes']-stream.tell()));stream.truncate(report['image_bytes'])
                stream.flush();os.fsync(stream.fileno())
                stream.seek(0);stream.write(page);stream.flush();os.fsync(stream.fileno())
                native_descriptor.read_published(manifest,stream)
            (a.directory/'image.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps(dict(report,published=not a.dry_run)))

if __name__=='__main__':main()
