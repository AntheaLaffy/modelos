# SPDX-License-Identifier: MIT
"""Retain the hybrid schema in the sole native Image's CPU-readable directory.

Only the existing directory tail/header/manifest changes. Model tensor,
rotary and program bytes keep their original extents. Small preparation
receipts precede invalidation; the valid common header is published last.
"""
import argparse
import copy
import json
import os
from pathlib import Path
from models.qwen3_5.image import HEADER,META_NAME
from kernels.capture.image import native_descriptor,native_image
from kernels.capture.image.metadata import producer_commit
from tools.paths import paths,build_locks

def prepare(directory):
    directory=Path(directory);old=json.loads((directory/'image.json').read_text());meta=old['hybrid_metadata']
    with (directory/'image.bin').open('rb') as stream:
        native_descriptor.read_published(old,stream);stream.seek(meta['offset']);schema=stream.read(meta['bytes'])
    fields=HEADER.unpack_from(schema)
    if fields[0]!=b'MOSHYB01' or fields[1] not in (1,2) or fields[2]!=HEADER.size or fields[3]!=len(schema):raise ValueError('Invalid original hybrid metadata')
    new=copy.deepcopy(old);rows=[r for r in new['layout']['tensors'] if r['name']==META_NAME]
    if len(rows)!=1 or rows[0]['offset']!=meta['offset'] or rows[0]['bytes']!=len(schema):raise ValueError('Hybrid metadata span differs from its directory')
    if 'inline_bytes' in rows[0]:raise ValueError('Hybrid inline schema is already published')
    rows[0]['inline_bytes']=schema.hex();new['hybrid_metadata']['inline_bytes']=len(schema);new['producer_commit']=producer_commit()
    body=native_image.align(new['layout']['programs_offset']+new['layout']['programs_bytes']);base=dict(new,layout=dict(new['layout'],bytes=body))
    page,data,info=native_descriptor.publication(base,native_image.transport_header(base))
    if info['offset']!=old['runtime_descriptor']['offset']:raise ValueError('Inline data moves the program or directory bank')
    new['layout']['bytes']=info['image_bytes'];new['payload']['bytes']=info['image_bytes'];new['runtime_descriptor']['bytes']=info['bytes']
    new['boundary']='Original model weight/program banks and explicit CPU-readable opaque metadata in the same native v3 Image; no GPU activation/inference qualification'
    report=dict(format='modelos-qwen35-inline-input-v1',image=str(directory/'image.bin'),old_image_bytes=old['payload']['bytes'],image_bytes=info['image_bytes'],
        directory_offset=info['offset'],old_directory_bytes=old['runtime_descriptor']['bytes'],directory_bytes=info['bytes'],inline_bytes=len(schema),
        boundary='Only same-Image directory/header/manifest update; original model weight/rotary/program bytes and offsets remain; no GPU upload/activation/inference')
    return new,page,data,schema,report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    with build_locks(paths['build'],exclusive=not a.dry_run):
        manifest,page,data,schema,report=prepare(a.directory);a.receipt.mkdir(exist_ok=False)
        for name,blob in [('header.bin',page),('directory.bin',data),('schema.bin',schema)]: (a.receipt/name).write_bytes(blob)
        (a.receipt/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(a.receipt/'plan.json').write_text(json.dumps(report,indent=2)+'\n')
        if not a.dry_run:
            with (a.directory/'image.bin').open('r+b') as stream:
                stream.seek(0);stream.write(bytes(8));stream.flush();os.fsync(stream.fileno())
                stream.seek(report['directory_offset']);stream.write(data);stream.write(bytes(report['image_bytes']-stream.tell()));stream.truncate(report['image_bytes'])
                stream.flush();os.fsync(stream.fileno());stream.seek(0);stream.write(page);stream.flush();os.fsync(stream.fileno())
                native_descriptor.read_published(manifest,stream)
            (a.directory/'image.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(json.dumps(dict(report,published=not a.dry_run)))

if __name__=='__main__':main()
