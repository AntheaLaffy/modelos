# SPDX-License-Identifier: MIT
"""Publish unchanged SGLang chain acceptance in the sole native Image.

The caller supplies a CUBIN compiled by explicit instantiation of eagle.cuh;
no serving shape, model tensor or launch recording is changed here.
"""
import argparse,copy,json,os
from pathlib import Path
from kernels.capture.image import native_image,native_descriptor
from kernels.capture.recording.inventory import elf_sections,parameter_layout
from tools.paths import paths,build_locks

ENTRY='_ZN6sglang11speculative16VerifyTreeGreedyIllEEvPT_S3_S3_PT0_S5_S5_S5_S5_jjj'
ROLE='speculative/greedy64'

def publish(directory,module):
    directory,module=Path(directory),Path(module).resolve()
    blob=module.read_bytes()
    if parameter_layout(elf_sections(module)[0],ENTRY)!=[(i,i*8,8)for i in range(8)]+[(i,64+(i-8)*4,4)for i in range(8,11)]:
        raise ValueError('Original SGLang acceptance ABI differs')
    old=json.loads((directory/'image.json').read_text())
    with(directory/'image.bin').open('r+b')as stream:
        native_descriptor.read_published(old,stream)
        existing=next((p for p in old['layout']['programs']if p['role']==ROLE),None)
        if existing:
            stream.seek(existing['offset'])
            if stream.read(existing['bytes'])==blob:return dict(changed=False,bytes=len(blob))
            raise ValueError('Acceptance module already published with different bytes')
        new=copy.deepcopy(old);layout=new['layout']
        at=native_image.align(layout['programs_offset']+layout['programs_bytes'])
        layout['programs'].append(dict(role=ROLE,entry=ENTRY,offset=at,bytes=len(blob),
            module_index=max(p.get('module_index',0)for p in layout['programs'])+1,
            origin='sglang/speculative/eagle.cuh',function_only=False))
        layout['programs_bytes']=native_image.align(at+len(blob))-layout['programs_offset']
        layout['bytes']=layout['programs_offset']+layout['programs_bytes']
        new['inputs'].setdefault('program_sources',[]).append(dict(entry=ENTRY,module=str(module)))
        page,descriptor,info=native_descriptor.publication(new,native_image.transport_header(new))
        layout['bytes']=info['image_bytes'];new['payload']['bytes']=info['image_bytes']
        new['runtime_descriptor'].update(offset=info['offset'],bytes=info['bytes'])
        inode=os.fstat(stream.fileno()).st_ino
        stream.seek(0);stream.write(bytes(8));stream.flush();os.fsync(stream.fileno())
        stream.seek(at);stream.write(blob)
        stream.seek(info['offset']);stream.write(descriptor);stream.truncate(info['image_bytes'])
        stream.flush();os.fsync(stream.fileno())
        stream.seek(0);stream.write(page);stream.flush();os.fsync(stream.fileno())
        native_descriptor.read_published(new,stream)
    (directory/'image.json').write_text(json.dumps(new,indent=2)+'\n')
    return dict(changed=True,offset=at,bytes=len(blob),inode=inode,image_bytes=info['image_bytes'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path);p.add_argument('module',type=Path)
    p.add_argument('--receipt',type=Path,required=True);a=p.parse_args()
    with build_locks(paths['build'],exclusive=True):result=publish(a.directory,a.module)
    a.receipt.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
