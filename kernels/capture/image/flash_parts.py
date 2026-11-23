"""Keep original Flash weights readonly; publish only its small cold parts."""
import json
import os
from pathlib import Path
import struct
import zlib

HEADER=struct.Struct('<8sII6Q3I')
LOCATOR=struct.Struct('<8sQQII')

def source_identity(pack):
    state=pack.stat()
    return dict(path=str(pack.resolve()),bytes=state.st_size,device=state.st_dev,
                inode=state.st_ino,modified_ns=state.st_mtime_ns)

def source_catalog(initializer,source_bytes):
    size=initializer.stat().st_size
    with initializer.open('rb') as stream:
        stream.seek(size-LOCATOR.size);magic,root,extent,version,reserved=LOCATOR.unpack(stream.read(LOCATOR.size))
        if magic!=b'MOSFLEND' or version!=1 or reserved or root+extent>size-32 or extent<112:
            raise ValueError('Missing Flash Image directory')
        stream.seek(root);header=stream.read(112)
        if struct.unpack_from('<8sII',header)!=(b'MOSFLS01',11,112):
            raise ValueError('Unsupported Flash Image directory')
        catalogue=struct.unpack_from('<I',header,96)[0]
        if not catalogue or catalogue+16>extent:raise ValueError('Missing model source catalogue')
        stream.seek(root+catalogue);at,count=struct.unpack('<QQ',stream.read(16))
        if count<128 or at+count>root:raise ValueError('Foreign model source catalogue')
        stream.seek(at);h=struct.unpack('<8sII3Q2I2Q64s',stream.read(128))
        if h[:3]!=(b'MOSCAT02',2,128) or h[3]!=count or h[4]!=source_bytes or h[8]+24*h[6]>count:
            raise ValueError('Model catalogue differs from original pack geometry')
        stream.seek(at+h[8])
        for _ in range(h[6]):
            logical,physical,bytes_=struct.unpack('<QQQ',stream.read(24))
            if not bytes_ or physical>source_bytes or bytes_>source_bytes-physical:
                raise ValueError('Model source exceeds its original pack')

def copy_part(source,output):
    crc=0;copied=0
    with source.open('rb') as stream:
        while block:=stream.read(4<<20):
            output.write(block);crc=zlib.crc32(block,crc);copied+=len(block)
    return copied,crc

def prepare(pack,programs,initializer,directory):
    pack,initializer,directory=map(Path,(pack,initializer,directory))
    programs=Path(programs) if programs is not None else None
    original=source_identity(pack);code=programs.stat().st_size if programs is not None else 0;data=initializer.stat().st_size
    if not original['bytes'] or original['bytes']%512 or code%512 or not data or data%512:
        raise ValueError('Flash model disk parts must be complete sector extents')
    source_catalog(initializer,original['bytes'])
    directory.mkdir(parents=True,exist_ok=True)
    disk=directory/'flash-parts.raw'
    if disk.resolve() in {p.resolve() for p in (pack,programs,initializer) if p is not None}:
        raise ValueError('Model parts must not overwrite their original inputs')
    # Retire only our previous derived weight copy, before publishing its small
    # replacement. The canonical builder owns EX and excludes all Image readers.
    legacy=directory/'flash.raw'
    if legacy.exists():
        if legacy.resolve()==pack.resolve():raise ValueError('Original pack is not a disposable copy')
        with legacy.open('rb') as stream:magic=stream.read(8)
        if magic!=b'MOSFLC01':raise ValueError('Unknown old Flash build output')
        allocated=legacy.stat().st_blocks*512;legacy.unlink()
        (directory/'flash.json').unlink(missing_ok=True)
        print(f'FLASH_WEIGHT_COPY_RETIRED path={legacy} allocated_bytes={allocated}',flush=True)
    rows={};offset=512
    with disk.open('wb') as stream:
        stream.write(bytes(512))
        for kind,source,size in ((7,programs,code),(8,initializer,data)):
            copied,crc=copy_part(source,stream) if size else (0,0)
            if copied!=size:raise ValueError('Cold part changed during publication')
            rows[str(kind)]=dict(offset=offset,bytes=copied,crc32=crc);offset+=copied
        if original!=source_identity(pack):raise ValueError('Original pack changed during parts publication')
        header=bytearray(512)
        HEADER.pack_into(header,0,b'MOSFLC01',2,512,offset,original['bytes'],
            rows['7']['offset'],code,rows['8']['offset'],data,rows['7']['crc32'],rows['8']['crc32'],0)
        struct.pack_into('<I',header,72,zlib.crc32(header))
        stream.flush();os.fsync(stream.fileno());stream.seek(0);stream.write(header);stream.flush();os.fsync(stream.fileno())
    report=dict(path=str(disk.resolve()),bytes=offset,parts=rows,weights=original,
                boundary='only original cold Program/init bytes; no weight copy or catalogue rewrite')
    receipt=directory/'flash-parts.json';pending=receipt.with_suffix('.next')
    pending.write_text(json.dumps(report,indent=2)+'\n');pending.replace(receipt)
    print(f'FLASH_MODEL_PARTS bytes={offset} original_weight_bytes={original["bytes"]} weight_copy_bytes=0',flush=True)
    return report


def model_identity(parts):
    """Read only the opaque Image identity, never its weights or module bodies."""
    span=parts['parts']['8'];base=span['offset'];size=span['bytes']
    with Path(parts['path']).open('rb') as stream:
        stream.seek(base+size-LOCATOR.size);magic,root,extent,version,reserved=LOCATOR.unpack(stream.read(LOCATOR.size))
        if magic!=b'MOSFLEND' or version!=1 or reserved or root+extent>size-32 or extent<112:raise ValueError('Invalid Graph Image directory')
        stream.seek(base+root);header=stream.read(112)
        if struct.unpack_from('<8sII',header)!=(b'MOSFLS01',11,112):raise ValueError('Unknown Graph Image version')
        key,context,vocab,name=struct.unpack_from('<QQII',header,24)
        if not key or not context or not vocab or name>=extent:raise ValueError('Missing Graph Image identity')
        stream.seek(base+root+name);name_bytes=bytearray()
        for _ in range(extent-name):
            value=stream.read(1)
            if value==b'\0':break
            if not value:raise ValueError('Truncated Graph Image name')
            name_bytes+=value
        else:raise ValueError('Unterminated Graph Image name')
        if not name_bytes:raise ValueError('Empty Graph Image name')
    return dict(key=key,name=name_bytes.decode('utf-8'),context=context,vocab=vocab)
