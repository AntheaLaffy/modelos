"""One Flash model-data disk: original sparse weights, Programs and initializer.

Only derived build storage is mutated. The original pack and produced parts
remain immutable. Existing logical/physical weight extents do not move.
"""
import errno
import json
import os
from pathlib import Path
import struct
import zlib

HEADER=struct.Struct('<8sII6Q3I')
LOCATOR=struct.Struct('<8sQQII')


def identity(path):
    s=path.stat()
    return dict(path=str(path.resolve()),device=s.st_dev,inode=s.st_ino,bytes=s.st_size,modified_ns=s.st_mtime_ns)


def copy_prefix(source,target,size):
    """Copy model bytes once, preserving sparse holes when the FS exposes them."""
    target.truncate(size);at=0;copied=0;next_report=2<<30
    while at<size:
        try:
            begin=os.lseek(source.fileno(),at,os.SEEK_DATA)
            end=min(size,os.lseek(source.fileno(),begin,os.SEEK_HOLE))
        except OSError as e:
            if e.errno==errno.ENXIO:break
            if e.errno not in (errno.EINVAL,errno.ENOTSUP):raise
            begin,end=at,size
        source.seek(begin);target.seek(begin);remaining=end-begin
        while remaining:
            block=source.read(min(4<<20,remaining))
            if not block:raise ValueError('Truncated original model pack')
            target.write(block);remaining-=len(block);copied+=len(block)
            if copied>=next_report:
                print(f'FLASH_MODEL_PREFIX_COPY copied_bytes={copied} source_bytes={size}',flush=True);next_report=copied+(2<<30)
        at=end


def capacity_patch(initializer,source_bytes,capacity):
    """Rebase only this derived disk's capacity; original extents stay exact."""
    size=initializer.stat().st_size
    with initializer.open('rb') as f:
        f.seek(size-LOCATOR.size);magic,root,extent,version,reserved=LOCATOR.unpack(f.read(LOCATOR.size))
        if magic!=b'MOSFLEND' or version!=1 or reserved or root+extent>size-32 or extent<112:
            raise ValueError('Missing Flash Image directory')
        f.seek(root);header=f.read(112)
        if struct.unpack_from('<8sII',header)!=(b'MOSFLS01',11,112):
            raise ValueError('Unsupported Flash Image directory')
        catalog=struct.unpack_from('<I',header,96)[0]
        if not catalog or catalog+16>extent:raise ValueError('Missing model source catalogue')
        f.seek(root+catalog);at,count=struct.unpack('<QQ',f.read(16))
        if count<128 or at+count>root:raise ValueError('Foreign model source catalogue')
        f.seek(at);h=struct.unpack('<8sII3Q2I2Q64s',f.read(128))
        if h[:3]!=(b'MOSCAT02',2,128) or h[3]!=count or h[4]!=source_bytes or h[8]+24*h[6]>count:
            raise ValueError('Model catalogue differs from original pack geometry')
        f.seek(at+h[8])
        for _ in range(h[6]):
            logical,physical,n=struct.unpack('<QQQ',f.read(24))
            if physical<512 or not n or physical>source_bytes or n>source_bytes-physical:
                raise ValueError('Model source overlaps the container header or exceeds its prefix')
    return at+24,struct.pack('<Q',capacity)


def prepare(pack,programs,initializer,directory):
    pack,programs,initializer,directory=map(Path,(pack,programs,initializer,directory))
    directory.mkdir(parents=True,exist_ok=True)
    disk=directory/'flash.raw';receipt=directory/'flash.json'
    if disk.resolve() in {p.resolve() for p in (pack,programs,initializer)}:
        raise ValueError('Model container must not overwrite its original inputs')
    original=identity(pack);prefix=original['bytes']
    pr=programs.stat().st_size;init=initializer.stat().st_size
    if prefix<512 or prefix%512 or not pr or pr%512 or not init or init%512:
        raise ValueError('Flash model disk parts must be complete sector extents')
    start=prefix;init_at=start+pr;total=init_at+init
    patch_at,patch=capacity_patch(initializer,prefix,total)
    cached=json.loads(receipt.read_text()) if receipt.exists() else {}
    reused=bool(cached.get('prefix')==original and disk.exists() and disk.stat().st_size>=prefix)
    with disk.open('r+b' if disk.exists() else 'w+b') as out:
        if not reused:
            out.truncate(0)
            print(f'FLASH_MODEL_PREFIX_BEGIN source_bytes={prefix} destination={disk}',flush=True)
            with pack.open('rb') as source:copy_prefix(source,out,prefix)
            if original!=identity(pack):raise ValueError('Original pack changed while copying model data')
            out.flush();os.fsync(out.fileno())
            # A failed tail write does not invalidate the already copied prefix.
            pending=receipt.with_suffix('.next');pending.write_text(json.dumps(dict(prefix=original))+'\n');pending.replace(receipt)
        out.seek(0);out.write(bytes(512)) # Not publishable until both parts fence.
        rows={}
        for kind,path,offset in ((7,programs,start),(8,initializer,init_at)):
            crc=0;at=0;out.seek(offset)
            with path.open('rb') as source:
                while block:=source.read(4<<20):
                    if kind==8 and at<=patch_at<at+len(block):
                        block=block[:patch_at-at]+patch+block[patch_at-at+8:]
                    out.write(block);crc=zlib.crc32(block,crc);at+=len(block)
            if at!=path.stat().st_size:raise ValueError('Model part changed during container publication')
            rows[str(kind)]=dict(offset=offset,bytes=at,crc32=crc)
        out.truncate(total)
        header=bytearray(512)
        HEADER.pack_into(header,0,b'MOSFLC01',1,512,total,prefix,start,pr,init_at,init,rows['7']['crc32'],rows['8']['crc32'],0)
        struct.pack_into('<I',header,72,zlib.crc32(header))
        out.seek(0);out.write(header);out.flush();os.fsync(out.fileno())
    data=dict(prefix=original,path=str(disk.resolve()),bytes=total,source_bytes=prefix,parts=rows,
              replaced_path=str(pack.resolve()),prefix_reused=reused,boundary='derived model-data Image only; original pack and parts unchanged')
    pending=receipt.with_suffix('.next');pending.write_text(json.dumps(data,indent=2)+'\n');pending.replace(receipt)
    print(f'FLASH_MODEL_CONTAINER bytes={total} prefix_reused={int(reused)} external_parts=2',flush=True)
    return data

