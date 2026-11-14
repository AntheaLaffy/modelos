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


def _opened(path):
    """A cache inode with an active reader cannot be repurposed."""
    own=os.getpid();wanted=path.stat()
    for process in Path('/proc').iterdir():
        if not process.name.isdigit() or int(process.name)==own:continue
        try:descriptors=list((process/'fd').iterdir())
        except (FileNotFoundError,PermissionError):continue
        for descriptor in descriptors:
            try:state=descriptor.stat()
            except (FileNotFoundError,PermissionError):continue
            if (state.st_dev,state.st_ino)==(wanted.st_dev,wanted.st_ino):return True
    return False


def mirror(source,target,base):
    """Refresh only a container's tail in the existing local data mirror.

    Caller holds the mirror lock and the canonical Image read lease. A cached
    original prefix may move here only with one link and no active readers.
    Raw inputs and job outputs are never candidates for this cache migration.
    """
    import shutil
    source,target,base=map(Path,(source,target,base))
    if not source.is_file():return False
    with source.open('rb') as f:header=f.read(512)
    if len(header)!=512 or header[:8]!=b'MOSFLC01':return False
    h=HEADER.unpack_from(header)
    saved=bytearray(header);struct.pack_into('<I',saved,72,0)
    if h[1:3]!=(1,512) or h[3]!=source.stat().st_size or zlib.crc32(saved)!=h[-1]:
        raise ValueError('Invalid local model container header')
    report=json.loads(source.with_suffix('.json').read_text());prefix=report['prefix']
    if h[4]!=prefix['bytes']:raise ValueError('Model prefix identity differs from container')
    cached=target.with_suffix('.prefix.json');old=json.loads(cached.read_text()) if cached.exists() else {}
    seed=None
    if target.exists() and old.get('prefix')==prefix and target.stat().st_size>=h[4] and target.stat().st_nlink==1:
        seed=target
    else:
        origin=base/Path(prefix['path']).relative_to('/')
        if origin.exists():
            state=origin.stat()
            if (state.st_size,state.st_mtime_ns)==(prefix['bytes'],prefix['modified_ns']) and state.st_nlink==1:
                seed=origin
    if seed is None:return False
    target.parent.mkdir(parents=True,exist_ok=True)
    # This is the real incremental allocation, not the shared weight prefix.
    needed=h[3]-h[4]
    if shutil.disk_usage(target.parent).free<needed:
        raise ValueError(f'Local model tail needs {needed} free bytes')
    held=target.with_name(target.name+'.refresh')
    if held.exists():raise ValueError('Previous model mirror refresh needs retirement')
    os.replace(seed,held)
    if _opened(held):
        os.replace(held,seed)
        raise ValueError('Local model prefix is still borrowed by a reader')
    try:
        with source.open('rb') as src,held.open('r+b') as out:
            src.seek(h[4]);out.seek(h[4])
            while block:=src.read(4<<20):out.write(block)
            out.truncate(h[3]);out.seek(0);out.write(header);out.flush();os.fsync(out.fileno())
        os.replace(held,target)
    except BaseException:
        # A seed's weight bytes were untouched. Restore its original cache
        # shape if a tail write fails, rather than mislabel a changed prefix.
        if seed!=target:
            with Path(prefix['path']).open('rb') as src,held.open('r+b') as out:
                out.seek(0);out.write(src.read(512));out.truncate(h[4]);out.flush();os.fsync(out.fileno())
            os.utime(held,ns=(prefix['modified_ns'],prefix['modified_ns']))
        if held.exists():os.replace(held,seed)
        raise
    next_meta=cached.with_suffix('.next');next_meta.write_text(json.dumps(dict(prefix=prefix))+'\n');next_meta.replace(cached)
    current=source.stat();os.utime(target,ns=(current.st_atime_ns,current.st_mtime_ns))
    print(f'FLASH_MODEL_LOCAL_MIRROR prefix_reused=1 tail_bytes={needed}',flush=True)
    return True
