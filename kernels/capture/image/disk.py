# SPDX-License-Identifier: MIT
"""Publish one immutable MOSGPU01 disk with CRCs and atomic output."""

import json
import fcntl
from contextlib import ExitStack
import os
from pathlib import Path
from tools.paths import paths
import struct
import subprocess
import tempfile
import zlib


def prepare(output, directory, segments, arenas, reuse_only=False, *, external_native=None, external_natives=None, source_disks=None, external_parts=None, external_graphs=None, kernel=None):
    output, directory = Path(output), Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = output / "image.json"
    layout = [
        dict(
            kind=kind,
            physical=pa,
            bytes=path.stat().st_size,
            path=str(path.resolve()),
            modified_ns=path.stat().st_mtime_ns,
        )
        for kind, pa, path in segments
    ]
    if external_native is not None and external_natives is not None:
        raise ValueError('Name either the legacy model disk or the complete native catalogue')
    native_disks = list(external_natives) if external_natives is not None else ([external_native] if external_native else [])
    if native_disks:
        from kernels.capture.image.model_disk import device_index
        models = [r for r in layout if r['kind'] == 6]
        if len(models) != len(native_disks):
            raise ValueError('External native descriptor differs from the model disk')
        used = set()
        for model, disk in zip(models, native_disks):
            device = device_index(disk['device']) + 1
            if model['physical'] or model['path'] != disk['path'] or model['bytes'] != disk['bytes'] or device in used:
                raise ValueError('External native descriptor differs from the model disk')
            used.add(device)
            model['device'] = device
    source_disks = source_disks or {}
    if source_disks:
        from kernels.capture.image.model_disk import device_index
        for kind,disk in source_disks.items():
            rows=[r for r in layout if r['kind']==kind]
            if kind!=8 or len(rows)!=1 or Path(disk['path']).stat().st_size!=disk['bytes']:
                raise ValueError('Companion source disk differs from its Image descriptor')
            rows[0]['source_device']=device_index(disk['device'])+1
    external_parts=external_parts or {}
    if external_parts and (set(external_parts)!={7,8} or 8 not in source_disks):
        raise ValueError('External Flash Image needs both parts and its source identity')
    if external_parts:
        selected=source_disks[8]
        first=external_parts[7];second=external_parts[8]
        if any(first[k]!=second[k] for k in ('path','device','bytes','source')):
            raise ValueError('Flash parts must share their selected metadata disk')
    for kind,disk in external_parts.items():
        rows=[r for r in layout if r['kind']==kind]
        if kind not in (7,8) or len(rows)!=1:raise ValueError('Missing external Flash part')
        source=disk.get('source',{})
        if any(source.get(k)!=source_disks[8][k] for k in ('path','device','bytes')):
            raise ValueError('Flash parts must name the selected weight disk')
        if disk['device']==source['device'] or disk['path']==source['path'] or Path(disk['path']).stat().st_size!=disk['bytes']:
            raise ValueError('Flash metadata must use its separate bounded disk')
        row=rows[0];part=disk['part'];device=device_index(disk['device'])+1
        if row['path']==disk['path']:
            row['bytes']=part['bytes']
        if row['physical'] or part['bytes']!=row['bytes'] or not part['offset'] or part['offset']%512 or part['offset']+part['bytes']>disk['bytes']:
            raise ValueError('External Flash part differs from its model disk')
        row.update(device=device,component_sector=part['offset']//512,component_crc=part['crc32'])
    if external_graphs is not None:
        if external_parts or source_disks:raise ValueError('Use one graph descriptor interface')
        from kernels.capture.image.model_disk import device_index
        seen_paths=set();seen_devices={r['device'] for r in layout if r.get('device')};retained_sources={}
        for graph in external_graphs:
            part=graph['parts_disk'];source={k:graph[k] for k in ('path','device','bytes')}
            if any(part.get('source',{}).get(k)!=source[k] for k in source):raise ValueError('Graph source identity differs')
            device=device_index(part['device'])+1;origin=device_index(source['device'])+1
            if device==origin or device in seen_devices or part['path'] in seen_paths or part['path']==source['path']:
                raise ValueError('Graph disks must have distinct retained identities')
            if Path(source['path']).stat().st_size!=source['bytes'] or Path(part['path']).stat().st_size!=part['bytes']:
                raise ValueError('Graph disk capacity changed')
            source_identity=(str(Path(source['path']).resolve()),source['bytes'])
            if origin in seen_devices and retained_sources.get(origin)!=source_identity:raise ValueError('Graph source device names a different retained disk')
            retained_sources[origin]=source_identity
            seen_paths.add(part['path']);seen_devices.update((device,origin))
            intervals=[]
            for kind in (7,8):
                rows=[row for row in layout if row['kind']==kind and row['path']==str(Path(part['path']).resolve())]
                if len(rows)!=1:raise ValueError('Each graph part must have its own descriptor')
                row=rows[0];span=part['parts'][str(kind)];offset=span['offset'];size=span['bytes']
                if row['physical'] or offset<512 or offset%512 or size<0 or (size==0 and kind!=7) or offset+size>part['bytes']:
                    raise ValueError('Graph part exceeds its actual metadata disk')
                if size and any(start<end and offset<end and start<offset+size for start,end in intervals):raise ValueError('Graph parts overlap')
                intervals.append((offset,offset+size))
                row.update(device=device,bytes=size,source_device=origin if kind==8 else 0,
                           component_sector=offset//512,component_crc=span['crc32'])
        if sum(row['kind'] in (7,8) for row in layout)!=2*len(external_graphs):raise ValueError('Unbound graph descriptor')
    dynamic=external_graphs is not None
    arena_start=32+len(layout)*40 if dynamic else 344
    header_bytes=((arena_start+len(arenas)*24+511)//512)*512 if dynamic else 512
    if header_bytes>0xffffffff or len(layout)>0xffffffff or len(arenas)>0xffffffff:raise ValueError('Boot descriptor is too large')
    arenas = [list(a) for a in arenas]
    kernel_info=None
    if kernel is not None:
        kernel=Path(kernel).resolve();stat=kernel.stat()
        kernel_info=dict(path=str(kernel),bytes=stat.st_size,modified_ns=stat.st_mtime_ns)
    wrapped={}
    cached = json.loads(metadata.read_text()) if metadata.exists() else None
    old_disk = Path(cached.get("disk", output / "image.raw")) if cached else None
    keys = ("kind", "physical", "bytes", "path", "device", "source_device", "component_sector", "component_crc")
    reusable = (
        cached
        and cached.get("boot_kernel")==kernel_info
        and cached.get("dynamic",False)==dynamic
        and cached.get("arenas") == arenas
        and old_disk.is_file()
        and [{k: r.get(k) for k in keys} for r in cached["segments"]]
        == [{k: r.get(k) for k in keys} for r in layout]
    )
    if reusable:
        # Deterministic generators may rewrite identical bytes. Compare only
        # those changed timestamps against their existing immutable segment,
        # in bounded chunks; a changed byte still refuses code-only reuse.
        with old_disk.open("rb") as stored:
            for row, old in zip(layout, cached["segments"]):
                if row.get('device'):
                    continue  # Payload is read from its own disk at activation.
                if row["modified_ns"] == old.get("modified_ns"):
                    continue
                stored.seek(cached.get("payload_offset",0)+old["sector"]*512)
                remaining = row["bytes"]
                with Path(row["path"]).open("rb") as source:
                    while remaining:
                        block = source.read(min(4 << 20, remaining))
                        if not block or block != stored.read(len(block)):
                            reusable = False
                            break
                        remaining -= len(block)
                    if source.read(1):
                        reusable = False
                if not reusable:
                    break
    if reusable:
        disk = old_disk
        for row, old in zip(layout, cached["segments"]):
            row["sector"] = old["sector"]
        producer_commit = cached.get("producer_commit")
        wrapped={k:cached[k] for k in ("boot_format","payload_offset","payload_bytes","firmware_disk_bytes") if k in cached}
    else:
        if reuse_only:
            raise ValueError(
                "--code-only refused: missing or stale disk inputs; run ./modelos build"
            )
        header = bytearray(header_bytes)
        struct.pack_into(
            "<8sIIII", header, 0, b"MOSGPU01", 5 if dynamic else 4 if external_parts else 3 if source_disks else 2 if native_disks else 1, 0, len(layout), len(arenas)
        )
        if not dynamic and (len(layout) > 8 or len(arenas) > 6):
            raise ValueError("MOSGPU01 descriptor capacity exceeded")
        if dynamic:struct.pack_into('<II',header,24,header_bytes,40)
        record_start=32 if dynamic else 24
        producer_commit = subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(__file__).resolve().parents[3]),
                "rev-parse",
                "HEAD",
            ],
            text=True,
        ).strip()
        with tempfile.NamedTemporaryFile(
            dir=directory, prefix=".building-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(header)
                sector = header_bytes//512
                for index, row in enumerate(layout):
                    if row.get('device'):
                        struct.pack_into('<IIQQQII', header, record_start+index*40,
                            row['kind'], row['device'], 0, row['bytes'], row.get('component_sector',0), row.get('component_crc',0), row.get('source_device',0))
                        row['sector'] = row.get('component_sector',0)
                        continue
                    crc, copied = 0, 0
                    assert stream.tell() == sector * 512
                    with Path(row["path"]).open("rb") as source:
                        while chunk := source.read(4 << 20):
                            stream.write(chunk)
                            copied += len(chunk)
                            crc = zlib.crc32(chunk, crc)
                    if copied != row["bytes"]:
                        raise ValueError(
                            "Input length changed during build: " + row["path"]
                        )
                    stream.write(bytes((-row["bytes"]) % 512))
                    struct.pack_into(
                        "<IIQQQII",
                        header,
                        record_start + index * 40,
                        row["kind"],
                        0,
                        row["physical"],
                        row["bytes"],
                        sector,
                        crc,
                        row.get("source_device",0),
                    )
                    row["sector"] = sector
                    sector += (row["bytes"] + 511) // 512
                for index, (pa, size, kind) in enumerate(arenas):
                    struct.pack_into(
                        "<QQII", header, arena_start + index * 24, pa, size, kind, 0
                    )
                struct.pack_into("<I", header, 12, zlib.crc32(header))
                stream.seek(0)
                stream.write(header)
                stream.flush()
                os.fsync(stream.fileno())
                disk = directory / (
                    "image-" + temporary.name.removeprefix(".building-") + ".raw"
                )
                if kernel is None:
                    temporary.rename(disk)
                else:
                    # Only the bootable GPT is published. Raw MOSGPU01 is an
                    # unpublished transient build input and is retired below.
                    from kernels.capture.image.esp import prepare as prepare_efi
                    candidate=temporary.with_suffix(".efi-building")
                    try:
                        prepare_efi(kernel,candidate,temporary,metadata=wrapped)
                        candidate.replace(disk)
                    finally:
                        candidate.unlink(missing_ok=True)
            finally:
                temporary.unlink(missing_ok=True)
    superseded = list(cached.get("superseded", [])) if cached else []
    if old_disk is not None and old_disk != disk:
        superseded.append(str(old_disk))
    data = dict(
        segments=layout, arenas=arenas, disk=str(disk), producer_commit=producer_commit,
        dynamic=dynamic, header_bytes=header_bytes,boot_kernel=kernel_info,**wrapped,
        superseded=list(dict.fromkeys(superseded)),
    )
    next_metadata = output / "image.next.json"
    next_metadata.write_text(json.dumps(data, indent=2) + "\n")
    next_metadata.replace(metadata)
    link = output / "image.next.raw"
    link.unlink(missing_ok=True)
    link.symlink_to(disk)
    link.replace(output / "image.raw")
    return disk


def retain_images(directory):
    """Protect submission publication/readers against retirement in this store."""
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    lease = (directory / ".image-use.lock").open("a")
    fcntl.flock(lease,fcntl.LOCK_SH)
    return lease


def retire_superseded(output, *, directory=paths["images"],
        jobs=paths["jobs"], output_locked=False, finished_job=None):
    """Best-effort unlink of this build's superseded disks, never a build gate.

    Submission holds a shared store lease while publishing immutable inputs.
    Cleanup takes it nonblocking, so no disk can disappear in that publication
    window. Live job processes retain their persisted inputs after publication.
    The output lock also prevents a completion callback racing a newer build.
    """
    result = dict(removed=[],retained=[],bytes_removed=0)
    try:
        output,directory,jobs = Path(output),Path(directory).resolve(),Path(jobs)
        metadata = output / "image.json"
        if not metadata.exists():return result
        with ExitStack() as held:
            if not output_locked:
                lock = held.enter_context((output / ".build.lock").open("a"))
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    return dict(result,deferred="build in progress")
            lease = held.enter_context((directory / ".image-use.lock").open("a"))
            try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return dict(result,deferred="image submission or reader in progress")
            data = json.loads(metadata.read_text())
            candidates = data.get("superseded",[])
            result["retained"] = list(candidates)
            if not candidates:return result
            references = set()
            def strings(value):
                if isinstance(value,str):yield value
                elif isinstance(value,dict):
                    for member in value.values():yield from strings(member)
                elif isinstance(value,list):
                    for member in value:yield from strings(member)
            # Every queued supervisor/worker names its absolute job directory.
            # A missing done.json after a killed process is only a receipt gap,
            # not a reader; historical inputs must not pin disks forever.
            active = set()
            for command in Path("/proc").glob("[0-9]*/cmdline"):
                try:active.update(os.fsdecode(arg) for arg in command.read_bytes().split(b"\0") if arg)
                except (FileNotFoundError, ProcessLookupError):pass
            for job in jobs.iterdir() if jobs.exists() else ():
                if (not job.is_dir() or job == finished_job or (job / "done.json").exists()
                        or str(job.resolve()) not in active):continue
                inputs = job / "inputs.json"
                if inputs.exists():
                    references.update(strings(json.loads(inputs.read_text())))
            # Historical build receipts are provenance, not live readers.
            # Queued/running jobs above retain their actual immutable inputs.
            current = Path(data["disk"]).resolve()
            pending = []
            for name in candidates:
                disk = Path(name)
                # Only producer-created direct children of this image store.
                if (disk.is_symlink() or disk.resolve().parent != directory or
                        not disk.name.startswith("image-") or disk.suffix != ".raw" or disk.resolve()==current):
                    pending.append(name);continue
                if name in references or str(disk.resolve()) in references:
                    pending.append(name);continue
                try:
                    size = disk.stat().st_size
                    disk.unlink()
                    result["removed"].append(name)
                    result["bytes_removed"] += size
                except FileNotFoundError:
                    # Superseded metadata can name a file an earlier sweep
                    # already removed; the name is done, not pending.
                    result.setdefault("already_absent",[]).append(name)
                except OSError as error:
                    pending.append(name)
                    result.setdefault("errors",[]).append(dict(path=name,error=repr(error)))
            data["superseded"] = pending
            result["retained"] = pending
            next_metadata = output / "image.next.json"
            next_metadata.write_text(json.dumps(data,indent=2)+"\n")
            next_metadata.replace(metadata)
    except Exception as error:
        result["error"] = repr(error)
    return result
