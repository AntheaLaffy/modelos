#!/usr/bin/env python3
"""Pack a native Model Image, verify its directory, or check a boot tape."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify(directory):
    from kernels.capture.image.native_descriptor import read_published
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'image.json').read_text())
    payload = directory / manifest['payload']['file']
    with payload.open('rb') as stream:
        read_published(manifest, stream)
    return dict(directory=str(directory), payload=str(payload), bytes=payload.stat().st_size,
                catalog=manifest['catalog'], tensors=len(manifest['layout']['tensors']),
                programs=len(manifest['layout']['programs']), directory_reencoded=True,
                boundary='Directory, header and file extents; tensor/program bodies are not compared')


def boot_tape(path, offset):
    """Read the current MOSGPU01 descriptor and its embedded kind-4 tape."""
    if path.suffix == '.json':
        manifest = json.loads(path.read_text())
        if not isinstance(manifest, dict):
            raise ValueError('Boot receipt must be a JSON object')
        if manifest.get('pass_') is False:
            raise ValueError('Image build did not finish')
        path, offset = path.resolve().parent / manifest['disk'], manifest.get('payload_offset', manifest.get('system_payload_offset', 0))
    with path.open('rb') as stream:
        size = path.stat().st_size
        if offset < 0 or offset + 32 > size:
            raise ValueError('Boot payload offset is outside the disk')
        stream.seek(offset)
        prefix = stream.read(32)
        magic, version, expected, count, arenas, length, stride = struct.unpack('<8s6I', prefix)
        if (magic != b'MOSGPU01' or version != 5 or stride != 40 or
                length < 32 + count * 40 + arenas * 24 or length % 512 or offset + length > size):
            raise ValueError('Invalid current MOSGPU01 descriptor')
        stream.seek(offset)
        header = bytearray(stream.read(length))
        struct.pack_into('<I', header, 12, 0)
        actual = zlib.crc32(header)
        if actual != expected:
            raise ValueError(f'Boot descriptor CRC32 differs: {actual:08x} != {expected:08x}')
        tapes = []
        for index in range(count):
            kind, device, _, extent, sector, expected, _ = struct.unpack_from('<IIQQQII', header, 32 + index * 40)
            if kind != 4:
                continue
            start = offset + sector * 512
            if device or not extent or start + extent > size:
                raise ValueError('Boot tape must be embedded within the disk')
            stream.seek(start)
            remaining, actual = extent, 0
            while remaining:
                block = stream.read(min(4 << 20, remaining))
                if not block:
                    raise ValueError('Truncated boot tape')
                actual = zlib.crc32(block, actual)
                remaining -= len(block)
            if actual != expected:
                raise ValueError(f'Boot tape CRC32 differs: {actual:08x} != {expected:08x}')
            tapes.append(dict(offset=start, bytes=extent, crc32=f'{actual:08x}'))
    if not tapes:
        raise ValueError(f'No embedded GPU boot tape (kind 4) in {path}; use the prepared GPU boot Image')
    return dict(disk=str(path.resolve()), payload_offset=offset, header_crc32=f'{zlib.crc32(header):08x}',
                tapes=tapes, boundary='Stored CRC32 only; no GPU execution or firmware readiness claim')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    pack = commands.add_parser('pack', help='Assemble and verify through the existing offline Image producer')
    for name in ('weights', 'programs', 'rotary', 'numerical', 'catalog', 'output'):
        pack.add_argument('--' + name, type=Path, required=name != 'rotary')
    pack.add_argument('--dry-run', action='store_true', help='Print the producer command without writing an Image')
    check = commands.add_parser('verify', help='Read-only directory/header/extent verification')
    check.add_argument('directory', type=Path)
    boot = commands.add_parser('boot-tape-check', help='Check header and tape CRC32 in a boot disk or its image.json')
    boot.add_argument('image', type=Path)
    boot.add_argument('--payload-offset', type=int, default=0, help='MOSGPU01 byte offset in a UEFI disk')
    for command in (pack, check, boot):
        command.add_argument('--receipt', type=Path, help='Create a new JSON receipt; never overwrite evidence')
    args = parser.parse_args()
    result = dict(command=args.command, pass_=False)
    try:
        if args.receipt and args.receipt.exists():
            raise ValueError('Receipt already exists')
        if args.receipt and not args.receipt.resolve().parent.is_dir():
            raise ValueError(f'Receipt directory does not exist: {args.receipt.resolve().parent}')
        if args.command == 'pack':
            argv = [sys.executable, '-m', 'kernels.capture', 'image']
            for name in ('weights', 'programs', 'rotary', 'numerical', 'catalog', 'output'):
                value = getattr(args, name)
                if value is not None:
                    argv.extend(['--' + name, str(value.resolve())])
            if args.dry_run:
                result.update(dry_run=True, argv=argv)
            else:
                run = subprocess.run(argv, cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True)
                result.update(producer=json.loads(run.stdout), **verify(args.output))
        elif args.command == 'verify':
            result.update(verify(args.directory))
        else:
            result.update(boot_tape(args.image, args.payload_offset))
        result['pass_'] = True
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, struct.error, subprocess.CalledProcessError) as error:
        result['error'] = f'Missing Image field: {error.args[0]}' if isinstance(error, KeyError) else str(error)
    if args.receipt and not args.receipt.exists():
        try:
            with args.receipt.open('x') as stream:
                stream.write(json.dumps(result, indent=2) + '\n')
        except OSError as error:
            result['pass_'] = False
            result.setdefault('error', str(error))
    print(json.dumps(result, indent=2))
    return 0 if result['pass_'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
