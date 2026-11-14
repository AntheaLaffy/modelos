"""The single model-data container preserves source extents and cold parts."""
from pathlib import Path
import json
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib
from serve.image.flash_container import prepare,HEADER,LOCATOR
from serve.image.test_flash_descriptor import encode,source_catalog,programs,tensors
from serve.image.disk import prepare as boot_disk


def inputs(root,physical=512):
    pack=root/'pack.raw';pack.write_bytes(bytes(512)+b'weights'+bytes(4096-519))
    catalog=source_catalog(4096,physical)
    prefix=b'original'+catalog
    init=root/'init.bin'
    footer=encode(payload_bytes=len(prefix),name='Flash',context=8192,vocab=100,
        programs=programs(),data=tensors(0x100000),controls=tensors(0x200000),
        catalog=dict(offset=8,bytes=len(catalog)))
    init.write_bytes(prefix+footer)
    code=root/'programs.bin';code.write_bytes(b'program'+bytes(4096-7))
    return pack,code,init


class FlashContainer(unittest.TestCase):
    def test_preserves_model_prefix_original_inputs_and_rebases_only_capacity(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root)
            original=[p.read_bytes() for p in (pack,code,init)]
            first=prepare(pack,code,init,root/'container');raw=Path(first['path']).read_bytes()
            h=HEADER.unpack_from(raw)
            self.assertEqual(h[:3],(b'MOSFLC01',1,512));self.assertEqual(h[3],len(raw))
            head=bytearray(raw[:512]);struct.pack_into('<I',head,72,0)
            self.assertEqual(h[-1],zlib.crc32(head))
            self.assertEqual(raw[512:4096],original[0][512:])
            self.assertEqual(raw[h[5]:h[5]+h[6]],original[1])
            copied=bytearray(original[2]);struct.pack_into('<Q',copied,8+24,len(raw))
            self.assertEqual(raw[h[7]:h[7]+h[8]],copied)
            self.assertEqual((zlib.crc32(original[1]),zlib.crc32(copied)),h[9:11])
            self.assertEqual([p.read_bytes() for p in (pack,code,init)],original)
            self.assertFalse(first['prefix_reused'])
            # A later code publication reuses weight storage and changes only
            # its owned tail, without another full model copy.
            code.write_bytes(b'updated'+bytes(4096-7))
            with patch('serve.image.flash_container.copy_prefix',side_effect=AssertionError('second weight copy')):
                second=prepare(pack,code,init,root/'container')
            self.assertTrue(second['prefix_reused']);self.assertEqual(second['path'],first['path'])
            self.assertNotEqual(second['parts']['7']['crc32'],first['parts']['7']['crc32'])
            self.assertEqual(Path(second['path']).read_bytes()[512:4096],original[0][512:])

    def test_local_mirror_reuses_cached_prefix_without_copying_or_mutating_inputs(self):
        from serve.image.flash_container import mirror
        import os
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root)
            data=prepare(pack,code,init,root/'container');source=Path(data['path']);original=pack.read_bytes()
            base=root/'local';cached=base/pack.relative_to('/');cached.parent.mkdir(parents=True)
            shutil.copy2(pack,cached);target=base/source.relative_to('/')
            inode=cached.stat().st_ino
            self.assertTrue(mirror(source,target,base))
            self.assertEqual(target.stat().st_ino,inode);self.assertFalse(cached.exists())
            self.assertEqual(target.read_bytes(),source.read_bytes());self.assertEqual(pack.read_bytes(),original)
            code.write_bytes(b'changed'+bytes(4096-7));prepare(pack,code,init,root/'container')
            self.assertTrue(mirror(source,target,base));self.assertEqual(target.stat().st_ino,inode)
            self.assertEqual(target.read_bytes(),source.read_bytes());self.assertEqual(pack.read_bytes(),original)

    def test_local_mirror_refuses_a_live_prefix_reader_and_preserves_its_cache(self):
        from serve.image.flash_container import mirror
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root);data=prepare(pack,code,init,root/'container')
            source=Path(data['path']);base=root/'local';cached=base/pack.relative_to('/')
            cached.parent.mkdir(parents=True);shutil.copy2(pack,cached);target=base/source.relative_to('/')
            before=cached.read_bytes()
            import subprocess,sys
            reader=subprocess.Popen([sys.executable,'-c',
                'import sys;f=open(sys.argv[1],"rb");print("ready",flush=True);sys.stdin.readline()',str(cached)],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
            try:
                self.assertEqual(reader.stdout.readline().strip(),'ready')
                with self.assertRaisesRegex(ValueError,'borrowed'):mirror(source,target,base)
            finally:reader.communicate('\n',timeout=10)
            self.assertEqual(cached.read_bytes(),before);self.assertFalse(target.exists())

    def test_local_mirror_failed_tail_write_restores_the_original_prefix_cache(self):
        from serve.image.flash_container import mirror
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root);data=prepare(pack,code,init,root/'container')
            source=Path(data['path']);base=root/'local';cached=base/pack.relative_to('/')
            cached.parent.mkdir(parents=True);shutil.copy2(pack,cached);target=base/source.relative_to('/')
            before=cached.read_bytes();stamp=cached.stat().st_mtime_ns
            # First flush is the publication failure; the rollback's own
            # flush succeeds before the original cache becomes visible again.
            with patch('serve.image.flash_container.os.fsync',side_effect=[OSError('fence'),None]):
                with self.assertRaisesRegex(OSError,'fence'):mirror(source,target,base)
            self.assertEqual(cached.read_bytes(),before);self.assertEqual(cached.stat().st_mtime_ns,stamp)
            self.assertFalse(target.exists())

    def test_header_cannot_overwrite_an_original_weight_extent(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root,0)
            with self.assertRaisesRegex(ValueError,'overlaps the container header'):
                prepare(pack,code,init,root/'container')
            self.assertFalse((root/'container/flash.raw').exists())

    def test_real_boot_encoder_keeps_both_flash_parts_external_and_checks_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root)
            model=dict(prepare(pack,code,init,root/'container'),device='vdc')
            small=root/'small.bin';small.write_bytes(bytes(512))
            native=[]
            for n in range(2):
                p=root/f'native{n}.bin';p.write_bytes(bytes(512))
                native.append(dict(path=str(p),device='vd'+chr(97+n),bytes=512))
            segments=[(n,0,small) for n in (1,2,4,5)]+[(6,0,Path(d['path'])) for d in native]+[(7,0,code),(8,0,init)]
            parts={n:dict(model,part=model['parts'][str(n)]) for n in (7,8)}
            (root/'boot').mkdir()
            image=boot_disk(root/'boot',root/'images',segments,[],external_natives=native,
                            source_disks={8:model},external_parts=parts)
            raw=image.read_bytes();self.assertEqual(struct.unpack_from('<I',raw,8)[0],4)
            self.assertEqual(len(raw),512+4*512)
            for n,kind in ((6,7),(7,8)):
                row=struct.unpack_from('<IIQQQII',raw,24+n*40);part=model['parts'][str(kind)]
                self.assertEqual(row,(kind,3,0,part['bytes'],part['offset']//512,part['crc32'],3 if kind==8 else 0))
            changed=dict(parts);changed[7]=dict(parts[7],device='vdd')
            with self.assertRaisesRegex(ValueError,'selected model disk'):
                boot_disk(root/'boot',root/'images',segments,[],external_natives=native,
                          source_disks={8:model},external_parts=changed)
