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

    def test_guest_uses_the_single_canonical_image_disk(self):
        from eval.guest import local_timing_copy,paths
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);local=root/'local'
            with patch.dict(paths,workspace=root,local_timing=local):
                for index,magic in enumerate((b'MOSNAT01',b'MOSFLC01',b'MOSGPU01')):
                    image=root/f'image{index}';image.write_bytes(magic+bytes(504))
                    self.assertEqual(local_timing_copy(image),image)
                    self.assertFalse(local.exists())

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
