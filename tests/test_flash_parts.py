"""Actual encoder and attach path retain one physical Flash weight pack."""
from pathlib import Path
import json,struct,tempfile,unittest,zlib
from unittest.mock import patch
from kernels.capture.image.flash_parts import prepare,HEADER
from tests.support.flash_image import encode,source_catalog,programs,tensors
from kernels.capture.image.disk import prepare as boot_disk
from kernels.capture.image.model_disk import source_input,attach_all

def inputs(root,physical=512):
    pack=root/'pack.raw'
    with pack.open('wb') as stream:stream.write(bytes(512)+b'weights');stream.truncate(1<<20)
    catalog=source_catalog(1<<20,physical);prefix=b'original'+catalog
    init=root/'init.bin';footer=encode(payload_bytes=len(prefix),name='Flash',context=8192,vocab=100,
        programs=programs(),data=tensors(0x100000),controls=tensors(0x200000),catalog=dict(offset=8,bytes=len(catalog)))
    init.write_bytes(prefix+footer);code=root/'programs.bin';code.write_bytes(b'program'+bytes(4096-7))
    return pack,code,init

class FlashParts(unittest.TestCase):
    def test_parts_keep_original_bytes_and_never_open_or_copy_the_weight_pack(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root,0)
            before=[p.read_bytes() for p in (pack,code,init)];original_open=Path.open
            def opened(path,*args,**kwargs):
                if path==pack:raise AssertionError('weight copy/read')
                return original_open(path,*args,**kwargs)
            with patch.object(Path,'open',opened):part=prepare(pack,code,init,root/'parts')
            raw=Path(part['path']).read_bytes();h=HEADER.unpack_from(raw)
            self.assertEqual(h[:3],(b'MOSFLC01',2,512));self.assertLess(len(raw),pack.stat().st_size)
            self.assertEqual((h[3],h[4]),(len(raw),1<<20))
            header=bytearray(raw[:512]);struct.pack_into('<I',header,72,0)
            self.assertEqual(h[-1],zlib.crc32(header))
            self.assertEqual(raw[h[5]:h[5]+h[6]],before[1]);self.assertEqual(raw[h[7]:h[7]+h[8]],before[2])
            self.assertEqual([p.read_bytes() for p in (pack,code,init)],before)
            self.assertEqual(struct.unpack_from('<Q',raw,h[7]+8+24)[0],1<<20)

    def test_old_derived_weight_copy_is_retired_before_small_parts_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root);out=root/'parts';out.mkdir()
            legacy=out/'flash.raw';legacy.write_bytes(b'MOSFLC01'+bytes(4096))
            prepare(pack,code,init,out);self.assertFalse(legacy.exists());self.assertTrue(pack.exists())

    def test_boot_and_attachment_keep_weights_and_both_parts_at_their_own_devices(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root);manifest=root/'source.json'
            manifest.write_text(json.dumps(dict(source_pack=str(pack))))
            native=[]
            for n in range(2):
                path=root/f'native{n}.bin';path.write_bytes(bytes(512));native.append(dict(disk=dict(path=str(path),bytes=512,device='vd'+chr(97+n))))
            source=source_input(dict(manifest=str(manifest)),native,code,init,root/'parts');meta=source['parts_disk']
            config=attach_all(dict(data_disks=[dict(path=str(pack))]),[x['disk'] for x in native]+[source,meta],insert_scene_inputs=True)
            self.assertEqual([x['path'] for x in config['data_disks']],[x['disk']['path'] for x in native]+[str(pack),meta['path']])
            small=root/'small.bin';small.write_bytes(bytes(512));out=root/'boot';out.mkdir()
            segments=[(n,0,small) for n in (1,2,4,5)]+[(6,0,Path(x['disk']['path'])) for x in native]+[(7,0,code),(8,0,init)]
            parts={k:dict(meta,part=meta['parts'][str(k)]) for k in (7,8)}
            image=boot_disk(out,root/'images',segments,[],external_natives=[x['disk'] for x in native],source_disks={8:source},external_parts=parts)
            raw=image.read_bytes();self.assertEqual(struct.unpack_from('<I',raw,8)[0],4)
            for n,kind in ((6,7),(7,8)):
                row=struct.unpack_from('<IIQQQII',raw,24+n*40);part=meta['parts'][str(kind)]
                self.assertEqual(row,(kind,4,0,part['bytes'],part['offset']//512,part['crc32'],3 if kind==8 else 0))
            bad={k:dict(v) for k,v in parts.items()};bad[7]['source']=dict(source,path='foreign')
            with self.assertRaisesRegex(ValueError,'selected'):boot_disk(out,root/'images',segments,[],external_natives=[x['disk'] for x in native],source_disks={8:source},external_parts=bad)
