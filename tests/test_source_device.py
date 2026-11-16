"""Explicit companion identity through the real disk encoder and source port."""
from pathlib import Path
import json
import struct
import tempfile
import unittest

from kernels.capture.image.disk import prepare
from kernels.capture.image.model_disk import source_input, attach_all


class SourceDevice(unittest.TestCase):
    def test_actual_header_binds_source_and_refuses_stale_code_only_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);out=root/'out';out.mkdir()
            part=root/'part.bin';part.write_bytes(b'input'+bytes(507))
            native=root/'native.bin';native.write_bytes(b'native'+bytes(506))
            pack=root/'pack.bin';pack.write_bytes(bytes(1024))
            disk=dict(path=str(native),device='vda',bytes=512)
            source=dict(path=str(pack),device='vdb',bytes=1024)
            segments=[(kind,0,part) for kind in (1,2,3,4,5)]+[(6,0,native),(8,0,part)]
            image=prepare(out,root/'images',segments,[],external_natives=[disk],source_disks={8:source})
            header=image.read_bytes()[:512]
            self.assertEqual(struct.unpack_from('<I',header,8)[0],3)
            self.assertEqual(struct.unpack_from('<IIQQQII',header,24+5*40),(6,1,0,512,0,0,0))
            last=struct.unpack_from('<IIQQQII',header,24+6*40)
            self.assertEqual((last[0],last[1],last[3],last[6]),(8,0,512,2))
            self.assertEqual(prepare(out,root/'images',segments,[],True,
                external_natives=[disk],source_disks={8:source}),image)
            with self.assertRaisesRegex(ValueError,'code-only refused'):
                prepare(out,root/'images',segments,[],True,external_natives=[disk],
                        source_disks={8:dict(source,device='vdc')})

    def test_catalogue_attachment_keeps_the_selected_source_at_its_ordinal(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);native=[]
            for i in range(2):
                path=root/f'native{i}.bin';path.write_bytes(bytes(512))
                native.append(dict(disk=dict(path=str(path),device='vd'+chr(97+i),bytes=512)))
            from tests.test_flash_parts import inputs
            pack,code,init=inputs(root)
            manifest=root/'model.json';manifest.write_text(json.dumps(dict(source_pack=str(pack))))
            source=source_input(dict(manifest=str(manifest)),native,code,init,root/'container')
            self.assertEqual(source['device'],'vdc')
            self.assertEqual(source['path'],str(pack))
            self.assertEqual(source['bytes'],pack.stat().st_size)
            result=attach_all(dict(data_disks=[dict(path=str(pack))]),
                [r['disk'] for r in native]+[source,source['parts_disk']],insert_scene_inputs=True)
            self.assertEqual([r['path'] for r in result['data_disks']],
                [r['disk']['path'] for r in native]+[source['path'],source['parts_disk']['path']])
            self.assertTrue(all(r['immutable'] for r in result['artifacts']))

    def test_direct_parts_image_needs_no_c_initializer_or_weight_copy(self):
        from unittest.mock import patch
        from kernels.capture.image.flash_parts import prepare as prepare_parts
        from tools.build import graph_images
        from tests.test_flash_parts import inputs
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);pack,code,init=inputs(root)
            parts=prepare_parts(pack,code,init,root/'parts')
            selected=dict(graph_models=[dict(parts_manifest=str(root/'parts/flash-parts.json'))])
            original=Path.open
            def guarded(path,*args,**kwargs):
                if path.resolve()==pack.resolve():raise AssertionError('weight payload read')
                return original(path,*args,**kwargs)
            with patch.object(Path,'open',guarded):graph=graph_images(selected,[{},{}])[0]
            metadata=graph['parts_disk'];source={k:graph[k] for k in ('path','device','bytes')}
            out=root/'out';out.mkdir();disk=Path(metadata['path'])
            segments=[(7,0,disk),(8,0,disk)]
            image=prepare(out,root/'images',segments,[],source_disks={8:source},
                external_parts={k:dict(metadata,part=metadata['parts'][str(k)]) for k in (7,8)})
            h=image.read_bytes()[:512];self.assertEqual(struct.unpack_from('<I',h,8)[0],4)
            for index,kind in enumerate((7,8)):
                row=struct.unpack_from('<IIQQQII',h,24+index*40)
                self.assertEqual((row[0],row[1],row[3],row[4]),
                    (kind,4,parts['parts'][str(kind)]['bytes'],parts['parts'][str(kind)]['offset']//512))
            self.assertEqual(row[6],3)
            self.assertEqual(image.stat().st_size,512)  # metadata only, both parts stay on their one disk

            # Runtime attachment follows explicit current locations after a
            # permitted move; the original producer manifest stays byte-exact.
            manifest=root/'parts/flash-parts.json';recorded=manifest.read_bytes()
            moved=root/'local-nvme';moved.mkdir()
            new_pack=moved/'pack.raw';pack.rename(new_pack);pack=new_pack
            new_parts=moved/'parts.raw';disk.rename(new_parts)
            selected['graph_models'][0].update(weights_disk=str(new_pack),parts_disk=str(new_parts))
            with patch.object(Path,'open',guarded):relocated=graph_images(selected,[{},{}])[0]
            self.assertEqual(relocated['path'],str(new_pack.resolve()))
            self.assertEqual(relocated['parts_disk']['path'],str(new_parts.resolve()))
            self.assertEqual(relocated['model'],graph['model'])
            self.assertEqual(manifest.read_bytes(),recorded)
            self.assertEqual((relocated['bytes'],relocated['parts_disk']['bytes']),(graph['bytes'],metadata['bytes']))
