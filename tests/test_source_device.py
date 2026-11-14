"""Explicit companion identity through the real disk encoder and source port."""
from pathlib import Path
import json
import struct
import subprocess
import tempfile
import unittest

from serve.image.disk import prepare
from serve.image.model_disk import source_input, attach_all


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

    def test_actual_platform_port_uses_the_selected_descriptor(self):
        repo=Path(__file__).resolve().parents[1]
        text=(repo/'os/platform/image.c').read_text()
        a=text.index('static const char *role_image_source_name(');b=text.index('\n}',a)+2
        code='''
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
typedef uint32_t u32;
#include "os/platform/model-disk.h"
static struct {u32 version,segments;struct {u32 kind,source_device;} segment[3];} image={
 .version=3,.segments=3,.segment={{8,3},{6,0},{8,2}}};
'''+text[a:b]+'''
int main(void) {
 assert(!strcmp(role_image_source_name(0),"model-vdc"));
 const char *held=role_image_source_name(2);
 image.segment[0].source_device=4;
 assert(!strcmp(held,"model-vdb")&&!strcmp(role_image_source_name(2),"model-vdb"));
 assert(!role_image_source_name(1)&&!role_image_source_name(3));
 image.segment[2].source_device=9;assert(!role_image_source_name(2));
 image.version=4;assert(!strcmp(role_image_source_name(0),"model-vdd"));
 assert(mos_model_disk_external(4,7,3,0,1,22)&&mos_model_disk_external(4,8,3,0,9,33));
 assert(!mos_model_disk_external(3,7,3,0,1,22)&&!mos_model_disk_external(4,8,3,0,0,33));
 image.version=2;assert(!role_image_source_name(0));
 assert(mos_model_disk_external(3,6,1,0,0,0));
 assert(mos_model_disk_source_valid(3,8,2)&&!mos_model_disk_source_valid(3,8,0));
 assert(!mos_model_disk_source_valid(3,6,2)&&mos_model_disk_source_valid(2,8,0));
 return 0;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'port.c').write_text(code)
            subprocess.run(['cc','-std=gnu11','-O1','-Werror','-I',str(repo),
                            str(root/'port.c'),'-o',str(root/'port')],check=True)
            subprocess.run([str(root/'port')],check=True)
