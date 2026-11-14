"""Real disk publication and production device selection, without a guest."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from serve.image.disk import prepare
from serve.image.model_disk import attach, describe, device_index


class ModelDisk(unittest.TestCase):
    def test_shared_text_input_requires_actual_equal_tokenizer_bytes(self):
        from serve.image.model_disk import text_inputs
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);boot=root/'boot.json';boot.write_bytes(b'{"vocab":{"x":0}}')
            rows=[]
            for name, key in [('small',1),('large',3)]:
                target=root/name;target.mkdir();(target/'tokenizer.json').write_bytes(boot.read_bytes())
                rows.append(dict(model={},manifest=dict(catalog=dict(key=key,name=name),
                    checkpoint=dict(path=str(target/'model.safetensors')))))
            receipts=text_inputs(rows,boot)
            self.assertEqual([r['catalog']['key'] for r in receipts],[1,3])
            self.assertTrue(all(r['bytes']==boot.stat().st_size for r in receipts))
            (root/'large/tokenizer.json').write_bytes(b'{"vocab":{"y":0}}')
            with self.assertRaisesRegex(ValueError,'tokenizer differs'):text_inputs(rows,boot)
            rows[1]['model']['tokenizer']=str(boot)
            self.assertEqual(len(text_inputs(rows,boot)),2)
            del rows[1]['manifest']['checkpoint'];del rows[1]['model']['tokenizer']
            with self.assertRaisesRegex(ValueError,'explicit checkpoint tokenizer'):text_inputs(rows,boot)

    def test_two_directory_images_publish_one_boot_catalogue_without_copying_models(self):
        from serve.image.native_descriptor import append_to_unpublished
        from serve.image.model_disk import catalog_inputs, attach_all
        from tests.test_native_descriptor import fixture, image_header
        import io
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);rows=[]
            for family, device in [(0,'vda'),(1,'vdb')]:
                target=root/device;target.mkdir()
                manifest=fixture(family)
                if family==0:manifest['catalog']['key']=2
                manifest['payload']=dict(file='image.bin',bytes=manifest['layout']['bytes'])
                stream=io.BytesIO(image_header(manifest).ljust(4096,b'\0')+b'X'*(manifest['layout']['bytes']-4096))
                manifest=append_to_unpublished(stream,manifest)
                (target/'image.bin').write_bytes(stream.getvalue())
                (target/'image.json').write_text(json.dumps(manifest))
                rows.append(dict(directory=str(target),disk_device=device))
            bound=catalog_inputs(dict(native_models=rows))
            self.assertEqual([r['manifest']['catalog']['key'] for r in bound],[2,3])
            self.assertEqual([r['disk']['device'] for r in bound],['vda','vdb'])
            tiny=root/'bootstrap';tiny.write_bytes(b'B'*512)
            segments=[(1,4096,tiny)]+[(6,0,Path(r['disk']['path'])) for r in bound]
            out=root/'out';out.mkdir()
            disk=prepare(out,root/'images',segments,[],external_natives=[r['disk'] for r in bound])
            data=disk.read_bytes();self.assertEqual(len(data),1024)
            for index, row in enumerate(bound,1):
                self.assertEqual(struct.unpack_from('<IIQQQII',data,24+index*40),
                                 (6,index,0,row['disk']['bytes'],0,0,0))
            self.assertEqual(prepare(out,root/'images',segments,[],reuse_only=True,
                external_natives=[r['disk'] for r in bound]),disk)
            scene=attach_all(dict(data_disks=[dict(path=str(tiny))]),[r['disk'] for r in bound],insert_scene_inputs=True)
            self.assertEqual([d['path'] for d in scene['data_disks']],
                             [str(root/'vda/image.bin'),str(root/'vdb/image.bin'),str(tiny)])
            with self.assertRaises(ValueError):catalog_inputs(dict(native_models=[rows[0],dict(rows[1],disk_device='vda')]))
            with self.assertRaises(ValueError):catalog_inputs(dict(native_models=[rows[0],dict(rows[0],disk_device='vdb')]))
            manifest=json.loads((root/'vdb/image.json').read_text());manifest['catalog']['key']=2
            (root/'vdb/image.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):catalog_inputs(dict(native_models=rows))

    def test_compiled_model_ordinals_precede_scene_inputs_without_reordering_them(self):
        from serve.image.model_disk import attach_all
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            model_a=root/'a';model_b=root/'b';expert=root/'expert';extra=root/'extra'
            for path in (model_a,model_b,expert,extra):path.write_bytes(b'X'*512)
            a=dict(path=str(model_a),device='vda',bytes=512)
            b=dict(path=str(model_b),device='vdb',bytes=512)
            scene=dict(data_disks=[dict(path=str(expert)),dict(path=str(extra))])
            bound=attach_all(scene,[b,a],insert_scene_inputs=True)
            self.assertEqual([d['path'] for d in bound['data_disks']],
                             list(map(str,(model_a,model_b,expert,extra))))
            self.assertEqual(scene['data_disks'],[dict(path=str(expert)),dict(path=str(extra))])
            self.assertEqual(attach_all(bound,[a,b],insert_scene_inputs=True),bound)
            with self.assertRaises(ValueError):attach(scene,a)
            # A native Image already occupying another model's ordinal is
            # never silently shifted, even with scene insertion enabled.
            with self.assertRaises(ValueError):
                attach(dict(data_disks=[dict(path=str(model_b),model_image=True)]),
                       a,insert_scene_inputs=True)
            with self.assertRaises(ValueError):attach({},b,insert_scene_inputs=True)

    def test_published_model_disk_freezes_as_immutable_without_weight_copy(self):
        from eval.artifacts import freeze_perf
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);model=root/'image.bin'
            with model.open('wb') as stream:
                stream.write(b'MOSNAT01');stream.truncate((1<<30)+512)
            external=describe(dict(directory=str(root),disk_device='vda'),
                dict(payload=dict(file=model.name,bytes=model.stat().st_size)))
            original=dict(scene='closed',artifacts=[dict(path=str(root/'other'),immutable=True)])
            config=attach(original,external)
            self.assertEqual(original['artifacts'],[dict(path=str(root/'other'),immutable=True)])
            self.assertEqual(attach(config,external),config)
            storage=root/'storage';storage.mkdir();job=root/'job';job.mkdir()
            frozen=freeze_perf(config,storage,job,require_corpus=False)
            self.assertEqual(frozen['data_disks'][0]['path'],str(model))
            self.assertTrue(next(a for a in frozen['artifacts'] if a['path']==str(model))['immutable'])
            self.assertEqual(list(storage.iterdir()),[])

    def test_boot_disk_references_external_model_without_copying_it(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root/'model.bin'; model.write_bytes(b'MOSNAT01'+b'X'*(4096-8))
            tiny = root/'boot.bin'; tiny.write_bytes(b'B'*512)
            manifest = dict(payload=dict(file=model.name, bytes=4096))
            external = describe(dict(directory=str(root), disk_device='vdb'), manifest)
            segments = [(k, k*4096, tiny) for k in range(1, 6)]+[(6, 0, model)]
            out = root/'out'; out.mkdir()
            disk = prepare(out, root/'images', segments, [], external_native=external)
            data = disk.read_bytes()
            self.assertEqual(len(data), 512+5*512)
            self.assertEqual(struct.unpack_from('<I', data, 8)[0], 2)
            self.assertEqual(struct.unpack_from('<IIQQQII', data, 24+5*40), (6, 2, 0, 4096, 0, 0, 0))
            self.assertNotIn(b'MOSNAT01', data)
            self.assertEqual(prepare(out, root/'images', segments, [], reuse_only=True, external_native=external), disk)
            # Rewriting a model disk never changes or copies its system image.
            model.write_bytes(b'MOSNAT01'+b'Y'*(4096-8))
            self.assertEqual(prepare(out, root/'images', segments, [], reuse_only=True, external_native=external), disk)
            cfg = attach(dict(data_disks=[dict(path=str(tiny), mount='pack')]), external)
            self.assertEqual([d['path'] for d in cfg['data_disks']], [str(tiny), str(model)])
            self.assertEqual(attach(cfg, external), cfg)
            with self.assertRaises(ValueError): attach({}, external)
            with self.assertRaises(ValueError): attach(dict(data_disks=[dict(path=str(model))]), external)
            with self.assertRaises(ValueError): attach(dict(data_disks=[dict(path=str(tiny)),dict(path=str(tiny))]), external)
            model.write_bytes(b'Z'*512)
            with self.assertRaises(ValueError): attach(cfg, external)
            with self.assertRaises(ValueError): describe(dict(directory=str(root), disk_device='vdb'), manifest)

    def test_legacy_payload_and_device_names(self):
        with self.assertRaisesRegex(ValueError, "model disk device"):
            describe({}, {})
        self.assertEqual(device_index('vda'), 0)
        self.assertEqual(device_index('vdh'), 7)
        for bad in [None, '', 'vdi', 'vdaa', 'boot', '../vda', 'nvme0']:
            with self.assertRaises(ValueError): device_index(bad)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); out=root/'out';out.mkdir()
            payload=root/'input';payload.write_bytes(b'N'*512)
            disk=prepare(out,root/'images',[(6,4096,payload)],[])
            data=disk.read_bytes()
            self.assertEqual(struct.unpack_from('<I',data,8)[0],1)
            self.assertEqual(data[512:],b'N'*512)
            self.assertEqual(prepare(out,root/'images',[(6,4096,payload)],[],reuse_only=True),disk)

    def test_production_external_descriptor_and_pci_device_selection(self):
        source=Path('serve/core/strata-storage.c').read_text()
        begin=source.index('int mos_strata_disk_open(')
        end=source.index(' struct mos_strata_disk *d=&role_vda;',begin)
        # Execute the actual selector through its normal missing-device return.
        selector=source[begin:end]+' return (int)bar;\n}\n'
        fixture=r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "os/platform/model-disk.h"
typedef uint32_t u32;
struct mos_strata_disk {int open;};
static struct mos_strata_disk role_vda;
static unsigned devices=2, selected=~0U, boot_calls;
static u32 blk_pci_read(unsigned bdf,unsigned offset){
 if(offset==0)return bdf<devices?0x10011af4:0;
 if(offset==16)return 0x101+bdf*0x100;
 return 0;
}
static void blk_pci_write(unsigned bdf,unsigned offset,u32 value){selected=bdf;}
static int blk_open_boot(struct mos_strata_disk **out){boot_calls++;return 91;}
'''+selector+r'''
int main(void){struct mos_strata_disk *out=0;
 assert(mos_model_disk_external(2,6,1,0,0,0));
 assert(mos_model_disk_external(2,6,8,0,0,0));
 assert(!mos_model_disk_external(1,6,1,0,0,0));
 assert(!mos_model_disk_external(2,5,1,0,0,0));
 assert(!mos_model_disk_external(2,6,9,0,0,0));
 assert(!mos_model_disk_external(2,6,0,0,0,0));
 assert(!mos_model_disk_external(2,6,1,512,0,0));
 assert(!mos_model_disk_external(2,6,1,0,1,0));
 assert(!mos_model_disk_external(2,6,1,0,0,1));
 assert(!strcmp(mos_model_disk_name(2),"model-vdb"));
 assert(!mos_model_disk_name(9));
 assert(mos_strata_disk_open("model-vdb",&out)==0x201&&selected==1&&!boot_calls);
 assert(mos_strata_disk_open("vda",&out)==0x101&&selected==0);
 assert(mos_strata_disk_open("model-vdc",&out)==-19&&!boot_calls);
 devices=0;assert(mos_strata_disk_open("model-vda",&out)==-19&&!boot_calls);
 assert(mos_strata_disk_open("vda",&out)==91&&boot_calls==1);
 assert(mos_strata_disk_open("vdi",&out)==-22);
 assert(mos_strata_disk_open("model-boot",&out)==-22&&boot_calls==1);
 role_vda.open=1;assert(mos_strata_disk_open("model-vda",&out)==-16);
 return 0;}
'''
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'select.c').write_text(fixture)
            subprocess.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-Wno-unused-parameter','-I.',str(root/'select.c'),'-o',str(root/'select')],check=True)
            subprocess.run([str(root/'select')],check=True)


if __name__=='__main__':unittest.main()
