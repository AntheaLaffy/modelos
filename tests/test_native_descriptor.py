"""Actual disk directory decoder, with opaque module bytes and no GPU work."""
import copy
import io
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from serve.image.native_descriptor import (encode, publication, append_to_unpublished,
    read_published, publish_v3, HEADER, TENSOR, PROGRAM)
from serve.image.native_image import HEADER as IMAGE_HEADER, apply_catalog


def fixture(family=0):
    config = dict(num_hidden_layers=28 if not family else 36, hidden_size=1024 if not family else 4096,
        intermediate_size=3072 if not family else 12288, num_attention_heads=16 if not family else 32,
        num_key_value_heads=8, head_dim=128, vocab_size=151936, max_position_embeddings=40960,
        rms_norm_eps=1e-6, model_type='qwen3')
    layout = dict(bytes=24576, weights_offset=4096, weights_bytes=8192,
        rope_offset=12288, rope_bytes=4096, programs_offset=16384, programs_bytes=8192,
        tensors=[dict(name='embedding', offset=4096, bytes=8192, shape=[16, 256], dtype='BF16'),
                 dict(name='rope', offset=12288, bytes=4096, shape=[8, 128], dtype='F32')],
        programs=[dict(role='embedding', entry='original_entry', origin='original/module.cubin',
                       offset=16384, bytes=8192, max_sequences=128, dynamic_shared=64),
                  dict(role='assertfail', entry='__assertfail', offset=16384, bytes=8192)])
    if family:
        from serve.image.vllm_programs import FAMILY
        layout['family'] = FAMILY
    return dict(layout=layout, configuration=config, numerical=dict(max_kv_splits=32),
                catalog=dict(key=1+family*2, name='Qwen3-8B' if family else 'Qwen3-0.6B'))


def image_header(manifest):
    layout = manifest['layout']
    return IMAGE_HEADER.pack(b'MOSNAT01', 2, 4096,
        *(layout[k] for k in ('bytes', 'weights_offset', 'weights_bytes', 'rope_offset',
                             'rope_bytes', 'programs_offset', 'programs_bytes')),
        bytes(32), bytes(32), bytes(32), len(layout['tensors']), len(layout['programs']),
        2 if layout.get('family') else 1, manifest['numerical']['max_kv_splits'], bytes(32))


CHECK = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;
#include "os/image/image.h"
static u8 *disk;static u64 disk_size;static unsigned calls;static int failure;
static int role_native_image_stream_read(void *reader,u64 at,void *out,u32 count){
 assert(reader==(void *)7);assert(count && count<=1U<<20 && !(at&511) && !(count&511));
 assert(at<=disk_size&&count<=disk_size-at);calls++;if(failure)return failure;
 memcpy(out,disk+at,count);return 0;
}
#include "os/image/image.h"
int main(int argc,char **argv){
 assert(argc==2);FILE *f=fopen(argv[1],"rb");assert(f);fseek(f,0,SEEK_END);disk_size=ftell(f);rewind(f);
 disk=malloc(disk_size);assert(disk&&fread(disk,1,disk_size,f)==disk_size);fclose(f);
 struct mos_native_descriptor_locator loc,oldloc={.offset=123};loc=oldloc;
 int status=mos_native_descriptor_locate(disk,disk_size,&loc);
 if(status){assert(!memcmp(&loc,&oldloc,sizeof(loc)));free(disk);return 2;}
 struct mos_native_model_header image;memcpy(&image,disk,sizeof(image));
 struct mos_native_descriptor view={.data=(void *)1},old=view;
 status=mos_native_descriptor_parse(disk+loc.offset,loc.bytes,&image,&view);
 if(status){assert(!memcmp(&view,&old,sizeof(view)));free(disk);return 2;}
 for(u32 i=0;i<view.header.tensor_count;i++){
  struct mos_native_tensor_source t;assert(!mos_native_descriptor_tensor(&view,i,&t));
  assert(t.name&&t.bytes&&t.rows&&t.columns);
 }
 for(u32 i=0;i<view.header.program_count;i++){
  struct mos_native_program_source p;assert(!mos_native_descriptor_program(&view,i,&p));assert(p.role&&p.entry&&p.bytes);
 }
 u64 table_bytes=mos_image_native_storage(view.header.bytes,view.header.tensor_count,view.header.program_count);
 assert(table_bytes&&!(table_bytes&7));
 u8 *table_ram=aligned_alloc(512,(table_bytes+511)&~511ULL);assert(table_ram);
 memcpy(table_ram,view.data,view.header.bytes);
 struct mos_native_descriptor table_view=view;table_view.data=table_ram;
 struct mos_image_native_tables tables={.name=(void *)1},oldtables=tables;
 assert(mos_image_native_bind(&table_view,table_ram,table_bytes-1,&tables)==-22);
 assert(!memcmp(&tables,&oldtables,sizeof(tables)));
 assert(mos_image_native_bind(&table_view,table_ram+1,table_bytes,&tables)==-22);
 assert(!mos_image_native_bind(&table_view,table_ram,table_bytes,&tables));
 assert(!strcmp(tables.name,mos_native_descriptor_string(&table_view,table_view.header.name)));
 for(u32 i=0;i<table_view.header.tensor_count;i++){
  struct mos_native_tensor_source t;assert(!mos_native_descriptor_tensor(&table_view,i,&t));
  assert(tables.tensors[i].name==t.name&&tables.tensors[i].offset==t.offset&&tables.tensors[i].bytes==t.bytes);
  assert(tables.tensors[i].rows==t.rows&&tables.tensors[i].columns==t.columns&&tables.tensors[i].dtype==t.dtype);
 }
 for(u32 i=0;i<table_view.header.program_count;i++){
  struct mos_native_program_source p;assert(!mos_native_descriptor_program(&table_view,i,&p));
  assert(tables.programs[i].role==p.role&&tables.programs[i].entry==p.entry&&tables.programs[i].origin==p.origin);
  assert(tables.programs[i].offset==p.offset&&tables.programs[i].bytes==p.bytes);
  assert(tables.programs[i].max_sequences==p.max_sequences&&tables.programs[i].dynamic_shared==p.dynamic_shared);
 }
 assert(!mos_image_native_storage(UINT64_MAX,1,1));
 free(table_ram);
 u64 capacity=(loc.bytes+511)&~511ULL;u8 *ram=malloc(capacity+1);assert(ram);ram[capacity]=0x5a;
 struct mos_native_descriptor_read read={0};view=old;
 /* The selected reader, cursor, backing and output survive errors/pending. */
 failure=-116;assert(mos_native_descriptor_read_poll(&read,(void *)7,disk,disk_size,ram,capacity,&view,role_native_image_stream_read)==-116);
 assert(!read.cursor&&!read.done&&view.data==old.data);failure=0;unsigned before=calls;
 /* Even a rejected read retains the original source/backing identity. */
 assert(mos_native_descriptor_read_poll(&read,(void *)8,disk,disk_size,ram,capacity,&view,role_native_image_stream_read)==-22&&calls==before);
 assert(mos_native_descriptor_read_poll(&read,(void *)7,disk,disk_size,ram+1,capacity,&view,role_native_image_stream_read)==-22&&calls==before);
 u8 oldbyte=disk[sizeof(struct mos_native_model_header)+16];
 disk[sizeof(struct mos_native_model_header)+16]^=1;
 assert(mos_native_descriptor_read_poll(&read,(void *)7,disk,disk_size,ram,capacity,&view,role_native_image_stream_read)==-22&&calls==before);
 disk[sizeof(struct mos_native_model_header)+16]=oldbyte;
 do{status=mos_native_descriptor_read_poll(&read,(void *)7,disk,disk_size,ram,capacity,&view,role_native_image_stream_read);
  if(!read.done)assert(view.data==old.data);
 }while(status==0);
 assert(status==1&&read.done&&view.data==ram&&ram[capacity]==0x5a);
 assert(calls-before==(capacity+(1U<<20)-1)/(1U<<20));before=calls;
 assert(mos_native_descriptor_read_poll(&read,(void *)7,disk,disk_size,ram,capacity,&view,role_native_image_stream_read)==1&&calls==before);
 struct mos_native_descriptor_read small={0};view=old;
 assert(mos_native_descriptor_read_poll(&small,(void *)7,disk,disk_size,ram,capacity-1,&view,role_native_image_stream_read)==-22);
 assert(!small.cursor&&view.data==old.data&&calls==before);
 printf("%u %u %u %u %u %u %s\n",read.view.header.family,read.view.header.layers,
  read.view.header.hidden,read.view.header.batch,read.view.header.tensor_count,read.view.header.program_count,
  mos_native_descriptor_string(&read.view,read.view.header.name));
 free(ram);free(disk);return 0;
}
'''


class NativeDescriptor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        (cls.root/'check.c').write_text(CHECK)
        cls.decoder = cls.root/'image.a'
        subprocess.run(['rustc','--edition=2021','--crate-type=staticlib',
                        str(Path('tests/image_host.rs')), '-Cpanic=abort',
                        '-Copt-level=1','-o',str(cls.decoder)],check=True)
        subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror',
                        '-fsanitize=address,undefined', '-I.', str(cls.root/'check.c'),
                        str(cls.decoder),'-ldl','-lpthread','-lm','-o', str(cls.root/'check')], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def run_image(self, data, expected=0):
        (self.root/'input.bin').write_bytes(data)
        result = subprocess.run([str(self.root/'check'), str(self.root/'input.bin')],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, expected, result.stderr)
        return result.stdout.strip()

    def published(self, manifest):
        page, descriptor, info = publication(manifest, image_header(manifest))
        data = bytearray(info['image_bytes'])
        data[:4096] = page
        data[info['offset']:info['offset']+len(descriptor)] = descriptor
        return data, info

    def test_actual_rust_reader_accepts_two_families_and_preserves_bank_offsets(self):
        for family in (0, 1):
            manifest = fixture(family)
            data, info = self.published(manifest)
            parsed = IMAGE_HEADER.unpack(data[:IMAGE_HEADER.size])
            original = IMAGE_HEADER.unpack(image_header(manifest))
            self.assertEqual(parsed[4:], original[4:])
            self.assertEqual(parsed[1], 3)
            self.assertGreater(parsed[3], original[3])
            self.assertEqual(self.run_image(data).split()[:5],
                             [str(family), str(manifest['configuration']['num_hidden_layers']),
                              str(manifest['configuration']['hidden_size']), '128', '2'])
            self.assertEqual(info['offset'], original[3])

    def test_actual_unpublished_writer_preserves_every_original_payload_byte(self):
        manifest = fixture()
        original = image_header(manifest).ljust(4096, b'\0') + bytes(range(256))*80
        stream = io.BytesIO(original)
        new = append_to_unpublished(stream, dict(manifest, payload=dict(file='image.bin', bytes=len(original))))
        self.assertEqual(stream.getvalue()[4096:len(original)], original[4096:])
        self.assertEqual(new['payload']['bytes'], len(stream.getvalue()))
        self.assertEqual(new['layout']['weights_offset'], manifest['layout']['weights_offset'])
        self.run_image(stream.getvalue())
        self.assertNotIn('runtime_descriptor', manifest)

    def test_builder_reads_the_same_directory_without_catalogue_substitution(self):
        manifest = fixture()
        data, info = self.published(manifest)
        published = dict(manifest, layout=dict(manifest['layout'], bytes=len(data)),
                         payload=dict(file='image.bin', bytes=len(data)))
        stream = io.BytesIO(data);stream.seek(37)
        header = read_published(published, stream)
        self.assertEqual(IMAGE_HEADER.unpack(header)[1], 3)
        self.assertEqual(stream.tell(), 37)
        for change in ('identity', 'geometry', 'numerical', 'tail', 'bytes'):
            changed = copy.deepcopy(published);raw=bytearray(data)
            if change == 'identity':changed['catalog']['name'] = 'another-model'
            elif change == 'geometry':changed['configuration']['hidden_size'] *= 2
            elif change == 'numerical':changed['numerical']['max_kv_splits'] = 16
            elif change == 'tail':raw = raw[:-512]
            else:raw[info['offset']+info['bytes']-2] ^= 1
            stream = io.BytesIO(raw);stream.seek(19)
            with self.subTest(change=change), self.assertRaises(ValueError):read_published(changed, stream)
            self.assertEqual(stream.tell(), 19)

    def test_explicit_upgrade_preserves_original_banks_and_never_overwrites_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source';source.mkdir()
            manifest=fixture();manifest['payload']=dict(file='image.bin', bytes=manifest['layout']['bytes'])
            original=image_header(manifest).ljust(4096,b'\0')+bytes(range(256))*80
            (source/'image.bin').write_bytes(original)
            (source/'image.json').write_text(json.dumps(manifest))
            catalog=root/'model.toml';catalog.write_text('name="Qwen3-0.6B"\nkey=1\n')
            published=publish_v3(source,root/'new',catalog)
            self.assertEqual((source/'image.bin').read_bytes(), original)
            self.assertEqual(json.loads((source/'image.json').read_text()), manifest)
            data=(root/'new/image.bin').read_bytes()
            self.assertEqual(data[4096:len(original)],original[4096:])
            self.run_image(data)
            with (root/'new/image.bin').open('rb') as stream:header=read_published(published,stream)
            self.assertEqual(header[:8], b"MOSNAT01")
            with self.assertRaises(FileExistsError):publish_v3(source,root/'new',catalog)
            self.assertEqual((root/'new/image.bin').read_bytes(),data)

    def test_actual_reader_rejects_corrupt_range_count_names_and_geometry_without_output(self):
        original, info = self.published(fixture())
        descriptor_at = info['offset']
        mutations = [(0, b'FOREIGN!'), (8, struct.pack('<I', 9)), (168, struct.pack('<I', 0xffffffff)),
                     (216+8, struct.pack('<Q', (1 << 64)-4096)),
                     (descriptor_at+16, struct.pack('<Q', info['bytes']+1)),
                     (descriptor_at+32, struct.pack('<I', 7)),
                     (descriptor_at+32+5*4, struct.pack('<I', 0)),
                     (descriptor_at+32+19*4, struct.pack('<I', 0xfffffff0)),
                     (descriptor_at+HEADER.size, struct.pack('<I', 1)),
                     (descriptor_at+HEADER.size+8, struct.pack('<Q', (1 << 64)-1)),
                     (descriptor_at+HEADER.size+TENSOR.size, original[descriptor_at+HEADER.size:descriptor_at+HEADER.size+4]),
                     (descriptor_at+HEADER.size+2*TENSOR.size+12, struct.pack('<I', 2))]
        for at, replacement in mutations:
            with self.subTest(at=at):
                data = bytearray(original);data[at:at+len(replacement)] = replacement
                self.run_image(data, 2)
        for size in (len(original)-512, 4096):
            self.run_image(original[:size], 2)

    def test_directory_read_yields_at_one_mib_and_keeps_exact_source(self):
        manifest = fixture()
        manifest['layout']['programs'][0]['entry'] = 'entry_' + 'a'*(2 << 20)
        data, _ = self.published(manifest)
        self.run_image(data)

    def test_packer_rejects_ambiguous_or_unowned_descriptors(self):
        for change in ('duplicate_tensor', 'duplicate_program', 'outside', 'shape', 'origin', 'capacity', 'identity'):
            manifest = fixture()
            if change == 'duplicate_tensor':manifest['layout']['tensors'].append(copy.deepcopy(manifest['layout']['tensors'][0]))
            elif change == 'duplicate_program':manifest['layout']['programs'].append(copy.deepcopy(manifest['layout']['programs'][0]))
            elif change == 'outside':manifest['layout']['programs'][0]['offset'] = 4096
            elif change == 'shape':manifest['layout']['tensors'][0]['shape'] = [2, 2]
            elif change == 'origin':manifest['layout']['programs'][0]['origin'] = 'bad\0origin'
            elif change == 'capacity':manifest['serving'] = dict(batch=0)
            else:manifest.pop('catalog')
            with self.subTest(change=change), self.assertRaises(ValueError):encode(manifest)
        manifest = fixture()
        changed = list(IMAGE_HEADER.unpack(image_header(manifest)))
        changed[15] = 2
        with self.assertRaisesRegex(ValueError, 'numerical policy'):
            publication(manifest, IMAGE_HEADER.pack(*changed))

    def test_actual_retained_model_manifests_roundtrip_without_reading_weight_or_module_payloads(self):
        sources = [('qwen3-0.6b-native-image-runtime-v3-r1', 'qwen3-0.6b.toml', 0, 28, 1024, 128),
                   ('qwen3-8b-native-image-runtime-v3-r1', 'qwen3-8b.toml', 1, 36, 4096, 16)]
        for name, catalog, family, layers, hidden, batch in sources:
            path = Path('/workspaces/modelos/assets')/name/'image.json'
            manifest = apply_catalog(json.loads(path.read_text()), Path('models/catalog')/catalog)
            # Only directory bytes are allocated, not the multi-GiB model.
            raw = encode(manifest)
            header = HEADER.unpack(raw[:HEADER.size])
            self.assertEqual((header[5], header[6], header[7], header[16]), (family, layers, hidden, batch))
            # Read the already-published v3 header/directory from the current
            # sole Image, never republish it or read weights/module payloads.
            with (path.parent/manifest['payload']['file']).open('rb') as stream:
                page=read_published(manifest,stream)
                info=manifest['runtime_descriptor'];stream.seek(info['offset'])
                data=stream.read(info['bytes'])
            self.assertEqual(data,raw)
            cfile = self.root/'real.c'
            cfile.write_text('''#include <assert.h>\n#include <stdbool.h>\n#include <stdint.h>\n#include <stddef.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\ntypedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;\n#include "os/image/image.h"\n#include "models/qwen3/qwen3.h"\nint main(int argc,char **argv){assert(argc==3);FILE*f=fopen(argv[1],"rb");assert(f);struct mos_native_model_header h;assert(fread(&h,1,sizeof(h),f)==sizeof(h));fclose(f);f=fopen(argv[2],"rb");assert(f);fseek(f,0,SEEK_END);long n=ftell(f);rewind(f);u8*b=malloc(n);assert(b&&fread(b,1,n,f)==(size_t)n);fclose(f);struct mos_native_descriptor d;assert(!mos_native_descriptor_parse(b,n,&h,&d));assert(d.header.tensor_count==h.tensors&&d.header.program_count==h.programs);assert(!mos_model_qwen3_admit(&d));free(b);return 0;}\n''')
            (self.root/'page.bin').write_bytes(page)
            (self.root/'directory.bin').write_bytes(data)
            subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror',
                            '-fsanitize=address,undefined', '-I.', str(cfile), str(self.decoder),'-ldl','-lpthread','-lm','-o', str(self.root/'real')], check=True)
            subprocess.run([str(self.root/'real'), str(self.root/'page.bin'), str(self.root/'directory.bin')], check=True)


if __name__ == '__main__':unittest.main()
