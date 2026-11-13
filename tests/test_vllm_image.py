"""Metadata-only 8B Image layouts; no weight/image allocation or GPU work.

Rotary receipt tests use explicitly opaque CPU fixture data. They validate the
input protocol, and are NOT a production rotary artifact or parity evidence.
"""
import copy
import json
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

from serve.image.native_image import layout, emit_header, emit_core, HEADER
from serve.image.native_model import groups
from serve.image.native_rotary import admit
from serve.image.vllm_image import admit_rotary, NUMERICAL, ROTARY_SOURCE_CLASS, validate_numerical
from serve.image.vllm_programs import FAMILY, CONFIGURATION, collect
from tests.test_vllm_programs import DIRECTORIES, FAULT


class VllmImageInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cursor=0; objects={}
        for name,sources in groups(CONFIGURATION).items():
            shape=[sum(s[0] for _,s in sources), *sources[0][1][1:]]
            size=math.prod(shape)*2;cursor=(cursor+4095)&~4095
            objects[name]=dict(shape=shape,dtype='BF16',offset=cursor,bytes=size);cursor+=size
        cls.weights=dict(format='modelos-native-weights-v1',configuration=CONFIGURATION,
            payload=dict(bytes=cursor),objects=objects)
        rows=[]; modules={};cursor=0
        for source in collect(DIRECTORIES, FAULT):
            row={k:v for k,v in source.items() if k not in ('path','provenance')}
            origin=row['origin'];size=source['path'].stat().st_size
            if origin not in modules:
                cursor=(cursor+4095)&~4095;modules[origin]=cursor;cursor+=size
            rows.append(dict(row,offset=modules[origin],bytes=size))
        cls.programs=dict(format='modelos-native-programs-v1',family=FAMILY,
            payload=dict(bytes=cursor),programs=rows)

    def test_full_8b_metadata_uses_bf16_rotary_and_explicit_family_c_header(self):
        image=layout(self.weights,self.programs)
        self.assertEqual(image['family'],FAMILY)
        self.assertEqual(len(image['tensors']),292)
        rope=next(t for t in image['tensors'] if t['name']=='rotary.cos_sin')
        self.assertEqual((rope['dtype'],rope['shape'],rope['bytes']),('BF16',[40960,128],10485760))
        self.assertEqual(image['rope_bytes'],10485760)
        self.assertEqual(image['programs_offset'],(image['rope_offset']+10485760+4095)&~4095)
        manifest=dict(layout=image,configuration=CONFIGURATION,numerical=NUMERICAL)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);emit_header(manifest,root/'data.h')
            (root/'check.c').write_text('#include <stdint.h>\n#include <string.h>\n'
                'typedef uint8_t u8;typedef uint32_t u32;typedef uint64_t u64;\n'
                '#include "serve/engine/native-image.h"\n#include "data.h"\n'
                '_Static_assert(MOS_NATIVE_PROGRAM_FAMILY==1,"family");\n'
                '_Static_assert(MOS_NATIVE_LAYERS==36,"layers");\n'
                '_Static_assert(sizeof(struct mos_native_model_header)==216,"disk header unchanged");\n'
                'int main(void){return sizeof(native_program_sources)/sizeof(native_program_sources[0])!=22 || '
                'native_tensor_sources[291].dtype!=0 || native_tensor_sources[291].bytes!=10485760 || '
                'strlen(native_program_sources[0].origin)==0;}\n')
            subprocess.run(['cc','-std=c11','-Wall','-Wextra','-Werror','-I',str(Path.cwd()),str(root/'check.c'),'-o',str(root/'check')],check=True)
            subprocess.run([str(root/'check')],check=True)
        self.assertEqual(HEADER.size,216)

    def test_mixed_family_wrong_model_and_legacy_rope_cannot_enter_vllm_header(self):
        programs=copy.deepcopy(self.programs);programs['family']='unknown'
        with self.assertRaisesRegex(ValueError,'family'):layout(self.weights,programs)
        programs=copy.deepcopy(self.programs);programs.pop('family')
        with self.assertRaises(ValueError):layout(self.weights,programs)
        weights=copy.deepcopy(self.weights);weights['configuration']=dict(CONFIGURATION,hidden_size=1024)
        with self.assertRaisesRegex(ValueError,'configuration'):layout(weights,self.programs)
        image=layout(self.weights,self.programs)
        next(t for t in image['tensors'] if t['name']=='rotary.cos_sin')['dtype']='F32'
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError,'BF16'):
                emit_header(dict(layout=image,configuration=CONFIGURATION,numerical=NUMERICAL),Path(temporary)/'bad.h')
        for value in (None,dict(NUMERICAL,backend='triton'),dict(NUMERICAL,max_kv_splits=1),dict(NUMERICAL,device_sms=True)):
            with self.assertRaises(ValueError):validate_numerical(value)

    def test_core_emitter_uses_same_family_numerics_as_input_header(self):
        image=layout(self.weights,self.programs)
        manifest=dict(layout=image,configuration=CONFIGURATION,numerical=NUMERICAL,
            catalog=dict(name='Qwen3-8B',key=3),serving=dict(batch=16,kv_tokens=32768))
        def header(backend,splits=32):
            return HEADER.pack(b'MOSNAT01',2,4096,
                *[image[k] for k in ('bytes','weights_offset','weights_bytes','rope_offset',
                    'rope_bytes','programs_offset','programs_bytes')],
                bytes(32),bytes(32),bytes(32),len(image['tensors']),len(image['programs']),
                backend,splits,bytes(32))
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'image.rs'
            emit_core(manifest,header(2),32<<30,output)
            self.assertIn('const IMAGE_KEY:u64=3;',output.read_text())
            self.assertIn('max_batch:16',output.read_text())
            for value in (header(1),header(2,1)):
                with self.assertRaisesRegex(ValueError,'semantic input header'):
                    emit_core(manifest,value,32<<30,output)
            wrong=dict(manifest,layout=dict(image,family='unknown'))
            with self.assertRaisesRegex(ValueError,'program family'):
                emit_core(wrong,header(2),32<<30,output)
            # The legacy Triton contract remains separate from original FA2.
            legacy=copy.deepcopy(manifest);legacy['layout'].pop('family')
            from serve.image.native_numerics import from_command
            legacy['numerical']=from_command(json.dumps(['worker','--attention-backend','triton',
                '--triton-attention-num-kv-splits','32']))
            emit_core(legacy,header(1),32<<30,output)
            with self.assertRaisesRegex(ValueError,'semantic input header'):
                emit_core(legacy,header(2),32<<30,output)

    def test_bf16_protocol_requires_producer_shape_and_complete_extent(self):
        with self.assertRaisesRegex(ValueError,'requires'):admit_rotary(None,CONFIGURATION)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            # Opaque CPU protocol fixture, NOT actual coefficients/production evidence.
            payload=bytes(40960*128*2);(root/'rotary.bin').write_bytes(payload)
            meta=dict(format='modelos-vllm8b-rotary-v1',family=FAMILY,pass_=True,dtype='BF16',
                shape=[40960,128],configuration=CONFIGURATION,
                producer=dict(engine='vllm',version='0.32.0',device='cuda',device_sms=170,source_class=ROTARY_SOURCE_CLASS),
                payload=dict(file='rotary.bin',bytes=len(payload),))
            (root/'rotary.json').write_text(json.dumps(meta))
            self.assertEqual(admit_rotary(root,CONFIGURATION)[0],root/'rotary.bin')
            with self.assertRaisesRegex(ValueError,'F32'):admit(root)
            for key,value in [('dtype','F32'),('shape',[8192,128]),('pass_',False),('producer',{}),('family','legacy')]:
                changed=dict(meta,**{key:value});(root/'rotary.json').write_text(json.dumps(changed))
                with self.subTest(key=key),self.assertRaises(ValueError):admit_rotary(root,CONFIGURATION)
            (root/'rotary.json').write_text(json.dumps(meta))
            with (root/'rotary.bin').open('r+b')as stream:stream.truncate(512)
            with self.assertRaisesRegex(ValueError,'truncated'):admit_rotary(root,CONFIGURATION)


if __name__=='__main__':unittest.main()
