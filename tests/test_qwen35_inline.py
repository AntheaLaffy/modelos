"""In-place metadata publication with inert host records; no GPU instructions."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tests import test_qwen35_image
from models.qwen3_5 import image,inline,extend,specializations
from kernels.capture.image import native_descriptor

class HybridInline(unittest.TestCase):
    def test_writer_preserves_every_model_bank_byte_and_the_single_inode(self):
        source,views,config=test_qwen35_image.HybridImage().fixture()
        meta_at,extents=image.tensor_layout(source,4096,1);extents[1]=dict(offset=12288,bytes=64,source=64)
        data,_=image.metadata(source,extents,views,config,3,[],{});tensors=[]
        for i,v in enumerate(views):
            row=image.VIEW.unpack_from(data,image.HEADER.size+i*image.VIEW.size);tensors.append(dict(name=v['name'],offset=row[4],bytes=v['bytes'],dtype='RAW'))
        tensors.append(dict(name=image.META_NAME,offset=meta_at,bytes=len(data),dtype='RAW'))
        code=b'\x7fELFHOST RECORD ONLY; NO GPU CODE'
        layout=dict(weights_offset=4096,weights_bytes=8192,rope_offset=12288,rope_bytes=64,programs_offset=16384,programs_bytes=4096,bytes=20480,tensors=tensors,
            programs=[dict(role='metadata',entry='not_executable',offset=16384,bytes=len(code))])
        manifest=dict(layout=layout,configuration=dict(config,vocab_size=16,num_hidden_layers=2,hidden_size=16,intermediate_size=32,num_attention_heads=2,num_key_value_heads=1),
            catalog=dict(key=4,name='host metadata'),serving=dict(context=8,batch=1,kv_tokens=16,prefill_rows=8),numerical=dict(max_kv_splits=1),payload=dict(file='image.bin',bytes=20480),
            hybrid_metadata=dict(name=image.META_NAME,offset=meta_at,bytes=len(data)),inputs={})
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);payload=root/'source.bin';payload.write_bytes(bytes(range(128)));out=root/'model'
            old=image.publish(out,(manifest,payload,extents,[dict(offset=0,blob=code)],data));disk=out/'image.bin';before=disk.read_bytes();inode=disk.stat().st_ino
            # This test writes only its inert private fixture; it leases no
            # shared build/Image resource and issues no device operation.
            with patch.object(inline,'build_locks',return_value=contextlib.nullcontext()),patch('sys.argv',['inline',str(out),'--receipt',str(root/'receipt')]),contextlib.redirect_stdout(io.StringIO()):inline.main()
            new=json.loads((out/'image.json').read_text());after=disk.read_bytes();tail=old['runtime_descriptor']['offset']
            self.assertEqual(before[4096:tail],after[4096:tail]);self.assertEqual(disk.stat().st_ino,inode)
            self.assertEqual(sorted(p.name for p in out.iterdir()),['image.bin','image.json'])
            self.assertEqual(new['layout']['tensors'][-1]['inline_bytes'],data.hex());self.assertEqual(new['payload']['bytes'],len(after))
            with disk.open('rb') as stream:native_descriptor.read_published(new,stream)
            with self.assertRaises(ValueError):inline.prepare(out)
            # A subsequent private-schema extension must update its CPU view
            # too, while the same generic directory keeps the model banks.
            bank=root/'compiled.bin';bank.write_bytes(specializations.HEADER.pack(b'MOSSPC01',1,1)+specializations.pack_record(0,'Convolution',[1,1,1,1,1,1,0],[]))
            with patch.object(extend,'build_locks',return_value=contextlib.nullcontext()),patch('sys.argv',['extend',str(out),'--bank',str(bank),'--receipt',str(root/'extended')]),contextlib.redirect_stdout(io.StringIO()):extend.main()
            extended=json.loads((out/'image.json').read_text());schema=(root/'extended/schema.bin').read_bytes()
            self.assertEqual(bytes.fromhex(extended['layout']['tensors'][-1]['inline_bytes']),schema)
            self.assertEqual(extended['hybrid_metadata']['inline_bytes'],len(schema));self.assertEqual(disk.stat().st_ino,inode)
            with disk.open('rb') as stream:native_descriptor.read_published(extended,stream)

if __name__=='__main__':unittest.main()
