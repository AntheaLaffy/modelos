"""Model-private source views and common Image publication, without GPU code."""
import json
from pathlib import Path
import tempfile
import unittest
from models.qwen3_5.image import metadata,tensor_layout,publish,summary,HEADER,VIEW,META_NAME
from kernels.capture.image import native_image,native_descriptor


class HybridImage(unittest.TestCase):
    def fixture(self):
        source=dict(extents=[dict(address=0x1004,offset=0,bytes=64),dict(address=0x2000,offset=64,bytes=64)])
        views=[dict(name='scalar',dtype='torch.float32',shape=[],stride=[],offset=0,bytes=4),
            dict(name='strided',dtype='torch.bfloat16',shape=[2,2],stride=[3,1],offset=12,bytes=10),
            dict(name='alias',dtype='torch.bfloat16',shape=[5],stride=[1],offset=12,bytes=10),
            dict(name='cache',dtype='torch.float32',shape=[4,2],stride=[2,1],offset=64,bytes=32),
            dict(name='coalesced_weight',dtype='torch.bfloat16',shape=[4,4],stride=[4,1],offset=96,bytes=32)]
        config=dict(layer_types=['linear_attention','full_attention'],linear_num_key_heads=1,linear_num_value_heads=2,
            linear_key_head_dim=2,linear_value_head_dim=2,linear_conv_kernel_dim=4,head_dim=8,partial_rotary_factor=0.25,max_position_embeddings=8)
        return source,views,config

    def test_strided_views_aliases_scalars_and_coalesced_regions_have_no_captured_addresses(self):
        source,views,config=self.fixture();at,extents=tensor_layout(source,4096,1);extents[1]=dict(offset=12288,bytes=64,source=64)
        data,n=metadata(source,extents,views,config,3,[],{});self.assertEqual(n,0)
        rows=[VIEW.unpack_from(data,HEADER.size+i*VIEW.size) for i in range(len(views))]
        self.assertEqual((rows[0][2],rows[0][4],rows[0][5]),(0,4100,4));self.assertEqual(rows[1][4:6],rows[2][4:6])
        self.assertEqual(rows[1][4]%4096,0x10);self.assertEqual(rows[4][4]-rows[3][4],32)
        self.assertEqual(at,8192)

    def test_publisher_keeps_all_raw_bytes_and_one_image_with_shared_native_directory(self):
        source,views,config=self.fixture();meta_at,extents=tensor_layout(source,4096,1);extents[1]=dict(offset=12288,bytes=64,source=64)
        data,_=metadata(source,extents,views,config,3,[],{});tensors=[]
        for i,v in enumerate(views):
            r=VIEW.unpack_from(data,HEADER.size+i*VIEW.size);tensors.append(dict(name=v['name'],offset=r[4],bytes=v['bytes'],dtype='RAW'))
        tensors.append(dict(name=META_NAME,offset=meta_at,bytes=len(data),dtype='RAW'))
        blob=b'\x7fELFHOST RECORD ONLY; NO GPU CODE'
        layout=dict(weights_offset=4096,weights_bytes=8192,rope_offset=12288,rope_bytes=64,programs_offset=16384,programs_bytes=4096,bytes=20480,
            tensors=tensors,programs=[dict(role='metadata',entry='not_executable',offset=16384,bytes=len(blob))])
        manifest=dict(layout=layout,configuration=dict(config,vocab_size=16,num_hidden_layers=2,hidden_size=16,intermediate_size=32,num_attention_heads=2,num_key_value_heads=1),
            catalog=dict(key=4,name='host metadata'),serving=dict(context=8,batch=1,kv_tokens=16,prefill_rows=8),
            numerical=dict(max_kv_splits=1),payload=dict(file='image.bin',bytes=20480),hybrid_metadata=dict(offset=meta_at,bytes=len(data)),boundary='inert host records')
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);payload=root/'source.bin';raw=bytes(range(128));payload.write_bytes(raw)
            out=root/'model';m=publish(out,(manifest,payload,extents,[dict(offset=0,blob=blob)],data))
            image=(out/'image.bin').read_bytes();self.assertEqual(len(image),m['payload']['bytes']);self.assertEqual(image[4100:4164],raw[:64])
            report=summary(m,out/'image.bin');self.assertEqual(report['image_bytes'],len(image));self.assertEqual(report['bytes'],len(data))
            self.assertEqual(image[12288:12352],raw[64:]);self.assertEqual(image[meta_at:meta_at+len(data)],data)
            self.assertEqual(image[16384:16384+len(blob)],blob);self.assertEqual(len(list(out.glob('image*.bin'))),1)
            with (out/'image.bin').open('rb') as stream:native_descriptor.read_published(m,stream)
            self.assertEqual(json.loads((out/'image.json').read_text())['layout']['bytes'],len(image))
            with self.assertRaises(FileExistsError):publish(out,(manifest,payload,extents,[],data))


if __name__=='__main__':unittest.main()
