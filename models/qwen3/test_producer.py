"""Actual Qwen3 checkpoint packing, with exact source bytes and no GPU."""
import json
from pathlib import Path
import tempfile
import unittest


class CheckpointPacking(unittest.TestCase):
    def test_native_weight_layout_validates_hf_sources_without_a_graph_or_gpu_addresses(self):
        import copy
        import struct
        from kernels.capture.image.metadata import read_json
        from models.qwen3.producer import layout

        config = dict(
            hidden_size=1024,
            intermediate_size=3072,
            num_hidden_layers=28,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
            tie_word_embeddings=True,
            max_position_embeddings=40960,
            rms_norm_eps=1e-6,
            rope_theta=1000000,
            torch_dtype="bfloat16",
            hidden_act="silu",
            model_type="qwen3",
            attention_bias=False,
            use_sliding_window=False,
        )
        shapes = {
            "lm_head.weight": [151936, 1024],
            "model.embed_tokens.weight": [151936, 1024],
            "model.norm.weight": [1024],
        }
        # Independent HF checkpoint vocabulary, not the target packed layout.
        source_shapes = {
            "input_layernorm.weight": [1024],
            "post_attention_layernorm.weight": [1024],
            "self_attn.q_norm.weight": [128],
            "self_attn.k_norm.weight": [128],
            "self_attn.q_proj.weight": [2048, 1024],
            "self_attn.k_proj.weight": [1024, 1024],
            "self_attn.v_proj.weight": [1024, 1024],
            "self_attn.o_proj.weight": [1024, 2048],
            "mlp.gate_proj.weight": [3072, 1024],
            "mlp.up_proj.weight": [3072, 1024],
            "mlp.down_proj.weight": [1024, 3072],
        }
        for layer in range(28):
            shapes.update(
                {f"model.layers.{layer}.{name}": dims for name, dims in source_shapes.items()}
            )
        tensors, end = {}, 0
        for name, shape in shapes.items():
            size = 2
            for dimension in shape:
                size *= dimension
            tensors[name] = dict(dtype="BF16", shape=shape, data_offsets=[end, end + size])
            end += size
        self.assertEqual((len(tensors), end), (311, 1503264768))
        objects, size = layout(config, tensors, end)
        self.assertEqual((len(objects), size), (227, 1192429568))
        self.assertEqual(objects["lm_head.weight"]["alias_of"], "model.embed_tokens.weight")
        qkv = objects["model.layers.4.self_attn.qkv_proj.weight"]
        self.assertEqual(qkv["shape"], [4096, 1024])
        self.assertEqual(
            [x["name"] for x in qkv["sources"]],
            [f"model.layers.4.self_attn.{kind}_proj.weight" for kind in ("q", "k", "v")],
        )
        for obj in objects.values():
            self.assertNotIn("va", obj)
            if "offset" in obj:
                self.assertEqual(obj["offset"] % 4096, 0)
        with self.assertRaises(ValueError):
            layout(dict(config,hidden_size=True),tensors,end)
        untied,_=layout(dict(config,tie_word_embeddings=False),tensors,end)
        self.assertNotIn('alias_of',untied['lm_head.weight'])
        self.assertNotEqual(untied['lm_head.weight']['offset'],untied['model.embed_tokens.weight']['offset'])
        for field, value in [("dtype", "F32"), ("shape", [1024]), ("data_offsets", [0, 311164928])]:
            broken = copy.deepcopy(tensors)
            broken["model.embed_tokens.weight"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                layout(config, broken, end)
        with self.assertRaises(ValueError):
            layout(config, tensors, end + 2)
        for invalid in ['{"a":1,"a":2}', '{"a":NaN}']:
            with self.assertRaises(ValueError):
                read_json(invalid)

        from kernels.capture.image.native_image import (
            layout as image_layout,
            rotary_rows,
            HEADER,
        )
        from kernels.capture.image.native_numerics import from_command

        numerical = from_command(
            json.dumps(
                ["worker", "--attention-backend", "triton", "--triton-attention-num-kv-splits", "2"]
            )
        )
        from kernels.capture.image.native_programs import PRODUCTION

        weight_meta = dict(
            format="modelos-native-weights-v1",
            configuration=dict(config, max_position_embeddings=40960),
            payload=dict(bytes=size),
            objects=objects,
        )
        names = [(role, entry) for role, _, entry in PRODUCTION]
        names += [("metadata", "get_num_kv_splits_triton"), ("assertfail", "__assertfail"), ("assertfail_asm", "__cuda_syscall_asmFuncs")]
        program_meta = dict(
            format="modelos-native-programs-v1",
            payload=dict(bytes=(len(names) - 1) * 4096 + 64),
            programs=[
                dict(role=role, entry=entry, offset=i * 4096, bytes=64)
                for i, (role, entry) in enumerate(names)
            ],
        )
        image = image_layout(weight_meta, program_meta)
        specialized = copy.deepcopy(program_meta)
        specialized["programs"][1]["entry"]="producer_rms_norm_for_actual_hidden_width"
        specialized_image=image_layout(weight_meta,specialized)
        self.assertEqual(specialized_image["programs"][1]["entry"],
                         specialized["programs"][1]["entry"])
        self.assertEqual(
            (HEADER.size, len(image["tensors"]), len(image["programs"])), (216, 228, 31)
        )
        # Distinct entry symbols can share exactly one identical ELF module.
        alias = copy.deepcopy(program_meta)
        alias["programs"][0]["file"] = "shared.cubin"
        alias["programs"][1].update(offset=0, file="shared.cubin")
        shared = image_layout(weight_meta, alias)
        self.assertEqual(shared["programs"][0]["offset"], shared["programs"][1]["offset"])
        overlap = copy.deepcopy(program_meta)
        overlap["programs"][0]["bytes"] = 4097
        with self.assertRaises(ValueError):
            image_layout(weight_meta, overlap)
        self.assertEqual(image["bytes"] % 4096, 0)
        self.assertLess(image["bytes"] - image["programs_offset"] - image["programs_bytes"], 4096)
        self.assertEqual(image["tensors"][-1]["shape"], [40960, 128])
        self.assertEqual(next(rotary_rows(dict(config,max_position_embeddings=40960,rope_theta=1000000))), struct.pack("<128f", *([1.0] * 64 + [0.0] * 64)))
        for row in image["tensors"] + image["programs"]:
            self.assertNotIn("va", row)
            self.assertLessEqual(row["offset"] + row["bytes"], image["bytes"])
        bad = copy.deepcopy(weight_meta)
        bad["objects"]["lm_head.weight"]["alias_of"] = "model.norm.weight"
        with self.assertRaises(ValueError):
            image_layout(bad, program_meta)
        bad = copy.deepcopy(weight_meta)
        bad["objects"]["model.norm.weight"]["offset"] = 0
        with self.assertRaises(ValueError):
            image_layout(bad, program_meta)
        bad = copy.deepcopy(program_meta)
        bad["programs"][-1] = dict(bad["programs"][0])
        with self.assertRaises(ValueError):
            image_layout(weight_meta, bad)

    def test_sharded_weights_keep_cross_file_qkv_order_and_untied_head(self):
        import struct,math
        from models.qwen3.producer import prepare
        config=dict(hidden_size=4,intermediate_size=8,num_hidden_layers=1,
            num_attention_heads=2,num_key_value_heads=1,head_dim=2,vocab_size=8,tie_word_embeddings=False)
        shapes={'model.embed_tokens.weight':[8,4],'model.norm.weight':[4],'lm_head.weight':[8,4]}
        prefix='model.layers.0.'
        for name,shape in [('input_layernorm.weight',[4]),('post_attention_layernorm.weight',[4]),
            ('self_attn.q_norm.weight',[2]),('self_attn.k_norm.weight',[2]),('self_attn.q_proj.weight',[4,4]),
            ('self_attn.k_proj.weight',[2,4]),('self_attn.v_proj.weight',[2,4]),('self_attn.o_proj.weight',[4,4]),
            ('mlp.gate_proj.weight',[8,4]),('mlp.up_proj.weight',[8,4]),('mlp.down_proj.weight',[4,8])]:shapes[prefix+name]=shape
        raw={name:struct.pack('<H',index+1)*math.prod(shape) for index,(name,shape) in enumerate(shapes.items())}
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);mapping={}
            for shard in range(2):
                header={};blob=b'';filename='part-'+str(shard)+'.safetensors'
                for name in list(shapes)[shard::2]:
                    header[name]=dict(dtype='BF16',shape=shapes[name],data_offsets=[len(blob),len(blob)+len(raw[name])])
                    blob+=raw[name];mapping[name]=filename
                encoded=json.dumps(header).encode();(root/filename).write_bytes(struct.pack('<Q',len(encoded))+encoded+blob)
            (root/'index.json').write_text(json.dumps(dict(weight_map=mapping)))
            (root/'config.json').write_text(json.dumps(config))
            packed=prepare(root/'index.json',root/'config.json',root/'out')
            with (root/'out/weights.bin').open('rb') as stream:
                qkv=packed['objects'][prefix+'self_attn.qkv_proj.weight'];stream.seek(qkv['offset'])
                self.assertEqual(stream.read(qkv['bytes']),b''.join(raw[prefix+'self_attn.'+kind+'_proj.weight'] for kind in ['q','k','v']))
                head=packed['objects']['lm_head.weight'];stream.seek(head['offset'])
                self.assertEqual(stream.read(head['bytes']),raw['lm_head.weight'])
                self.assertNotIn('alias_of',head)
            self.assertEqual(len(packed['checkpoint']['files']),2)

    def test_native_weight_copy_preserves_source_bytes_and_rejects_truncation(self):
        import io
        from models.qwen3.producer import copy_ranges

        source = io.BytesIO(bytes(range(32)))
        output = io.BytesIO()
        chunks = [dict(offset=8, bytes=8), dict(offset=0, bytes=4)]
        expected = bytes(range(8, 16)) + bytes(range(4))
        self.assertIsNone(copy_ranges(source, output, 0, chunks))
        self.assertEqual(output.getvalue(), expected)
        with self.assertRaisesRegex(ValueError, "truncated"):
            copy_ranges(io.BytesIO(b"short"), io.BytesIO(), 0, chunks)


if __name__ == '__main__':
    unittest.main()
