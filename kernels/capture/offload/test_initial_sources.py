# SPDX-License-Identifier: MIT
"""Actual indexed raw/file/zero pages feed the existing Image data producer."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from types import SimpleNamespace
from kernels.capture.offload.program_family import prepare as family
from kernels.capture.image.catalog import compile_catalog
from kernels.capture.image.initializers import prepare as image_data, prompt_chunk
from kernels.capture.image.metadata import source_arguments
from kernels.capture.offload.initial_sources import prepare,EVENT,FILE,MISSING

class InitialSources(unittest.TestCase):
    def test_auto_prompt_chunk_comes_from_the_same_captures_prefill_rows(self):
        graphs=dict(templates=[dict(kind=0,rows=8),dict(kind=4,rows=1515),dict(kind=4,rows=32768)])
        self.assertEqual(prompt_chunk(['--prefill','auto'],graphs),32768)
        self.assertEqual(prompt_chunk(['--prefill','512'],graphs),512)
        self.assertEqual(prompt_chunk(['--prefill','auto'],dict(templates=list(reversed(graphs['templates'])))),32768)
        with self.assertRaises(ValueError):
            prompt_chunk(['--prefill','auto'],dict(templates=[dict(kind=0,rows=8)]))

    def fixture(self,d):
        (d/'capture-config.json').write_text(json.dumps(dict(args=['--max-context','262144'])))
        files={"/pack/dense.bin":dict(bytes=4096,extents=[
            dict(offset=0,sector=0,bytes=1536),dict(offset=1536,sector=8,bytes=2560)])}
        catalog,meta=compile_catalog(files,[dict(name="source/dense",file="/pack/dense.bin",
                                      offset=0,bytes=4096,kind=2)],16384)
        (d/"catalog.bin").write_bytes(catalog);(d/"catalog.json").write_text(json.dumps(meta))
        (d/"pack.bin").write_bytes(bytes(16384))
        event=EVENT.pack(0x31544c4d,48,10,0,1,4096,1,0,16)+struct.pack("<QQ",0,0)
        (d/"record.bin").write_bytes(bytes(4096)+b"R"*4096+event)
        (d/"pages7.bin").write_bytes(struct.pack("<3Q",4096,FILE|(8192+EVENT.size),0))
        (d/"pages8.bin").write_bytes(struct.pack("<Q",MISSING))
        def allocation(memory,size):
            p=bytearray(72);struct.pack_into("<Q",p,64,size)
            return dict(memory=memory,params=p.hex())
        maps=[dict(va=0x30000,bytes=4096,offset=0,memory=8),
              dict(va=0x50000,bytes=12288,offset=0,memory=7),
              dict(va=0x10000,bytes=12288,offset=0,memory=7)]
        state=dict(format="modelos-strata-state-v1",raw=str(d/"record.bin"),
            files={"1":dict(path="/model/pack/dense.bin",bytes=4096)},
            cpu_mappings={"1":dict(cpu=0x800000,bytes=12288,memory=7),
                          "2":dict(cpu=0x900000,bytes=4096,memory=8)},
            tier_maps=[dict(seq=9,layer=0,experts=[dict(ram=0x900000,gpu=0x30000,slot=0)]),
                       dict(seq=21,layer=0,experts=[dict(ram=0x800000,gpu=0x10000,slot=0)])],
            model_memory={"strata-model-initial-20":[
                dict(host=0,address=0x30000,bytes=4096),
                dict(host=0,address=0x10003,bytes=4093),
                dict(host=1,address=0x800003,bytes=4093),
                dict(host=0,address=0x11000,bytes=4113)]},
            checkpoints=[dict(label="strata-model-initial-20",seq=20,
                allocations=[allocation(8,4096),allocation(7,12288)],gpu_mappings=maps,
                coverage=[dict(mapping=1,index=str(d/"pages7.bin")),
                          dict(mapping=2,index=str(d/"pages8.bin"))])])
        path=d/"state.json";path.write_text(json.dumps(state))
        return path,state

    def run_producer(self,d,name="out"):
        return prepare(d/"state.json",d/"catalog.bin",d/"pack.bin",d,"Flash",d/name)

    def test_run_configuration_formats_are_explicit_and_unambiguous(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            with self.assertRaises(ValueError):source_arguments(d)
            for name in ("config.json","capture-config.json"):
                (d/name).write_text(json.dumps(dict(args=["--max-context","262144"])))
                self.assertEqual(source_arguments(d),["--max-context","262144"])
                (d/name).unlink()
            for name in ("config.json","capture-config.json"):
                (d/name).write_text(json.dumps(dict(args=["--max-context","262144"])))
            with self.assertRaises(ValueError):source_arguments(d)

    def test_exact_owned_pages_and_catalog_extents_reach_one_image_path(self):
        with tempfile.TemporaryDirectory(prefix="modelos-initial-source-") as t:
            d=Path(t);path,state=self.fixture(d);r=self.run_producer(d)
            self.assertEqual(r["excluded_expert_allocations"],[8])
            self.assertEqual(len(r["banks"]),1)
            self.assertEqual(r["banks"][0]["initial_spans"],[[3,8209]])
            self.assertEqual(len(r["banks"][0]["aliases"]),2)
            self.assertIsNone(r["banks"][0]["host_bank"])
            self.assertEqual([(s["kind"],s["offset"],s["bytes"]) for s in r["spans"]],
                             [("raw",3,4093),("pack",4096,1536),("pack",5632,2560),("zero",8192,17)])
            self.assertEqual([(s["source"],s["logical"]) for s in r["spans"] if s["kind"]=="pack"],
                             [(0,0),(4096,1536)])
            self.assertEqual((d/"out/raw.bin").read_bytes(),b"R"*4093)
            self.assertEqual((r["raw_bytes"],r["source_bytes"],r["bytes"]),(4093,4096,8206))
            payload,report=image_data(dict(manifest=str(d/"out/image.json")),d/"data.h")
            self.assertEqual(payload.read_bytes(),b"R"*4093)
            self.assertEqual((report["objects"],report["aliases"],report["spans"]),(1,2,4))
            self.assertEqual([s["source"] for s in report["source"]["spans"] if s["kind"]==2],[0,1536])
            with self.assertRaises(FileExistsError):self.run_producer(d)
            self.assertEqual(json.loads(path.read_text()),state)

    def test_missing_owned_mapping_or_partial_alias_fails_before_output(self):
        for change in ("gap","owned","alias"):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as t:
                d=Path(t);path,state=self.fixture(d)
                if change=="gap":state["gaps"]={"missing_source_write":1}
                elif change=="owned":state["model_memory"]["strata-model-initial-20"][1]["address"]=0xf0000
                else:state["checkpoints"][0]["gpu_mappings"][1]["offset"]=4096
                path.write_text(json.dumps(state))
                with self.assertRaises(ValueError):self.run_producer(d)
                self.assertFalse((d/"out").exists())

    def test_family_rejects_another_capture_without_address_relocation(self):
        for wrong in ("data","live","banks"):
            with self.subTest(wrong=wrong),tempfile.TemporaryDirectory() as t:
                d=Path(t);path,state=self.fixture(d)
                state["checkpoints"].append(dict(state["checkpoints"][0],label="strata-done-30"))
                path.write_text(json.dumps(state));result=self.run_producer(d)
                live=dict(source_state=str(path.resolve()),source_run=str(d.resolve()))
                (d/"live.json").write_text(json.dumps(live))
                (d/"streams.json").write_text(json.dumps(dict(source_state=str(path.resolve()))))
                for name in ("programs","banks"):
                    (d/name).mkdir();(d/name/"image.json").write_text(json.dumps(dict(source_state=str(path.resolve()))))
                target=d/("out/image.json" if wrong=="data" else "live.json" if wrong=="live" else "banks/image.json")
                changed=json.loads(target.read_text());changed["source_state"]=str(d/"different-state.json")
                target.write_text(json.dumps(changed))
                args=SimpleNamespace(state=str(path),data=str(d/"out/image.json"),live=str(d/"live.json"),
                     streams=str(d/"streams.json"),programs=str(d/"programs"),banks=str(d/"banks"),
                     run=str(d),output=str(d/"family"))
                with self.assertRaisesRegex(ValueError,"same exact source capture"):family(args)
                self.assertFalse((d/"family").exists())

    def test_foreign_file_pages_never_publish_and_keep_partial_raw(self):
        for change in ("file","future","missing"):
            with self.subTest(change=change),tempfile.TemporaryDirectory() as t:
                d=Path(t);self.fixture(d)
                if change=="missing":
                    (d/"pages7.bin").write_bytes(struct.pack("<3Q",4096,MISSING,0))
                else:
                    data=bytearray((d/"record.bin").read_bytes())
                    struct.pack_into("<q" if change=="file" else "<Q",data,8192+(40 if change=="file" else 8),9 if change=="file" else 21)
                    (d/"record.bin").write_bytes(data)
                with self.assertRaises(ValueError):self.run_producer(d)
                self.assertFalse((d/"out/image.json").exists())
                self.assertEqual((d/"out/raw.bin").read_bytes(),b"R"*4093)

if __name__=="__main__":unittest.main()
