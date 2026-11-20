# SPDX-License-Identifier: MIT
"""Same-file movement and shared aliases, using inert CPU byte streams."""
import io,json,struct,tempfile,unittest
from pathlib import Path
from models.qwen3_5 import image,specializations
from models.qwen3_5.upgrade import move_forward,metadata_parts,assemble_metadata,relocate_metadata
from tests import test_qwen35_image as base

class Upgrade(unittest.TestCase):
    def test_overlapping_tail_moves_keep_every_original_byte_and_prefix(self):
        raw=bytes(range(251))*7
        for shift,chunk in ((1,17),(19,17),(257,128),(4096,13)):
            source=31;count=len(raw)-source;stream=io.BytesIO(raw)
            copied=move_forward(stream,source,source+shift,count,chunk)
            self.assertEqual(stream.getvalue()[:source],raw[:source])
            self.assertEqual(stream.getvalue()[source+shift:source+shift+count],raw[source:])
            self.assertEqual(copied,dict(bytes=count,read_after_write_mismatches=0))

    def test_rotary_aliases_and_coalesced_views_move_with_their_physical_extent(self):
        source,views,config=base.HybridImage().fixture();_,extents=image.tensor_layout(source,4096,1);extents[1]=dict(offset=12288,bytes=64,source=64)
        v1,_=image.metadata(source,extents,views,config,3,[],{});old=bytearray(v1+specializations.HEADER.pack(b'MOSSPC01',1,0))
        struct.pack_into('<I',old,8,2);struct.pack_into('<Q',old,16,len(old))
        updated=assemble_metadata(old,[],[]);relocate_metadata(updated,(12288,12352),4096)
        rows=[image.VIEW.unpack_from(updated,image.HEADER.size+i*image.VIEW.size) for i in range(len(views))]
        self.assertEqual(rows[1][4:6],rows[2][4:6]);self.assertEqual(rows[3][4],16384);self.assertEqual(rows[4][4],16416)
        self.assertEqual(rows[0][4],4100);fields,templates,records=metadata_parts(updated)
        self.assertEqual(image.EXTENT.unpack_from(updated,fields[13]+16),(16384,64));self.assertEqual((templates,records),([],[]))

    def test_nvjet_source_witnesses_emit_only_address_free_shape_frames(self):
        raw=Path('tests/fixtures/qwen35-nvjet.bin').read_bytes()
        cases=[dict(module=m,entry=n) for m,n in (row.split('\t') for row in Path('tests/fixtures/qwen35-nvjet-programs.txt').read_text().splitlines())]
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'source.bin';p.write_bytes(raw);p.with_suffix('.json').write_text(json.dumps(dict(cases=cases)))
            rows=image.template_inputs(p,3)
        self.assertEqual(len(rows),5)
        self.assertEqual([struct.unpack_from('<I',r['frame'],16)[0] for r in rows],[128,128,2048,2048,2048])
        for row in rows:
            self.assertEqual(len(row['frame']),704)
            for offset in (64,72,80,88,128,192,512,584,592):self.assertEqual(row['frame'][64+offset:64+offset+8],bytes(8))


class ExactShapeReplacement(unittest.TestCase):
    def test_new_source_shape_replaces_first_match_and_keeps_other_shapes(self):
        from models.qwen3_5.upgrade import select_template
        old=dict(kind=2,program=1,shape=[16,16384,5120],frame=b'old')
        other=dict(kind=2,program=2,shape=[16,5120,6144],frame=b'keep')
        duplicate=dict(old,kind=3,program=5,frame=b'older-nvjet')
        quant=dict(old,kind=4,frame=b'keep-quantizer')
        new=dict(old,program=2,frame=b'actual-original-plan')
        rows=[old,other,duplicate,quant]
        select_template(rows,new)
        self.assertEqual(rows,[new,other,quant])
        select_template(rows,new)
        self.assertEqual(rows,[new,other,quant])

if __name__=='__main__':unittest.main()
