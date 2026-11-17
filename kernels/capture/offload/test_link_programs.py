# SPDX-License-Identifier: MIT
"""Link actual compute QMDs while retaining independent transport evidence."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from kernels.capture.offload.link_programs import prepare, publications, relocate, relocate_commands

class LinkPrograms(unittest.TestCase):
    def test_typed_links_preserve_kernel_data_and_counter_words(self):
        words=[0]*96;words[14]=5<<20;words[10]=1<<16;words[12]=0x20
        words[15]=0xabcdef00;words[16]=0x1234;words[24]=0x12345678
        peer=[0]*96;peer[14]=5<<20
        original=struct.pack('<Q96IQ96I',0x1000,*words,0x2000,*peer)
        rows,targets,images=relocate(original,512)
        rebuilt=struct.unpack('<96I',images[0])
        self.assertEqual(rebuilt[12],4)
        self.assertEqual(rebuilt[:12],tuple(words[:12]));self.assertEqual(rebuilt[13:],tuple(words[13:]))
        push=struct.pack('<II',0x200120ad,0x10)+struct.pack('<I',0x800020ad|(0x20<<16))
        linked=relocate_commands(push,rows,targets,images)
        self.assertEqual(linked,struct.pack('<III',0x200120ad,2,0x800020ad|(4<<16)))
        inline=struct.pack('<III96I',0x206220c6,0,0x10,*words)
        linked=relocate_commands(inline,rows,targets,images)
        self.assertEqual(struct.unpack_from('<III',linked),(0x206220c6,0,2))
        self.assertEqual(linked[12:],images[0])
        changed=bytearray(inline);changed[-1]^=1
        with self.assertRaisesRegex(ValueError,'Inline QMD'):
            relocate_commands(changed,rows,targets,images)
        with self.assertRaisesRegex(ValueError,'outside'):
            relocate_commands(struct.pack('<II',0x200120ad,0x30),rows,targets,images)
    def test_actual_relocator_and_independent_copy_submission(self):
        words = [0] * 96
        words[14] = 5 << 20
        qmd = struct.pack("<Q96I", 0x1000, *words)
        commands = struct.pack("<II", 0x200120ad, 0x10)  # Original PCAS_A points at that QMD.
        copy = bytes.fromhex("00810420597f000000f0839a587f00000000006c")
        rows = [
            dict(seq=1,channel=10,work=True,qmd_offset=0,qmd_stride=392,qmds=1,
                 push=[dict(source_offset=len(qmd),bytes=len(commands))],
                 completion=dict(va=0x2000,expected=1),program_references=[],constant_buffers=[]),
            dict(seq=2,channel=11,work=False,qmd_offset=len(qmd)+len(commands),qmd_stride=392,qmds=0,
                 push=[dict(source_offset=len(qmd)+len(commands),bytes=len(copy))],
                 completion=None,program_references=[],constant_buffers=[]),
        ]
        with tempfile.TemporaryDirectory(prefix="modelos-link-copy-") as temporary:
            d = Path(temporary)
            (d / "frames.bin").write_bytes(qmd + commands + copy)
            source = dict(format="modelos-source-program-frames-v1",payload="frames.bin",
                payload_bytes=len(qmd+commands+copy),source_streams="source-streams",
                source_state="source-state",transactions=[dict(name="window-1-1",kind="window",rows=1,
                    publications=rows)])
            (d / "image.json").write_text(json.dumps(source))
            result = prepare(d / "image.json",d / "linked")
            program = result["programs"][0]
            self.assertEqual(program["qmds"], 1)
            self.assertEqual(program["external_publications"], [rows[1]])
            self.assertEqual(result["external_payload"], str(d / "frames.bin"))
            self.assertEqual((d / "frames.bin").read_bytes(), qmd+commands+copy)
            linked = (d / "linked/programs.bin").read_bytes()
            at = program["qmd_offset"]
            self.assertEqual(struct.unpack_from("<Q",linked,at)[0],512)
            self.assertEqual(linked[at+8:at+392],qmd[8:])
            push = program["publications"][0]["push"][0]
            self.assertEqual(linked[push["source_offset"]:push["source_offset"]+push["bytes"]],
                             struct.pack("<II",0x200120ad,2))
        # A QMD-free copy submission releases a semaphore and stays an external row with its packet intact;
        # only fields that would be compute state of its own are rejected.
        copy_with_semaphore = dict(rows[1], completion=dict(va=0x3000, expected=9))
        compute, external = publications(dict(publications=[rows[0], copy_with_semaphore]))
        self.assertEqual(external, [copy_with_semaphore])
        for field, value in (("work",True),("program_references",[1]),
                             ("constant_buffers",[dict(va=1)])):
            invalid = dict(rows[1], **{field:value})
            with self.assertRaises(ValueError):publications(dict(publications=[rows[0],invalid]))
        with self.assertRaises(ValueError):publications(dict(publications=[rows[1]]))

if __name__ == "__main__":
    unittest.main()
