"""Check padding against unchanged original instructions, without a GPU."""
import json
from pathlib import Path
from tools.paths import receipt_path
import re
import subprocess
import unittest

from kernels.capture.recording.entry_identity import attributes
from kernels.capture.recording.inventory import elf_sections


class OriginalQkvPadding(unittest.TestCase):
    def test_qkv_padding_is_never_read_by_the_original_entry(self):
        job=receipt_path('/workspaces/modelos/jobs/core-qwen8b-dev-vllm-capture-r7')
        tool=Path('/workspaces/megakernel/fast/tools/nvidia/cu13/bin/cuobjdump')
        if not tool.is_file() or not (job/'prefill-provenance-r1.json').is_file():
            self.skipTest('original r7 witness and NVIDIA disassembler required')
        report=json.loads((job/'prefill-provenance-r1.json').read_text())
        kernel=next(k for e in report['executions'] for k in e['kernels'] if '64x256_32x4_tn_align8' in k['name'])
        candidate=kernel['loaded_module_candidates'][0];path=Path(candidate['file'])
        sections,relocations=elf_sections(path)
        # The recorded relocations are the saved-file record; re-read here.
        self.assertEqual(relocations,candidate['relocations'])
        banks=[blob for _,kind,_,blob in attributes(sections['.nv.info.'+kernel['name']]['data']) if kind==0x0a]
        self.assertEqual(len(banks),1)
        base=int.from_bytes(banks[0][4:6],'little')
        self.assertEqual(int.from_bytes(banks[0][6:8],'little'),440)
        output=subprocess.check_output([str(tool),'--dump-sass','--function',kernel['name'],str(path)],text=True)
        self.assertEqual(output.count('Function :'),1)
        references=[]
        for line in output.splitlines():
            for operand in re.findall(r'c\[0x0\]\[([^\]]+)\]',line):
                self.assertRegex(operand,r'^0x[0-9a-fA-F]+$','dynamic constant0 access prevents padding proof')
                instruction=line.split('*/',1)[1].split(';',1)[0].strip().split()
                opcode=instruction[1] if instruction[0].startswith('@') else instruction[0]
                width=2 if '.U16' in opcode or '.S16' in opcode else 1 if '.U8' in opcode or '.S8' in opcode else 16 if any(s in opcode for s in ('.128','.U128','.S128')) else 8 if any(s in opcode for s in ('.64','.U64','.S64','F64')) else 4
                offset=int(operand,16)-base
                if 328<=offset<344:
                    self.assertTrue(opcode.startswith('LDC'),'unqualified access near padding: '+opcode)
                references.append((offset,width))
        self.assertIn((336,2),references)
        self.assertIn((344,8),references)
        self.assertFalse([(at,n) for at,n in references if at<344 and at+n>338])
