"""Qualify only the padding excluded by the original FA2 operand comparison."""
import json
from pathlib import Path
from tools.paths import receipt_path
import re
import subprocess
import unittest
from kernels.capture.recording.entry_identity import attributes
from kernels.capture.recording.inventory import elf_sections


class OriginalAttentionPadding(unittest.TestCase):
    def test_four_original_entries_never_read_aggregate_padding(self):
        job=receipt_path('/workspaces/modelos/jobs/core-qwen8b-dev-vllm-capture-r7')
        tool=Path('/workspaces/megakernel/fast/tools/nvidia/cu13/bin/cuobjdump')
        if not tool.is_file() or not (job/'prefill-provenance-r1.json').is_file():
            self.skipTest('saved original production entries and NVIDIA disassembler required')
        entries={}
        for file in ['provenance-r2.json','prefill-provenance-r1.json']:
            for e in json.loads((job/file).read_text())['executions']:
                for k in e['kernels']:
                    if 'flash_fwd_splitkv_' in k['name']:
                        entries.setdefault(k['name'],k['loaded_module_candidates'][0])
        self.assertEqual(len(entries),4)
        padding=set([108,109,110,111,377,378,379,466,467,468,469,470,471])
        for name,c in entries.items():
            with self.subTest(entry=name):
                path=Path(c['file'])
                sections,relocations=elf_sections(path)
                # The recorded relocations are the saved-file record; re-read.
                self.assertEqual(relocations,c['relocations'])
                banks=[b for _,kind,_,b in attributes(sections['.nv.info.'+name]['data']) if kind==0x0a]
                self.assertEqual(len(banks),1)
                base=int.from_bytes(banks[0][4:6],'little')
                self.assertEqual(int.from_bytes(banks[0][6:8],'little'),472)
                sass=subprocess.check_output([str(tool),'--dump-sass','--function',name,str(path)],text=True)
                self.assertEqual(sass.count('Function :'),1)
                references=[]
                for line in sass.splitlines():
                    for operand in re.findall(r'c\[0x0\]\[([^\]]+)\]',line):
                        self.assertRegex(operand,r'^0x[0-9a-fA-F]+$','dynamic C0 address prevents padding qualification')
                        tokens=line.split('*/',1)[1].split(';',1)[0].strip().split()
                        opcode=tokens[1] if tokens[0].startswith('@') else tokens[0]
                        width=2 if '.U16' in opcode or '.S16' in opcode else 1 if '.U8' in opcode or '.S8' in opcode else 16 if any(s in opcode for s in ('.128','.U128','.S128')) else 8 if any(s in opcode for s in ('.64','.U64','.S64','F64')) else 4
                        at=int(operand,16)-base
                        self.assertFalse(set(range(at,at+width))&padding,(at,width,opcode))
                        references.append((at,width))
                self.assertTrue(references,'no constant0 reads found')
