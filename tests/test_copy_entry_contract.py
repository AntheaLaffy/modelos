"""Original host-layout and unused-capture evidence for the admitted copy entry."""
import json
from pathlib import Path
from tools.paths import receipt_path
import re
import subprocess
import unittest
from kernels.capture.recording.entry_identity import attributes
from kernels.capture.recording.inventory import elf_sections

# The headers are pinned by size and by the lines read below, not by a digest
# (operator quote 140: no digests of anything are kept).
HEADERS = {'ATen/cuda/detail/OffsetCalculator.cuh': 5112,
           'ATen/cuda/detail/IntegerDivider.cuh': 4273,
           'ATen/native/cuda/CUDALoops.cuh': 41158}


class OriginalGroupCopyContract(unittest.TestCase):
    def test_original_offset_calculator_and_capture_tail(self):
        root=Path('/workspaces/venvs/perf-vllm/lib/python3.12/site-packages/torch/include')
        job=receipt_path('/workspaces/modelos/jobs/core-qwen8b-dev-vllm-capture-r7')
        tool=Path('/workspaces/megakernel/fast/tools/nvidia/cu13/bin/cuobjdump')
        if not tool.is_file() or not (job/'provenance-r2.json').is_file() or not root.is_dir():
            self.skipTest('original Torch headers, saved r7 witness and NVIDIA disassembler required')
        for name,size in HEADERS.items():
            self.assertEqual((root/name).stat().st_size,size)
        source=(root/'ATen/cuda/detail/OffsetCalculator.cuh').read_text()
        self.assertIn('constexpr int MAX_DIMS = 25;',source)
        loop=source[source.index('for (int dim = 0; dim < MAX_DIMS; ++dim)'):]
        self.assertRegex(loop,r'if \(dim == dims\)\s*\{\s*break;\s*\}\s*auto divmod = sizes_\[dim\].divmod')
        report=json.loads((job/'provenance-r2.json').read_text())
        kernel=next(k for e in report['executions'] for k in e['kernels'] if 'direct_copy_kernel_cuda' in k['name'])
        c=kernel['loaded_module_candidates'][0];path=Path(c['file'])
        sections,relocations=elf_sections(path)
        # The saved module is the file on disk: its recorded section bytes and
        # relocations are the record, and they are re-read here.
        self.assertEqual(relocations,c['relocations'])
        bank=next(b for _,kind,_,b in attributes(sections['.nv.info.'+kernel['name']]['data']) if kind==0x0a)
        base=int.from_bytes(bank[4:6],'little');self.assertEqual(int.from_bytes(bank[6:8],'little'),544)
        sass=subprocess.check_output([str(tool),'--dump-sass','--function',kernel['name'],str(path)],text=True)
        self.assertEqual(sass.count('Function :'),1)
        references=[]
        for line in sass.splitlines():
            for operand in re.findall(r'c\[0x0\]\[([^\]]+)\]',line):
                self.assertRegex(operand,r'^0x[0-9a-fA-F]+$','dynamic constant0 access prevents tail proof')
                tokens=line.split('*/',1)[1].split(';',1)[0].strip().split()
                opcode=tokens[1] if tokens[0].startswith('@') else tokens[0]
                width=2 if '.U16' in opcode or '.S16' in opcode else 1 if '.U8' in opcode or '.S8' in opcode else 16 if any(s in opcode for s in ('.128','.U128','.S128')) else 8 if any(s in opcode for s in ('.64','.U64','.S64','F64')) else 4
                at=int(operand,16)-base
                self.assertFalse(at<544 and at+width>528,(at,width,opcode))
                references.append(at)
        for expected in [0,8,512,520]:self.assertIn(expected,references)
