# SPDX-License-Identifier: MIT
"""Original RM header/producer -> paired handoff admission. CPU only."""
from pathlib import Path
import struct,subprocess,tempfile,unittest
from kernels.capture import replay as compile_boot
ROOT=Path(__file__).resolve().parents[1]

class FaultBindings(unittest.TestCase):
    # Synthetic wire records test only paired admission. The deleted producer
    # C fixture and its hardware claims are not part of this runtime boundary.
    bindings=[(1,7,0x1000000,4096,0,2,1,0),(1,8,0x1002000,4096,2,2,1,0),(1,9,0x1004000,4096,3,0,1,0)]
    contexts=[dict(channel=x[1],compute_class=0 if x[1]==9 else 0xcec0) for x in bindings]

    def rows(self,bindings=None):
        rows=[]
        for b in self.bindings if bindings is None else bindings:
            version,channel,instance,size,aperture,roots,owned,reserved=b
            if aperture:rows.append((instance,13,struct.pack('<4Q',size,4096,2,0)))
            for offset in [0x200,0x2a0][:roots]:rows.append((instance+offset,34 if aperture==0 else 37,struct.pack('<Q',0x400030)))
            rows.append((0,43,struct.pack('<4Q4I',*b)))
        return rows
    def write(self,path,rows):
        path.write_bytes(b''.join(compile_boot.H.pack(i,0,a,k,len(d))+d for i,(a,k,d) in enumerate(rows,1)))
    def test_paired_records_keep_declared_channels_and_apertures(self):
        with tempfile.TemporaryDirectory() as tmp:
            left,right=Path(tmp)/'a',Path(tmp)/'b';self.write(left,self.rows());self.write(right,self.rows())
            actual=compile_boot.native_fault_bindings(left,right,self.contexts)
            self.assertEqual(list(actual),[7,8,9]);self.assertEqual([x['aperture'] for x in actual.values()],[0,2,3])
            self.assertEqual([x['roots'] for x in actual.values()],[2,2,0]);self.assertNotEqual(actual[7]['instance'],actual[8]['instance'])
            self.write(left,[]);self.write(right,[]);self.assertEqual(compile_boot.native_fault_bindings(left,right,self.contexts),{})
    def test_unpaired_partial_or_unowned_roots_are_not_a_replay_capability(self):
        with tempfile.TemporaryDirectory() as tmp:
            left,right=Path(tmp)/'a',Path(tmp)/'b';rows=self.rows();self.write(left,rows);self.write(right,rows)
            with self.assertRaises(ValueError):compile_boot.native_fault_bindings(left,None,self.contexts)
            bads=[rows[:-1],rows+[rows[-1]],[r for r in rows if r[1] not in (34,37)],
                  [r for r in rows if r[1]!=13]]
            for index,value in [(4,1),(5,66),(6,0),(7,1)]:
                binding=list(self.bindings[0]);binding[index]=value;bads.append(self.rows([tuple(binding),*self.bindings[1:]]))
            for bad in bads:
                self.write(left,bad);self.write(right,bad)
                with self.assertRaises(ValueError):compile_boot.native_fault_bindings(left,right,self.contexts)
            self.write(left,rows);self.write(right,[r for r in rows if r[1] not in (34,37)])
            with self.assertRaises(ValueError):compile_boot.native_fault_bindings(left,right,self.contexts)
