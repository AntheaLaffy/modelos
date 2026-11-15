# SPDX-License-Identifier: MIT
"""Original kernel ABI rows must close over one initialized residency view."""
from types import SimpleNamespace
import unittest
from kernels.capture.offload.live_bindings import KERNEL,PARAMETERS,residency

class LiveBindings(unittest.TestCase):
    def fixture(self):
        rows=[[0x20000,0x21000,0x11000+i*16,4,4,2,0x800000,0x810000,0x820000] for i in range(2)]
        reader=SimpleNamespace(programs=dict(programs=[dict(kind="window",name="window-1-20",rows=1,
                              protocol=[1,0,0,0,2]+[0]*23)]),layouts={KERNEL:list(PARAMETERS)})
        reader.launches=lambda name:[(KERNEL,v) for v in rows]
        model=dict(banks=[dict(allocation=7,initial_spans=[[0,12288]],
                              aliases=[dict(va=0x10000,bytes=12288)])])
        roles={n:dict(va=va,bytes=32) for n,va in (("x",0x800000),("ids",0x810000),("seq",0x820000))}
        return model,roles,reader,rows

    def test_complete_original_rows_bind_without_allocation_order(self):
        model,roles,reader,rows=self.fixture()
        result,proof=residency(model,roles,reader)
        self.assertEqual(result,dict(va=0x11000,bytes=32,layers=2,experts=4,allocation=7,offset=4096))
        self.assertEqual(proof[0]["launches"],2)
        rows.reverse()
        self.assertEqual(residency(model,roles,reader)[0],result)

    def test_incomplete_rows_bad_abi_and_unowned_ports_cannot_publish(self):
        for case in ("row","gap","abi","port","initialized"):
            with self.subTest(case=case):
                model,roles,reader,rows=self.fixture()
                if case=="row":rows.pop()
                elif case=="gap":rows[1][2]+=16
                elif case=="abi":reader.layouts[KERNEL]=[(0,0,4)]
                elif case=="port":rows[0][6]=0x80001f
                else:model["banks"][0]["initial_spans"]=[[0,4096]]
                with self.assertRaises(ValueError):residency(model,roles,reader)

if __name__=="__main__":unittest.main()
