# SPDX-License-Identifier: MIT
"""Compile actual source annotation/ABI, then decode its real wire records."""
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from kernels.capture.offload.source_annotations import qsa_state_layout
from kernels.capture.offload.source_layout import FIELDS, WIRE, header, decode, recorder_source
from kernels.capture.offload.capture_state import SourceRecords

FUNCTION = """uint64_t qsa_state_init() {
    cudaDeviceSynchronize();
    return c.used;
}
"""
HOST = r"""
#include <cassert>
#include <cstdint>
#include <cstdio>
namespace strata::kernels {constexpr int KV_Q8_GROUP=64;}
struct Pools {void *k_q=(void*)0xa000,*v_q=(void*)0xb000;
    void *k_scale=(void*)0xc000,*v_scale=(void*)0xd000;};
struct Map {void *slot_block=(void*)0xe000,*slot_stamp=(void*)0xf000,*slot_ref=(void*)0x10000;
    void *miss_block=(void*)0x11000,*miss_slot=(void*)0x12000,*ctl=(void*)0x13000;};
struct State {
    int kv_mode=0;bool kv_rot=true,kv_int8=true,kv_q4=false,kv_hybrid=false;
    void *k_q=(void*)0x1000,*v_q=(void*)0x2000,*k_scale=(void*)0x3000,*v_scale=(void*)0x4000;
    void *page_table=(void*)0x5000,*idx_tail=(void*)0x6000,*idx_dead=(void*)0x7000;
    void *idx_pooled=(void*)0x8000,*idx_block_pos=(void*)0x9000;
    int n_pages=4,n_slots=4,max_cells=255,idx_pooled_rows=65,kv_elastic=-1;
    Pools host;Map map;
} st;
struct {int n_head_kv=2,head_dim=128,page_size=64,idx_dim=32,idx_block=4;} s;
struct {uint64_t used=123456;} c;
static bool synchronized=false;
void cudaDeviceSynchronize(){synchronized=true;}
"""
END = r"""
extern "C" void modelos_strata_q8_layout(const void *owner,const mos_source_q8_layout *row) {
    assert(owner==&st && synchronized);
    assert(sizeof(*row)==33*8);
    assert(std::fwrite(row,sizeof(*row),1,stdout)==1);
    synchronized=false;
}
int main() {
    assert(qsa_state_init()==c.used);
    st.kv_mode=1;st.n_slots=2;assert(qsa_state_init()==c.used);
    st.kv_mode=2;st.n_slots=1;st.idx_pooled_rows=2;assert(qsa_state_init()==c.used);
    st.kv_int8=false;assert(qsa_state_init()==c.used);
}
"""

class SourceLayout(unittest.TestCase):
    def test_actual_recorder_callback(self):
        values = dict.fromkeys(FIELDS, 1)
        values.update(mode=0, rotated=0, scale_group=64, head_dim=128,
                      page_size=64, index_block=4, elastic_id=(1 << 64)-1)
        wire = WIRE.pack(*(values[name] for name in FIELDS))
        prefix = r"""
#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
static int inside, calls;
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static unsigned char recorded[264];
static uint64_t next_seq(void){assert(inside);return 42;}
static void event(unsigned kind,uint64_t seq,uint64_t a,uint64_t b,uint64_t c,
                  int64_t result,unsigned error,const void *data,unsigned n) {
    assert(kind==61 && seq==42 && a && b==264 && !c && !result && !error && n==264);
    memcpy(recorded,data,n);++calls;
}
"""
        end = r"""
int main(int argc,char **argv) {
    (void)argv;
    struct mos_source_q8_layout state;
    assert(fread(&state,sizeof(state),1,stdin)==1);
    if(argc>1)state.version=2;
    modelos_strata_q8_layout(&state,&state);
    assert(calls==1 && !inside);
    assert(!pthread_mutex_trylock(&lock));pthread_mutex_unlock(&lock);
    assert(fwrite(recorded,sizeof(recorded),1,stdout)==1);
}
"""
        with tempfile.TemporaryDirectory(prefix="modelos-source-observer-") as temporary:
            d = Path(temporary)
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pthread",
                            "-x", "c", "-", "-o", str(d / "observer")],
                           input=prefix + recorder_source() + end, text=True, check=True)
            output = subprocess.check_output([str(d / "observer")], input=wire)
            bad = subprocess.run([str(d / "observer"), "bad-abi"], input=wire, check=False)
        self.assertEqual(output, wire)
        self.assertEqual(decode(output)["elastic_id"], -1)
        self.assertEqual(bad.returncode, 229)

    def test_actual_host_writer_and_record_reader(self):
        annotated = qsa_state_layout(FUNCTION)
        self.assertEqual(qsa_state_layout(annotated), annotated)
        with tempfile.TemporaryDirectory(prefix="modelos-source-layout-") as temporary:
            d = Path(temporary)
            (d / "modelos-source-state.h").write_text(header())
            source = HOST + annotated + END
            subprocess.run(["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-I", str(d),
                            "-x", "c++", "-", "-o", str(d / "host")],
                           input=source, text=True, check=True)
            output = subprocess.check_output([str(d / "host")])
        self.assertEqual(len(output), 3 * WIRE.size)
        records = []
        for index in range(3):
            data = output[index*WIRE.size:(index+1)*WIRE.size]
            records.append(dict(kind=61,seq=index+1,a=0x5555,b=len(data),c=0,data=data))
        reader = SourceRecords(lambda _: iter(records))
        self.assertEqual(len(list(reader.records(None))), 3)
        rows = reader.q8
        self.assertEqual([r["physical_slots"] for r in rows], [4, 2, 1])
        self.assertEqual([r["mode"] for r in rows], [0, 1, 2])
        self.assertTrue(all(r["elastic_id"] == -1 for r in rows))
        self.assertTrue(all(r["page_table"] == 0x5000 for r in rows))
        self.assertEqual(rows[-1]["pooled_rows"], 2)
        self.assertEqual(rows[1]["host_key"], 0xa000)
        self.assertEqual(rows[1]["control"], 0x13000)
        self.assertEqual(rows[0]["max_cells"], 255)
        self.assertEqual(rows[0]["head_dim"], 128)

        packed = list(WIRE.unpack(output[:WIRE.size]))
        for field, value in (("version",2),("mode",3),("physical_slots",3),("page_size",0),
                             ("head_dim",127),("scale_group",32),("logical_pages",5)):
            invalid = packed.copy();invalid[FIELDS.index(field)] = value
            with self.assertRaises(ValueError):decode(WIRE.pack(*invalid))
        for field in ("host_key","control"):
            invalid = list(WIRE.unpack(output[WIRE.size:2*WIRE.size]))
            invalid[FIELDS.index(field)] = 0
            with self.assertRaises(ValueError):decode(WIRE.pack(*invalid))
        with self.assertRaises(ValueError):decode(output[:WIRE.size-1])
        with self.assertRaises(ValueError):qsa_state_layout(FUNCTION.replace("return c.used;","return 0;"))

if __name__ == "__main__":
    unittest.main()
