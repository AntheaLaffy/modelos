#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Execute the annotated original host allocation's exact role boundaries."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from kernels.capture.offload.source_annotations import ANCHOR, ROLES, GATHER, prefill_host_roles, prefill_ple_writes

# Original Prefill::init mapped-table allocation, with CUDA's host API supplied
# below. No device code or model arithmetic is compiled by this fixture.
ALLOCATION = """
    {
        const size_t need = 3 * T * K + (size_t) (2 * (m.g->n_expert + m.g->n_expert / MMQ_GROUP + 2));
        const char* gc = std::getenv("STRATA_GROUP_COPY");
        if (m.grp_n < need && !(gc && gc[0] == '1')) {
            if (m.grp_host) cudaFreeHost(m.grp_host);
            m.grp_host = m.grp_dev = nullptr;
            m.grp_n = m.grp_tk = 0;
            void *h = nullptr, *d = nullptr;
            if (!force_pageable() &&
                cudaHostAlloc(&h, need * 4, cudaHostAllocMapped | (core::peer_portable() ? cudaHostAllocPortable : 0)) == cudaSuccess &&
                cudaHostGetDevicePointer(&d, h, 0) == cudaSuccess) {
                m.grp_host = (int32_t*) h;
                m.grp_dev = (int32_t*) d;
                m.grp_n = need;
                m.grp_tk = T * K;
            } else {
                if (h) cudaFreeHost(h);
                cudaGetLastError();
            }
        }
    }
"""
HOST = r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
constexpr unsigned cudaHostAllocMapped=2, cudaHostAllocPortable=1;
constexpr int cudaSuccess=0, K=10, MMQ_GROUP=16;
struct Geometry { int n_expert=512; } geometry;
struct Tables {
    Geometry *g=&geometry; int32_t *grp_host=nullptr,*grp_dev=nullptr;
    size_t grp_n=0,grp_tk=0;
} m;
bool refuse=false,pageable=false;
bool force_pageable(){return pageable;}
namespace core {bool peer_portable(){return true;}}
int cudaHostAlloc(void **p,size_t n,unsigned){if(refuse)return 1;*p=std::malloc(n);return 0;}
int cudaHostGetDevicePointer(void **d,void *h,unsigned){*d=h;return 0;}
int cudaFreeHost(void *p){std::free(p);return 0;}
int cudaGetLastError(){return 0;}
struct Role {void *p;size_t n;unsigned role;const char *name;} roles[2];
unsigned calls=0;
void record(void *p,size_t n,unsigned role,const char *name){
    assert(calls<2);roles[calls++]={p,n,role,name};
}
void (*modelos_strata_host_role)(void *,size_t,unsigned,const char *)=record;
void init(size_t T) {
"""
END = r"""
}
int main(){
    // The observed 512-token allocation is exactly 65808 bytes. Only ids may
    // receive device writes; neighboring CPU tables remain a separate range.
    init(512);assert(calls==2 && m.grp_n*4==65808);
    assert(roles[0].p==m.grp_host && roles[0].n==512*K*4 && roles[0].role==2);
    assert(roles[1].p==m.grp_host+m.grp_tk && roles[1].n==(m.grp_n-m.grp_tk)*4 && roles[1].role==1);
    assert(!std::strcmp(roles[0].name,"prefill:group_ids"));
    assert(!std::strcmp(roles[1].name,"prefill:group_inputs"));
    assert((char*)roles[0].p+roles[0].n==(char*)roles[1].p);
    assert((char*)roles[1].p+roles[1].n==(char*)(m.grp_host+m.grp_n));
    init(128);assert(calls==2); // existing backing keeps its allocation geometry
    cudaFreeHost(m.grp_host);m=Tables{};calls=0;
    refuse=true;init(512);assert(calls==0 && !m.grp_host);
    refuse=false;pageable=true;init(512);assert(calls==0 && !m.grp_host);
    pageable=false;modelos_strata_host_role=nullptr;
    init(512);assert(calls==0 && m.grp_host);cudaFreeHost(m.grp_host);
}
"""

class SourceAnnotations(unittest.TestCase):
    def test_actual_host_allocation(self):
        annotated = prefill_host_roles(ALLOCATION)
        self.assertEqual(prefill_host_roles(annotated), annotated)
        with tempfile.TemporaryDirectory(prefix="modelos-prefill-roles-") as temporary:
            output = Path(temporary) / "host"
            subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-x", "c++", "-", "-o", str(output)],
                           input=HOST + annotated + END, text=True, check=True)
            subprocess.run([str(output)], check=True)

    def test_ple_gather_publication(self):
        # Compile the actual replacement at the producer return point. A gather
        # may execute on its prefetch thread, before a later GPU submission.
        source = prefill_ple_writes(GATHER)
        self.assertEqual(prefill_ple_writes(source), source)
        host = r"""
#include <cassert>
#include <cstddef>
struct Rows {int data_[1];const int *data(){return data_;}};
struct Table {bool success=true;bool called=false;
    bool gather_batch(const int *,size_t,float *,int &){called=true;return success;}
} table;
struct {struct {Table *table;} ple;} ss={{&table}};
float buffers[2][128*2560];
struct {Rows ple_rows[2];float *ple_emb_host[2]={buffers[0],buffers[1]};} m;
constexpr int N=2560;
int e=0;unsigned calls=0;size_t written=0;void *destination=nullptr;
void record(void *p,size_t n){
    assert(table.called);++calls;destination=p;written=n;
}
void (*modelos_strata_host_written)(void *,size_t)=record;
bool gather(int T,int buf){
"""
        end = r"""
}
int main(){
    assert(gather(128,0));assert(calls==1 && destination==buffers[0] && written==128*2560*4);
    assert(gather(1,1));assert(calls==2 && destination==buffers[1] && written==2560*4);
    table.success=false;assert(!gather(128,0));assert(calls==2);
    modelos_strata_host_written=nullptr;table.success=true;assert(gather(1,0));
}
"""
        with tempfile.TemporaryDirectory(prefix="modelos-ple-written-") as temporary:
            output = Path(temporary) / "host"
            subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-x", "c++", "-", "-o", str(output)],
                           input=host + source + end, text=True, check=True)
            subprocess.run([str(output)], check=True)
        for bad in ("", GATHER + GATHER, source.replace("return gathered;", "return false;")):
            with self.assertRaises(ValueError):
                prefill_ple_writes(bad)

    def test_source_drift_is_rejected(self):
        for source in (ALLOCATION.replace(ANCHOR, ""), ALLOCATION + ALLOCATION,
                       prefill_host_roles(ALLOCATION).replace(ROLES, ROLES.replace("2,", "3,"))):
            with self.assertRaises(ValueError):
                prefill_host_roles(source)

if __name__ == "__main__":
    unittest.main()
