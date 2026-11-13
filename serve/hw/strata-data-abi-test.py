#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual producer header must pass actual image-loader ABI validation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
from serve.image.strata_data import prepare
loader=(root/'serve/offload/data-image.c').read_text()
start=loader.index('int mos_data_image_start(');end=loader.index('\n}',start)+2
with tempfile.TemporaryDirectory(prefix='modelos-data-abi-') as directory:
 p=Path(directory)
 for name in ('raw.bin','catalog.bin','pack.bin'):(p/name).write_bytes(b'')
 # A whole ZERO bank, integral bytes/window: the exact case which used to
 # put8192 into the reserved word and reject activation before any reset.
 manifest=dict(format='modelos-strata-initial-sources-v1',raw=str(p/'raw.bin'),raw_bytes=0,
  source_catalog=str(p/'catalog.bin'),source_pack=str(p/'pack.bin'),source_logical_bytes=0,
  excluded_expert_allocations=[],producer_commit='CPU-fixture',bytes=65536,
  banks=[dict(allocation=1,backing_bytes=65536,host_bank=None,initial_spans=[[0,65536]],
              aliases=[dict(va=0x20000,bytes=65536,offset=0)])],
  spans=[dict(allocation=1,offset=0,bytes=65536,source=0,kind='zero')])
 (p/'manifest.json').write_text(json.dumps(manifest))
 (p/'state.json').write_text(json.dumps(dict(gdn_state=0x20000,gdn_conv=0x20004,
  ple_history=0x20008,ple_conv=0x2000c,qsa=[dict(k=0x20010,max_cells=8192)])))
 header=p/'generated.h'
 prepare(dict(manifest=str(p/'manifest.json'),prefill_state=str(p/'state.json')),header)
 code='#include <assert.h>\n#include <stdint.h>\n#include <stddef.h>\ntypedef uint64_t u64;typedef uint32_t u32;\n#include "generated.h"\n'+loader[start:end]+r'''
int main(void) {
 struct mos_data_image image={0};struct mos_program_resident banks[1]={0};
 struct mos_program_mapping maps[1]={0};
 assert(strata_data_spans[0].reserved==0);
 assert(!mos_data_image_start(&image,&strata_data_source,0,0,7,banks,1,maps,1));
 /* Producer repair must not weaken validation of an inferred layout. */
 struct mos_data_span bad=strata_data_spans[0];bad.reserved=8192;
 struct mos_data_source source=strata_data_source;source.spans=&bad;
 struct mos_data_image fresh={0};
 assert(mos_data_image_start(&fresh,&source,0,0,7,banks,1,maps,1)==-22);
 return 0;
}
'''
 binary=p/'check'
 subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-Wno-misleading-indentation',
  '-I',str(p),'-I',str(root/'serve/offload'),'-x','c','-','-o',str(binary)],input=code,text=True,check=True)
 subprocess.run([str(binary)],check=True)
print('PASS actual producer -> actual loader: reserved zero accepted, inferred cells rejected')
