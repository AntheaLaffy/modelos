#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual running-state planner, original captured geometry and CPU copy receipts."""
from pathlib import Path
import json,subprocess,tempfile,sys
from checkpoint_test_support import library
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.flash.weights import prepare as weights
inputs=json.loads((ROOT/'serve/image/inputs.json').read_text())['offload_data']
state=json.loads(Path(inputs['prefill_state']).read_text())
manifest=json.loads(Path(inputs['manifest']).read_text())
_,report=weights(manifest['source_pack'],Path(manifest['source_catalog']).with_name('catalog.json'),manifest,execution=dict(rotary=state['rope'],gdn_conv_offset=state['gdn_conv']-state['gdn_state'],ple_conv=state['ple_conv']))
g=report['geometry']
# Existing Flash consumers use this original ABI: indexer block4; PLE9 rows
# (ngram.hpp NG_HIST), not a guessed ZERO bank/cell byte quotient.
qsa=',\n'.join('{%dULL,%dULL,%dULL,%dULL,%dU,%dU}'%(q['idx_tail'],q['idx_dead'],q['idx_block_pos'],q['idx_pooled'],q['max_cells'],q['max_cells']//4+2) for q in state['qsa'])
prefix=r'''
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include "os/mem/state/checkpoint.h"
'''
captured='static struct mos_checkpoint_qsa actual_qsa[]={'+qsa+'};\n'
captured+='static struct mos_checkpoint_shape actual={%dULL,%dULL,%dULL,%dULL,%dU,%dU,%dU,4,actual_qsa};\n'%(state['gdn_state'],state['gdn_layer_floats']*4,state['ple_history'],9*g['n']*g['hc']*4,g['layers']-len(state['qsa']),len(state['qsa']),g['idx_dim'])
main=r'''
int main(void) {
 struct mos_checkpoint_region regions[64];mos_mem_u32 count=0;mos_mem_u64 bytes=0;
 assert(!mos_checkpoint_running_plan(&actual,157,regions,64,&count,&bytes));
 assert(count==38&&bytes==118063152); /* original running state, not464MB reset */
 assert(regions[0].bytes==117669888&&regions[1].bytes==368640);
 assert(regions[2].bytes==1536&&regions[3].bytes==512&&regions[4].bytes==4);
 assert(regions[3].mirror==actual_qsa[0].pooled+39*512);
 assert(regions[0].address==actual.gdn&&regions[1].address==actual.ple);
 assert(regions[37].offset+regions[37].bytes==bytes);
 for(unsigned n=0;n<count;n++)assert(regions[n].role<=MOS_CHECKPOINT_INDEX_POSITION);
 assert(!mos_checkpoint_running_plan(&actual,8192,NULL,0,&count,&bytes));
 assert(mos_checkpoint_running_plan(&actual,8193,regions,64,&count,&bytes)==-22);
 /* Real state payload roundtrip with the required restore-only pooled spare.
  * This is CPU transport over original typed extents, not device arithmetic. */
 uint32_t gdn[16],ple[9],tail[6],dead[2],position,pooled[18];
 for(unsigned i=0;i<16;i++)gdn[i]=100+i;
 for(unsigned i=0;i<9;i++)ple[i]=200+i;
 for(unsigned i=0;i<6;i++)tail[i]=300+i;
 dead[0]=401;dead[1]=402;position=2;memset(pooled,0x55,sizeof(pooled));
 struct mos_checkpoint_qsa q={(uintptr_t)tail,(uintptr_t)dead,(uintptr_t)&position,(uintptr_t)pooled,32,9};
 struct mos_checkpoint_shape shape={(uintptr_t)gdn,32,(uintptr_t)ple,sizeof(ple),2,1,2,4,&q};
 assert(!mos_checkpoint_running_plan(&shape,9,regions,64,&count,&bytes)&&count==5&&bytes==136);
 unsigned char image[136];
 for(unsigned i=0;i<count;i++)memcpy(image+regions[i].offset,(void *)(uintptr_t)regions[i].address,regions[i].bytes);
 memset(gdn,0,sizeof(gdn));memset(ple,0,sizeof(ple));memset(tail,0,sizeof(tail));memset(dead,0,sizeof(dead));position=0;
 for(unsigned i=0;i<count;i++) {
  memcpy((void *)(uintptr_t)regions[i].address,image+regions[i].offset,regions[i].bytes);
  if(regions[i].mirror)memcpy((void *)(uintptr_t)regions[i].mirror,image+regions[i].offset,regions[i].bytes);
 }
 assert(gdn[0]==100&&gdn[15]==115&&ple[8]==208&&tail[5]==305&&dead[1]==402&&position==2);
 assert(pooled[4]==401&&pooled[5]==402&&pooled[3]==0x55555555&&pooled[6]==0x55555555);
 /* Whole validation precedes all output writes, including resource errors. */
 memset(regions,0xa5,sizeof(regions));struct mos_checkpoint_region before[64];memcpy(before,regions,sizeof(before));
 count=77;bytes=88;
 assert(mos_checkpoint_running_plan(&shape,9,regions,4,&count,&bytes)==-28);
 assert(count==77&&bytes==88&&!memcmp(regions,before,sizeof(before)));
 mos_mem_u64 original=q.dead;q.dead=q.tail+4;
 assert(mos_checkpoint_running_plan(&shape,9,regions,64,&count,&bytes)==-22);
 assert(count==77&&bytes==88&&!memcmp(regions,before,sizeof(before)));q.dead=original;
 original=shape.gdn;shape.gdn=UINT64_MAX-3;
 assert(mos_checkpoint_running_plan(&shape,9,regions,64,&count,&bytes)==-22);shape.gdn=original;
 q.pooled_rows=0;assert(mos_checkpoint_running_plan(&shape,9,regions,64,&count,&bytes)==-22);q.pooled_rows=9;
 struct mos_checkpoint_shape saved=shape;
 assert(mos_checkpoint_running_plan(&shape,9,(void *)&shape,64,&count,&bytes)==-22&&!memcmp(&shape,&saved,sizeof(shape)));
 mos_mem_u64 both=0;
 assert(mos_checkpoint_running_plan(&shape,9,regions,64,(void *)&both,&both)==-22&&!both);
 assert(!mos_checkpoint_running_plan(&shape,0,regions,64,&count,&bytes));
 assert(count==5&&bytes==136&&regions[3].mirror==(uintptr_t)pooled);
 return 0;
}
'''
with tempfile.TemporaryDirectory() as temporary:
 path=Path(temporary);(path/'test.c').write_text(prefix+captured+main)
 subprocess.run(['cc','-std=gnu11','-O1','-g','-Werror','-fsanitize=address,undefined','-I',str(ROOT),str(path/'test.c'),library(path),'-ldl','-lpthread','-lm','-o',str(path/'test')],check=True)
 subprocess.run([str(path/'test')],check=True)
print('PASS actual checkpoint planner: original38regions/118063152B, pooled-spare restore, validation/no mutation; no GPU/cache-hit claim')
