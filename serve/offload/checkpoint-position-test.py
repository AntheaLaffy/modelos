#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Original Q8 layout and real positional planner with opaque CPU payloads."""
from pathlib import Path
import json,subprocess,tempfile
from checkpoint_test_support import library
ROOT=Path(__file__).resolve().parents[2]
q=json.loads(Path('/workspaces/core/mtp-family/family/prefill-state.json').read_text())['qsa'][0]
source=r'''
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include "os/mem/state/checkpoint.h"
static int actual_pages[2048];
static struct mos_checkpoint_q8 actual={ACTUAL,actual_pages,2048,2048,4,2,256,128,4,2050,0,0};
static unsigned char k[2048],v[2048],ks[64],vs[64],k2[2048],v2[2048],ks2[64],vs2[64];
static uint32_t pool[64],pool2[64];
int main(void) {
 for(unsigned i=0;i<2048;i++)actual_pages[i]=i;
 struct mos_checkpoint_region plan[64],target[64];mos_mem_u32 n=0,m=0;mos_mem_u64 bytes=0,other=0;
 assert(!mos_checkpoint_q8_plan(&actual,157,plan,64,&n,&bytes)&&n==5&&bytes==188928);
 assert(plan[0].address==actual.key&&plan[0].bytes==81920);
 assert(plan[2].bytes==2560&&plan[4].bytes==39*512);
 assert(!mos_checkpoint_q8_plan(&actual,8192,NULL,0,&n,&bytes)&&n==5&&bytes==9699328);
 assert(mos_checkpoint_q8_plan(&actual,8193,plan,64,&n,&bytes)==-22);
 /* Different resident page maps: same canonical payload, different scatter.
  * Rounded last page is privately owned; only completed pooled rows travel.
  * The moving spare belongs to the separately saved running DEAD state. */
 int map[]={2,0,1},map2[]={1,3,0};
 struct mos_checkpoint_q8 a={(uintptr_t)k,(uintptr_t)v,(uintptr_t)ks,(uintptr_t)vs,(uintptr_t)pool,
  map,3,4,4,2,64,8,4,8,9,0};
 struct mos_checkpoint_q8 b={(uintptr_t)k2,(uintptr_t)v2,(uintptr_t)ks2,(uintptr_t)vs2,(uintptr_t)pool2,
  map2,3,4,4,2,64,8,4,8,9,0};
 for(unsigned i=0;i<sizeof(k);i++){k[i]=i/512*37+i%127;v[i]=i/512*11+i%113;}
 for(unsigned i=0;i<sizeof(ks);i++){ks[i]=i+7;vs[i]=i+93;}
 for(unsigned i=0;i<64;i++)pool[i]=i*71;
 memset(k2,0xa5,sizeof(k2));memset(v2,0xa5,sizeof(v2));
 memset(ks2,0xa5,sizeof(ks2));memset(vs2,0xa5,sizeof(vs2));memset(pool2,0xa5,sizeof(pool2));
 assert(!mos_checkpoint_q8_plan(&a,9,plan,64,&n,&bytes)&&n==9&&bytes==3232);
 assert(!mos_checkpoint_q8_plan(&b,9,target,64,&m,&other)&&m==13&&other==bytes);
 unsigned char snapshot[3232];
 for(unsigned i=0;i<n;i++)memcpy(snapshot+plan[i].offset,(void *)(uintptr_t)plan[i].address,plan[i].bytes);
 for(unsigned i=0;i<m;i++)memcpy((void *)(uintptr_t)target[i].address,snapshot+target[i].offset,target[i].bytes);
 for(unsigned i=0;i<3;i++){
  assert(!memcmp(k+map[i]*512,k2+map2[i]*512,512));
  assert(!memcmp(v+map[i]*512,v2+map2[i]*512,512));
  assert(!memcmp(ks+map[i]*16,ks2+map2[i]*16,16));
  assert(!memcmp(vs+map[i]*16,vs2+map2[i]*16,16));
 }
 assert(!memcmp(pool,pool2,64)&&pool2[16]==0xa5a5a5a5);
 for(unsigned i=0;i<512;i++)assert(k2[2*512+i]==0xa5&&v2[2*512+i]==0xa5);
 for(unsigned i=0;i<16;i++)assert(ks2[2*16+i]==0xa5&&vs2[2*16+i]==0xa5);
 /* Draft is the same original Q8 layout without any indexer payload. */
 a.pooled=a.index_width=a.index_block=a.pooled_rows=0;
 assert(!mos_checkpoint_q8_plan(&a,9,plan,64,&n,&bytes)&&n==8&&bytes==3168);
 struct mos_checkpoint_region before[64];memcpy(before,plan,sizeof(plan));n=77;bytes=88;
 map[2]=map[0];assert(mos_checkpoint_q8_plan(&a,9,plan,64,&n,&bytes)==-22);map[2]=1;
 map[2]=-1;assert(mos_checkpoint_q8_plan(&a,9,plan,64,&n,&bytes)==-22);map[2]=1;
 assert(mos_checkpoint_q8_plan(&a,9,plan,7,&n,&bytes)==-28);
 assert(n==77&&bytes==88&&!memcmp(before,plan,sizeof(plan)));
 assert(mos_checkpoint_q8_plan(&a,9,(void *)&a,64,&n,&bytes)==-22);
 assert(mos_checkpoint_q8_plan(&a,9,(void *)map,64,&n,&bytes)==-22);
 mos_mem_u64 shared=0;assert(mos_checkpoint_q8_plan(&a,9,plan,64,(void *)&shared,&shared)==-22);
 a.key=UINT64_MAX-3;assert(mos_checkpoint_q8_plan(&a,9,plan,64,&n,&bytes)==-22);
 return 0;
}
'''.replace('ACTUAL',','.join(str(q[k])+'ULL' for k in ('k','v','k_scale','v_scale','idx_pooled')))
with tempfile.TemporaryDirectory(prefix='modelos-checkpoint-position-') as temporary:
    d=Path(temporary);(d/'test.c').write_text(source)
    subprocess.run(['cc','-std=gnu11','-O1','-g','-Wall','-Wextra','-Werror',
                    '-fsanitize=address,undefined','-I',str(ROOT),str(d/'test.c'),library(d),'-ldl','-lpthread','-lm','-o',str(d/'check')],check=True)
    subprocess.run([str(d/'check')],check=True)
print('PASS original paged Q8 positional planner: canonical permuted-map roundtrip, completed pooled rows, original8192bound, validation/no mutation; CPU only')
