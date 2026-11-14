"""Original-operator ABI and actual C/Rust CPU-choice composition."""
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from models.flash.programs import KERNELS, modules, functions, sections
from serve.kernels.inventory import parameter_layout
ROOT=Path(__file__).resolve().parents[2]

def body(source,name):
    start=source.index('static int '+name+'(');at=source.index('{',start);depth=1;end=at+1
    while depth:
        depth+=(source[end]=='{')-(source[end]=='}');end+=1
    return source[start:end]+'\n'

class Decision(unittest.TestCase):
    def test_stable_choice_and_rejected_submissions(self):
        with tempfile.TemporaryDirectory() as directory:
            binary=Path(directory)/'decision'
            subprocess.run(['rustc','--edition=2021','--test',str(ROOT/'models/flash/decision.rs'),'-o',str(binary)],check=True)
            subprocess.run([str(binary)],check=True)

    def test_saved_original_parameter_abis(self):
        config=json.loads((ROOT/'serve/image/inputs.json').read_text())['offload_data']
        executable=Path(config['prefill_executable'])
        if not executable.is_file():self.skipTest('original executable not present')
        expected={
            'choice_scan':[(0,0,40),(1,40,4)],
            'choice_map':[(0,0,8),(1,8,8),(2,16,4)],
            'choice_patch':[(0,0,8),(1,8,8),(2,16,4)],
            'choice_gather':[(0,0,8),(1,8,8),(2,16,8),(3,24,8),(4,32,8)],
            'choice_diagonal':[(0,0,8),(1,8,8),(2,16,8),(3,24,4),(4,28,4)],
            'choice_copy':[(0,0,8),(1,8,8),(2,16,4)],
        }
        blobs=modules(executable)
        for role,space,ident,targs,*source in KERNELS:
            if role not in expected:continue
            pattern=re.compile('^_ZN'+re.escape(space)+'.*?'+re.escape(f'{len(ident)}{ident}{targs}')+'E')
            hits=[(blob,name) for blob in blobs for name in functions(blob) if pattern.search(name)]
            self.assertTrue(hits,role)
            for blob,name in hits:
                records={section:dict(data=blob[row[4]:row[4]+row[5]]) for section,row in sections(blob)}
                self.assertEqual(parameter_layout(records,name),expected[role],role)

    def test_actual_owner_to_rust_composer(self):
        source=(ROOT/'serve/offload/prefill.c').read_text()
        code=r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <errno.h>
typedef uint8_t u8;typedef uint16_t u16;typedef uint32_t u32;typedef uint64_t u64;
#include "models/flash/prompt.h"
#include "models/flash/decision.h"
#include "serve/offload/prefill-share.h"
#define PF_CPU_SHARE_AUTO 0xffffffffU
#define MOS_STRATA_GPU 1U
#define MOS_STRATA_RAM 2U
#define min_t(t,a,b) ((t)(a)<(t)(b)?(t)(a):(t)(b))
struct mos_strata_residency {u32 flags;u64 gpu_va;int slot;};
struct prefill_args {u8 data[1144];u32 n,used;int error;};
struct prefill_path {
 struct mos_flash_prompt_source source;struct mos_flash_choice_layout choice;
 struct {void *cpu;u64 va;} host;struct {u64 va;} group_tables;
 struct {u64 gu;} buf;u64 choice_host,cnt,share_c_ema,share_g_ema;bool choice_readback;
};
struct joint_owner {struct prefill_path prefill;struct {u32 cpu_share_permille;} policy;
 struct {struct {struct mos_strata_residency *residency;} tier;} instance;};
static u32 calls,fail;
static int prefill_launch(struct joint_owner *o,u32 role,u32 gx,u32 gy,u32 gz,u32 bx,u32 by,u32 bz,u32 dynamic,const struct prefill_args *a){
 (void)o;(void)dynamic;assert(role>=MOS_PREFILL_GROUP_COUNT&&role<=MOS_PREFILL_CHOICE_COPY);
 assert(gx&&gy==1&&gz==1&&bx&&bx<=1024&&by==1&&bz==1&&a->used<=48&&!a->error);
 calls++;return calls==fail?-EIO:0;
}
'''
        code+=body(source,'prefill_choice_op')+body(source,'prefill_choice')
        code+=r'''
int main(void){
 _Static_assert(sizeof(struct mos_flash_choice_layout)==56,"layout ABI");
 _Static_assert(sizeof(struct mos_flash_choice_input)==72,"input ABI");
 _Static_assert(sizeof(struct mos_flash_choice_op)==72,"operator ABI");
 struct joint_owner o={0};struct prefill_path *p=&o.prefill;
 struct mos_prefill_geometry geometry={.experts=512,.top_k=10};
 p->source.weights.geometry=&geometry;p->source.chunk=128;
 assert(!mos_flash_choice_layout(512,1280,&p->choice));
 p->host.cpu=calloc(1,p->choice.host_bytes);assert(p->host.cpu);
 p->host.va=0x10000000;p->group_tables.va=0x20000000;p->buf.gu=0x30000000;
 assert(!mos_flash_choice_seed(512,1280,1536,p->host.cpu,p->choice.host_bytes));
 struct mos_strata_residency placement[1024]={0};o.instance.tier.residency=placement;
 for(u32 e=0;e<512;e++)placement[512+e]=(struct mos_strata_residency){.flags=MOS_STRATA_RAM,.slot=-1};
 placement[512].flags|=MOS_STRATA_GPU;placement[512].gpu_va=0x100000;placement[512].slot=0;
 placement[513].flags=0; /* disk */
 placement[514].flags|=MOS_STRATA_GPU;placement[514].gpu_va=0x110000; /* invalid GPU slot: still RAM */
 o.policy.cpu_share_permille=PF_CPU_SHARE_AUTO;p->share_c_ema=159000;p->share_g_ema=47900;
 assert(!prefill_choice(&o,1,true)&&p->choice_readback&&calls>90);
 u32 *take=(u32 *)((u8 *)p->host.cpu+p->choice.take);
 for(u32 n=0;n<=512;n++)assert(take[n]==prefill_share_take(159000,47900,n,512));
 u32 *cp=(u32 *)((u8 *)p->host.cpu+p->choice.cpu_patch),*gp=(u32 *)((u8 *)p->host.cpu+p->choice.gpu_patch);
 assert(cp[0]==0&&!cp[1]&&cp[2]==1&&!cp[3]&&gp[0]==0&&!gp[1]);
 calls=0;p->choice_readback=false;assert(!prefill_choice(&o,1,false)&&p->choice_readback);
 for(u32 n=0;n<=512;n++)assert(take[n]==0);
 calls=0;p->choice_readback=false;o.policy.cpu_share_permille=450;assert(!prefill_choice(&o,1,true));
 for(u32 n=0;n<=512;n++)assert(take[n]==(n*450+500)/1000);
 calls=0;fail=3;p->choice_readback=false;assert(prefill_choice(&o,1,true)==-EIO&&calls==3&&!p->choice_readback);
 free(p->host.cpu);return 0;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            library=Path(directory)/'libdecision.so';binary=Path(directory)/'check'
            subprocess.run(['rustc','--edition=2021','--crate-type=cdylib',str(ROOT/'models/flash/decision.rs'),'-o',str(library)],check=True)
            subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-I',str(ROOT),'-x','c','-','-x','none',str(library),'-Wl,-rpath,'+directory,'-o',str(binary)],input=code,text=True,check=True)
            subprocess.run([str(binary)],check=True)

if __name__=='__main__':unittest.main()