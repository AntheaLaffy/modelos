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
#define PF_CPU_ROWS_MAX 1536U
#define READ_ONCE(x) (x)
#define PF_CPU_SHARE_AUTO 0xffffffffU
#define MOS_STRATA_GPU 1U
#define MOS_STRATA_RAM 2U
#define min_t(t,a,b) ((t)(a)<(t)(b)?(t)(a):(t)(b))
struct mos_strata_residency {u32 flags;u64 gpu_va;int slot;};
struct prefill_args {u8 data[1144];u32 n,used;int error;};
struct prefill_path {
 struct mos_flash_prompt_source source;struct mos_flash_choice_layout choice;struct mos_flash_rows_layout rows;
 struct {void *cpu;u64 va;} host;struct {u64 va;} group_tables;
 struct {u64 gu;} buf;u64 choice_host,cnt,share_c_ema,share_g_ema,ids,src,slot,bounds;u16 share_take[1];bool choice_readback,resident_prefix;
};
struct joint_owner {struct prefill_path prefill;struct {u32 cpu_share_permille;} policy;
 struct {struct {struct mos_strata_residency *residency;} tier;} instance;};
static u32 calls,fail,places;static u32 place_n,place_k,place_e;
static int prefill_launch(struct joint_owner *o,u32 role,u32 gx,u32 gy,u32 gz,u32 bx,u32 by,u32 bz,u32 dynamic,const struct prefill_args *a){
 (void)o;(void)dynamic;assert(role>=MOS_PREFILL_GROUP_COUNT&&role<=MOS_PREFILL_CHOICE_COPY);
 assert(gx&&gy==1&&gz==1&&bx&&bx<=1024&&by==1&&bz==1&&a->used<=80&&!a->error);
 if(role==MOS_PREFILL_GROUP_PLACE){
  assert(a->used==80);places++;memcpy(&place_n,a->data+8,4);memcpy(&place_k,a->data+16,4);memcpy(&place_e,a->data+20,4);
 }
 calls++;return calls==fail?-EIO:0;
}
'''
        code+=body(source,'prefill_choice_op')+body(source,'prefill_choice')+body(source,'prefill_rows')
        start=source.index(' u32 counted=0;',source.index('static int prefill_moe_walk('))
        end=source.index(' p->share_take[l]=n-ng;',start)+len(' p->share_take[l]=n-ng;')
        code+='\nstatic int actual_row_validation(struct prefill_path *p,u32 *cnt,u32 *order,u32 *bounds,u8 *host,u32 e_count,u32 entries){u32 l=0;\n'+source[start:end]+'\nreturn 0;}\n'
        code+=r'''
int main(void){
 _Static_assert(sizeof(struct mos_flash_choice_layout)==56,"layout ABI");
 _Static_assert(sizeof(struct mos_flash_choice_input)==72,"input ABI");
 _Static_assert(sizeof(struct mos_flash_choice_op)==104,"operator ABI");
 struct joint_owner o={0};struct prefill_path *p=&o.prefill;
 struct mos_prefill_geometry geometry={.experts=512,.top_k=10};
 p->source.weights.geometry=&geometry;p->source.chunk=128;
 assert(!mos_flash_choice_layout(512,1280,&p->choice));
 assert(!mos_flash_rows_layout(512,1280,&p->rows));
 p->host.cpu=calloc(1,p->rows.host_bytes);assert(p->host.cpu);
 p->host.va=0x10000000;p->group_tables.va=0x20000000;p->buf.gu=0x30000000;
 assert(!mos_flash_choice_seed(512,1280,1536,p->host.cpu,p->choice.host_bytes));
 assert(!mos_flash_rows_seed(512,1280,p->host.cpu,p->rows.host_bytes));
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
 fail=calls=places=0;p->choice_readback=false;p->resident_prefix=true;
 p->ids=0x40000;p->src=0x50000;p->slot=0x60000;p->bounds=0x100;
 assert(!prefill_rows(&o,1,128,true)&&p->choice_readback&&calls>70&&places==4);
 assert(place_n==128*10&&place_k==10&&place_e==512);
 u32 *tier=(u32 *)((u8 *)p->host.cpu+p->rows.tiers);
 assert(tier[0]==0&&tier[1]==1&&tier[2]==1);for(u32 i=512;i<1024;i++)assert(tier[i]==2);
 calls=places=0;p->resident_prefix=false;assert(!prefill_rows(&o,1,128,false));
 for(u32 i=0;i<512;i++)assert(!tier[i]);
 calls=0;fail=5;p->choice_readback=false;
 assert(prefill_rows(&o,1,128,true)==-EIO&&calls==5&&!p->choice_readback);
 calls=0;p->choice_readback=false;assert(prefill_rows(&o,1,141,true)==-EINVAL&&!calls&&!p->choice_readback);
 u32 cnt4[4]={2,0,1,2},order4[7]={2,0,3,4,3,2,3},bounds4[5]={0,1,3,5,5};
 u32 *flags=(u32 *)((u8 *)p->host.cpu+p->choice.flags);memset(flags,0,5*4);flags[3]=1;flags[4]=2;
 assert(!actual_row_validation(p,cnt4,order4,bounds4,p->host.cpu,4,5)&&p->share_take[0]==1);
 order4[1]=2;assert(actual_row_validation(p,cnt4,order4,bounds4,p->host.cpu,4,5)==-ERANGE);order4[1]=0;
 order4[0]=4;assert(actual_row_validation(p,cnt4,order4,bounds4,p->host.cpu,4,5)==-ERANGE);order4[0]=2;
 bounds4[1]=3;assert(actual_row_validation(p,cnt4,order4,bounds4,p->host.cpu,4,5)==-ERANGE);bounds4[1]=1;
 flags[3]=0;assert(actual_row_validation(p,cnt4,order4,bounds4,p->host.cpu,4,5)==-ERANGE);flags[3]=1;
 cnt4[0]=3;assert(actual_row_validation(p,cnt4,order4,bounds4,p->host.cpu,4,5)==-ERANGE);cnt4[0]=2;
 order4[4]=5;assert(actual_row_validation(p,cnt4,order4,bounds4,p->host.cpu,4,5)==-ERANGE);
 u32 many_counts[512],many_order[515],many_bounds[513];
 for(u32 i=0;i<512;i++){many_counts[i]=8;many_order[i]=i;many_bounds[i]=8*i;flags[i]=1;}
 many_order[512]=512;many_order[513]=0;many_order[514]=0;many_bounds[512]=4096;flags[512]=512;
 assert(actual_row_validation(p,many_counts,many_order,many_bounds,p->host.cpu,512,4096)==-ERANGE);
 _Static_assert(sizeof(struct mos_flash_rows_layout)==32,"rows layout ABI");
 _Static_assert(sizeof(struct mos_flash_rows_input)==48,"rows inputs ABI");
 free(p->host.cpu);return 0;
}
'''
        with tempfile.TemporaryDirectory() as directory:
            library=Path(directory)/'libdecision.so';binary=Path(directory)/'check'
            subprocess.run(['rustc','--edition=2021','--crate-type=cdylib',str(ROOT/'models/flash/decision.rs'),'-o',str(library)],check=True)
            subprocess.run(['cc','-std=gnu11','-Wall','-Wextra','-Werror','-I',str(ROOT),'-x','c','-','-x','none',str(library),'-Wl,-rpath,'+directory,'-o',str(binary)],input=code,text=True,check=True)
            subprocess.run([str(binary)],check=True)

if __name__=='__main__':unittest.main()