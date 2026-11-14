#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Actual parked-provider statistics regression; no GPU or copied algorithm."""
from pathlib import Path
import subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.offload.context_recorder import function_span
source=(ROOT/"serve/offload/model.c").read_text()
start,end=function_span(source,"FLASH_API int mos_strata_model_layer_routes(")
code=r"""
#include <assert.h>
#include <errno.h>
#include <stdint.h>
#include <string.h>
typedef uint64_t mos_u64;typedef uint32_t mos_u32;typedef uint32_t u32;
#define FLASH_API
#define MOS_STRATA_ROUTE_LAYERS 64
#define min_t(type,a,b) ((type)(a)<(type)(b)?(type)(a):(type)(b))
struct image {u32 layers;};
struct mos_strata_instance {struct {struct image *image;} binding;mos_u64 layer_routed[64],layer_cpu[64];};
struct joint_owner {u32 load_phase,close_phase;mos_u64 tier_moves,tier_bytes_in,tier_bytes_out;struct mos_strata_instance instance;};
"""+source[start:end]+r"""
int main(void) {
 struct joint_owner owner={0};mos_u64 routed[64],cpu[64],moves[3];
 for(unsigned i=0;i<64;i++){routed[i]=cpu[i]=99;owner.instance.layer_routed[i]=i+1;owner.instance.layer_cpu[i]=i+2;}
 moves[0]=moves[1]=moves[2]=99;
 assert(mos_strata_model_layer_routes(0,routed,cpu,64,moves)==-EINVAL);
 /* Same parked owner retained after source restore: no bound Image yet. */
 owner.load_phase=10;
 assert(mos_strata_model_layer_routes(&owner,routed,cpu,64,moves)==-EBUSY);
 assert(routed[0]==99&&cpu[0]==99&&moves[0]==99&&moves[2]==99);
 owner.instance.binding.image=(void *)1;owner.load_phase=5;
 assert(mos_strata_model_layer_routes(&owner,routed,cpu,64,moves)==-EBUSY);
 owner.load_phase=10;owner.close_phase=1;
 assert(mos_strata_model_layer_routes(&owner,routed,cpu,64,moves)==-EBUSY);
 struct image image={3};owner.close_phase=0;owner.instance.binding.image=&image;
 owner.tier_moves=7;owner.tier_bytes_in=8;owner.tier_bytes_out=9;
 assert(mos_strata_model_layer_routes(&owner,routed,cpu,64,moves)==3);
 assert(routed[0]==1&&routed[2]==3&&routed[3]==99&&cpu[2]==4&&cpu[3]==99);
 assert(moves[0]==7&&moves[1]==8&&moves[2]==9);
 image.layers=128;assert(mos_strata_model_layer_routes(&owner,routed,cpu,64,moves)==64);
 assert(mos_strata_model_layer_routes(&owner,routed,cpu,1,moves)==1);
 assert(mos_strata_model_layer_routes(&owner,0,cpu,64,moves)==-EINVAL);
 return 0;
}
"""
with tempfile.TemporaryDirectory(prefix="modelos-park-stats-") as temporary:
    d=Path(temporary);(d/"stats.c").write_text(code)
    subprocess.run(["cc","-std=gnu11","-Wall","-Wextra","-Werror","-fsanitize=address,undefined",
                    str(d/"stats.c"),"-o",str(d/"check")],check=True)
    subprocess.run([str(d/"check")],check=True)
print("PASS actual layer_routes body: parked/unbound/activating/closing preserve outputs, bound counts remain bounded")
