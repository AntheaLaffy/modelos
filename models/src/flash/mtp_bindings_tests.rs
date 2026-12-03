// SPDX-License-Identifier: MIT
extern crate std;
use super::tensor::*;
use std::vec::Vec;

fn encoded() -> Vec<Vec<u8>> {
    let output = std::process::Command::new("python3")
        .current_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/.."))
        .arg("-c")
        .arg(
            r#"
import json
from models.flash.weights import encode,GEOMETRY,ROLES
n,hc,lr,hd,nh,ff,ne,ih,idim=256,2,8,32,2,64,32,4,16
wide=n*hc
g=dict.fromkeys((name for name,_ in GEOMETRY),1)
g.update(layers=1,n=n,hc=hc,lr=lr,head_dim=hd,heads=nh,ff=ff,experts=ne,
 idx_heads=ih,idx_dim=idim,rope_dims=16)
front=[(n,1,0),(n,n,8),(wide,1,0),(n,n,8),(wide,1,0),
 (wide,lr,30),(lr,wide,30),(n,hd,8),(n,hd,8),(hd,1,0)]
rest=[(wide,1,0),(wide,lr,30),(lr,wide,30),(wide,hc,30),(n,ne,30),
 (ff,n,8),(n,ff,8),(n,ff,8),(n,1,30),(wide,hc,30),
 (wide,1,0),(wide,lr,30),(lr,wide,30),(n,(ih+1)*idim,8),
 (idim,1,0),(idim,1,0),(nh*hd,n,8),(hd,1,0),(n,nh*hd*2,8)]
def views(shapes,first):
 return [(0 if k==8 else (first+i)*4096, (first+i)*4096 if k==8 else 0,ni,no,k)
         for i,(ni,no,k) in enumerate(shapes)]
globals_=[(0x10000,0,n,512,30),(0x11000,0,wide,1,0),
 (0x12000,0,wide,lr,30),(0x13000,0,lr,wide,30)]+views(front,32)
heads=[(0,0x700000,n,512,14),(0,0x800000,n,64,14),(0x900000,0,64,1,26)]
suffix=views(rest,64)+[(0xa00000,0,707788800,1,24)]
state=dict(rotary=dict(theta_scale=0x3f800000,freq_scale=0x3f800000,
 corr_low=0,corr_high=0,ext_factor=0,attn_factor=0x3f800000,max_pos=1024,
 mrope=0,cos=0x400000,sin=0x500000),gdn_conv_offset=1024,ple_conv=0x600000)
args=dict(eps=1e-6,rope_base=1e6,ple_scale=0x3d000000,attn_scale=0x3d3504f3,
 blocks=[(8,32,34)],execution=state,draft_flags=3,aliases=[(0x10000,1<<24)])
t=[[None]*len(ROLES)]
print(json.dumps([list(encode(t,globals_,[],g,**args)),
 list(encode(t,globals_,[],g,heads=heads,**args)),
 list(encode(t,globals_,[],g,heads=heads,draft_rest=suffix,**args)),
 list(encode(t,globals_,[],g,draft_rest=suffix,**args))]))
"#,
        )
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn complete_mtp_suffix_preserves_front_and_head_slots() {
    let rows = encoded();
    let full = crate::flash::weights::parse(&rows[2]).unwrap();
    let (_weight_owner, maps) = crate::flash::runtime::tests::mapped_aliases([(0x10000, 1 << 24)]);
    let refs: Vec<_> = maps.iter().collect();
    unsafe { full.bind(&refs) }.unwrap();
    assert_eq!(full.globals(), 37);
    for data in &rows[..2] {
        let old = crate::flash::weights::parse(data).unwrap();
        unsafe { old.bind(&refs) }.unwrap();
        for i in 0..old.globals() {
            let a = old.global(i).unwrap();
            let b = full.global(i).unwrap();
            assert_eq!(
                (a.data, a.native, a.ne0, a.ne1, a.kind),
                (b.data, b.native, b.ne0, b.ne1, b.kind)
            );
        }
        for role in FRONT_COUNT..COUNT {
            assert!(old.draft_tensor(role).is_err());
        }
        assert!(old.draft_experts().is_err());
    }
    for role in 0..COUNT {
        assert_eq!(
            full.draft_global(role).unwrap(),
            4 + role + if role < FRONT_COUNT { 0 } else { 3 }
        );
        full.draft_tensor(role).unwrap();
    }
    assert!(full.draft_global(COUNT).is_err());
    let pool = full.draft_experts().unwrap();
    assert_eq!(
        (pool.data, pool.native, pool.ne0, pool.ne1, pool.kind),
        (0xa00000, 0, 707788800, 1, 24)
    );
    let no_head = crate::flash::weights::parse(&rows[3]).unwrap();
    unsafe { no_head.bind(&refs) }.unwrap();
    assert_eq!(no_head.globals(), 37);
    assert!(no_head
        .head_tensor(crate::flash::native_head::Tensor::Full)
        .is_err());
    for role in FRONT_COUNT..COUNT {
        no_head.draft_tensor(role).unwrap();
    }
    assert_eq!(no_head.draft_experts().unwrap().data, pool.data);
}

#[test]
fn optional_mtp_views_validate_on_selection() {
    let rows = encoded();
    let data = &rows[2];
    let w = crate::flash::weights::parse(data).unwrap();
    let start = unsafe { modelos_core::image::record::<u32>(data, 56) }.unwrap() as usize;
    for (role, field, value) in [
        (ATTENTION_INJECT, 20, 1u32),
        (SHARED_DOWN, 16, 32),
        (INDEX_QK, 20, 16),
        (QUERY, 24, 14),
        (MIXER_NORM, 24, 30),
    ] {
        let mut changed = data.clone();
        let at = start + w.draft_global(role).unwrap() as usize * 32 + field;
        changed[at..at + 4].copy_from_slice(&value.to_le_bytes());
        let old_reader = crate::flash::weights::parse(&changed).unwrap();
        assert!(old_reader.draft_tensor(role).is_err());
        old_reader
            .head_tensor(crate::flash::native_head::Tensor::Full)
            .unwrap();
    }
    for (field, value) in [(28, 0u32), (28, 0x10001), (16, 0), (20, 512), (24, 42)] {
        let mut changed = data.clone();
        let at = start + 36 * 32 + field;
        // Existing table admission requires an absent shape to be a fully
        // empty view. Optional selection then reports the missing asset.
        if field == 16 {
            changed[at - field..at - field + 32].fill(0);
        } else {
            changed[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        let old_reader = crate::flash::weights::parse(&changed).unwrap();
        assert!(old_reader.draft_experts().is_err());
        old_reader.draft_tensor(QUERY).unwrap();
    }
}

#[test]
fn production_mtp_views_match_original_dense_index_and_resident_pool() {
    let value = crate::flash::runtime::tests::original_capture(r#"
import json,shlex
from kernels.capture.image.ext4 import Ext4
from kernels.capture.image.metadata import source_arguments
from models.flash.state import prepare as state
from models.flash.weights import prepare,Placement,DRAFT,DRAFT_REST
r=recipe
m=json.loads(Path(r['manifest']).read_text());profile=json.loads(Path(r['prefill_state']).read_text())
_,s=state(r['prefill_state'])
w,report=prepare(m['source_pack'],Path(m['source_catalog']).with_name('catalog.json'),m,
 execution=s['execution'],arguments=source_arguments(m['source_run']),draft_profile=profile['draft_qsa'])
o=json.loads(Path(m['source_catalog']).with_name('catalog.json').read_text())['objects']
pack=Ext4(m['source_pack']);place=Placement(m)
dense=o['source/mtp/rt/dense.bin'];base=place.logical(dense['logical'],dense['bytes'])
index={}
for line in pack.lookup('mtp/rt/dense.txt').decode().splitlines():
 row=shlex.split(line,comments=True)
 if row:
  name,kind,height,width,offset,size=row
  index[name]=[base+int(offset),int(width),int(height),{'f32':0,'bf16':30,'q8_0':8}[kind]]
p=next(p for p in a.programs['programs'] if p['name'].startswith('mtp-draft-1-'))
calls=a.invocations(p['name'],tolerate_missing=True)
resident=next(c for c in calls if 'group_resident_kernel' in c['name'])
pool=o['source/mtp/rt/experts.bin']
print(json.dumps(dict(weights=list(w),dense=[index[name] for name in DRAFT+DRAFT_REST],
 pool=[place.logical(pool['logical'],pool['bytes']),pool['bytes']],
 resident=resident['values'],shapes=report['native_mmvq_shapes'],
 aliases=[(a['va'],b['backing_bytes']) for b in m['banks'] for a in b['aliases']])))
"#);
    let bytes: Vec<u8> = serde_json::from_value(value["weights"].clone()).unwrap();
    let w = crate::flash::weights::parse(&bytes).unwrap();
    let aliases: Vec<(u64, u64)> = serde_json::from_value(value["aliases"].clone()).unwrap();
    let (_weight_owner, maps) = crate::flash::runtime::tests::mapped_aliases(aliases);
    let refs: Vec<_> = maps.iter().collect();
    unsafe { w.bind(&refs) }.unwrap();
    for role in 0..COUNT {
        let t = w.draft_tensor(role).unwrap();
        let e = &value["dense"][role as usize];
        assert_eq!(
            if t.kind == 8 { t.native } else { t.data },
            e[0].as_u64().unwrap()
        );
        assert_eq!(u64::from(t.ne0), e[1].as_u64().unwrap());
        assert_eq!(u64::from(t.ne1), e[2].as_u64().unwrap());
        assert_eq!(u64::from(t.kind), e[3].as_u64().unwrap());
        if t.kind == 8 {
            for rows in 1..=8 {
                assert!(value["shapes"]
                    .as_array()
                    .unwrap()
                    .contains(&serde_json::json!([t.kind, rows, t.ne1])));
            }
        }
    }
    let pool = w.draft_experts().unwrap();
    assert_eq!(pool.data, value["pool"][0].as_u64().unwrap());
    assert_eq!(pool.data, value["resident"][3].as_u64().unwrap());
    assert_eq!(u64::from(pool.ne0), value["pool"][1].as_u64().unwrap());
    // Source resident grouping supplies expert.hpp's stride, not a GGUF
    // matrix/block pitch. The producer publishes only this opaque extent.
    assert_eq!(
        u64::from(pool.ne0),
        value["resident"][4].as_u64().unwrap() * u64::from(w.geometry().unwrap().experts)
    );
}
