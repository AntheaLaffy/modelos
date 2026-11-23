// SPDX-License-Identifier: MIT
extern crate std;
use super::Tensor;
use std::vec::Vec;

fn encoded(draft: bool) -> (Vec<u8>, Vec<u8>) {
    let output = std::process::Command::new("python3")
        .current_dir("/workspaces/repository")
        .arg("-c")
        .arg(
            r#"
import json,sys
from models.flash.weights import encode,GEOMETRY,ROLES,GLOBALS
draft=bool(int(sys.argv[1]));n,hc,lr,hd=256,2,8,32
g=dict.fromkeys((name for name,_ in GEOMETRY),1)
g.update(layers=1,n=n,hc=hc,lr=lr,head_dim=hd,rope_dims=16)
global_rows=[(0x1000,0,n,512,30),(0x2000,0,n*hc,1,0),
             (0x3000,0,n*hc,lr,30),(0x4000,0,lr,n*hc,30)]
if draft:
 shapes=[(n,1,0),(n,n,8),(n*hc,1,0),(n,n,8),(n*hc,1,0),
         (n*hc,lr,30),(lr,n*hc,30),(n,hd,8),(n,hd,8),(hd,1,0)]
 global_rows += [(0 if k==8 else 0x100000+i*4096,
                  0x100000+i*4096 if k==8 else 0,ni,no,k)
                 for i,(ni,no,k) in enumerate(shapes)]
state=dict(rotary=dict(theta_scale=0x3f800000,freq_scale=0x3f800000,
 corr_low=0,corr_high=0,ext_factor=0,attn_factor=0x3f800000,max_pos=1024,
 mrope=0,cos=0x400000,sin=0x500000),gdn_conv_offset=1024,ple_conv=0x600000)
args=dict(eps=1e-6,rope_base=1e6,ple_scale=0x3d000000,attn_scale=0x3d3504f3,
 blocks=[(14,256,210)],execution=state,draft_flags=3 if draft else None)
t=[[None]*len(ROLES)]
heads=[(0,0x700000,n,512,14),(0,0x800000,n,64,14),(0x900000,0,64,1,26)]
print(json.dumps([list(encode(t,global_rows,[],g,**args)),
                  list(encode(t,global_rows,[],g,heads=heads,**args))]))
"#,
        )
        .arg(if draft { "1" } else { "0" })
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&output.stderr)
    );
    let rows: Vec<Vec<u8>> = serde_json::from_slice(&output.stdout).unwrap();
    (rows[0].clone(), rows[1].clone())
}

#[test]
fn optional_head_suffix_preserves_legacy_and_e9_roles() {
    for draft in [false, true] {
        let (legacy, extended) = encoded(draft);
        let old = crate::flash::weights::parse(&legacy).unwrap();
        let new = crate::flash::weights::parse(&extended).unwrap();
        assert_eq!(old.globals(), if draft { 14 } else { 4 });
        assert_eq!(new.globals(), old.globals() + 3);
        for role in 0..old.globals() {
            let a = old.global(role).unwrap();
            let b = new.global(role).unwrap();
            assert_eq!(
                (a.data, a.native, a.ne0, a.ne1, a.kind),
                (b.data, b.native, b.ne0, b.ne1, b.kind)
            );
        }
        for role in [Tensor::Full, Tensor::Draft, Tensor::Vocabulary] {
            assert!(old.head_global(role).is_err());
            assert!(old.head_tensor(role).is_err());
            assert_eq!(new.head_global(role).unwrap(), old.globals() + role as u32);
        }
        let full = new.head_tensor(Tensor::Full).unwrap();
        let subset = new.head_tensor(Tensor::Draft).unwrap();
        let ids = new.head_tensor(Tensor::Vocabulary).unwrap();
        assert_eq!(
            (full.native, full.ne0, full.ne1, full.kind),
            (0x700000, 256, 512, 14)
        );
        assert_eq!(
            (subset.native, subset.ne0, subset.ne1, subset.kind),
            (0x800000, 256, 64, 14)
        );
        assert_eq!(
            (ids.data, ids.ne0, ids.ne1, ids.kind),
            (0x900000, 64, 1, 26)
        );
        assert_eq!(new.draft_options().is_some(), draft);
        if draft {
            let options = new.draft_options().unwrap();
            assert!(options.hidden_per_stream && options.rotate_cache);
            for role in 0..10 {
                assert_eq!(
                    new.draft_tensor(role).unwrap().data,
                    old.draft_tensor(role).unwrap().data
                );
            }
        }
    }
}

#[test]
fn head_views_validate_original_shapes_only_when_selected() {
    let (_, data) = encoded(true);
    let original = crate::flash::weights::parse(&data).unwrap();
    let at = |role| {
        let index = original.head_global(role).unwrap();
        let start = crate::flash::record::<u32>(&data, 56).unwrap();
        start as usize + index as usize * 32
    };
    let full = at(Tensor::Full);
    let draft = at(Tensor::Draft);
    let map = at(Tensor::Vocabulary);
    for (offset, bytes) in [
        (full + 16, 128u32.to_le_bytes().to_vec()),
        (full + 20, 511u32.to_le_bytes().to_vec()),
        (draft + 24, 8u32.to_le_bytes().to_vec()),
        (map + 16, 63u32.to_le_bytes().to_vec()),
        (map + 24, 0u32.to_le_bytes().to_vec()),
        (draft + 8, 0u64.to_le_bytes().to_vec()),
    ] {
        let mut changed = data.clone();
        changed[offset..offset + bytes.len()].copy_from_slice(&bytes);
        // Existing readers can still consume their legacy prefix. Validation
        // belongs to selecting the optional head, not a new Image-wide gate.
        let w = crate::flash::weights::parse(&changed).unwrap();
        for role in 0..10 {
            w.draft_tensor(role).unwrap();
        }
        assert!([Tensor::Full, Tensor::Draft, Tensor::Vocabulary]
            .iter()
            .any(|&r| w.head_tensor(r).is_err()));
    }
}

#[test]
fn production_head_views_match_original_native_head_and_map_invocations() {
    let output=std::process::Command::new("python3").current_dir("/workspaces/repository")
        .arg("-c").arg(r#"
import json
from pathlib import Path
from kernels.capture.image.ext4 import Ext4
from kernels.capture.image.metadata import source_arguments
from kernels.capture.offload.prefill_state import OriginalPrograms
from models.flash.state import prepare as state
from models.flash.weights import prepare
r=json.loads(Path('kernels/capture/image/rebuild.json').read_text())['graphs']['/local-nvme/model-disks/flash-parts.json']['offload_data']
m=json.loads(Path(r['manifest']).read_text());profile=json.loads(Path(r['prefill_state']).read_text())
_,s=state(r['prefill_state'])
w,report=prepare(m['source_pack'],Path(m['source_catalog']).with_name('catalog.json'),m,
 execution=s['execution'],arguments=source_arguments(m['source_run']),draft_profile=profile.get('draft_qsa'))
root=Path('/workspaces/modelos/jobs/item9-flash-agent-8k-20261123')
a=OriginalPrograms(r['prefill_executable'],root/'capture-linked',root/'family/programs',root/'family/controls',kernel_modules=r['prefill_kernel_modules'])
expected={}
for prefix,key in [('window-1-','full'),('mtp-draft-2-','draft')]:
 p=next(p for p in a.programs['programs'] if p['name'].startswith(prefix))
 calls=a.invocations(p['name'],tolerate_missing=True,ordinals=set(range(p['qmds']-12,p['qmds'])))
 dot=next(c for c in calls if 'native_q6_k_mmvq_kernel' in c['name'])
 expected[key]=dict(native=dot['values'][0],inputs=dot['values'][3],outputs=dot['values'][4])
 if key=='draft':expected['vocabulary']=next(c['values'][1] for c in calls if 'map_ids_kernel' in c['name'])
print(json.dumps(dict(weights=list(w),expected=expected,shapes=report['native_mmvq_shapes'])))
"#).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        std::string::String::from_utf8_lossy(&output.stderr)
    );
    let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let bytes: Vec<u8> = serde_json::from_value(value["weights"].clone()).unwrap();
    let w = crate::flash::weights::parse(&bytes).unwrap();
    assert_eq!(w.globals(), 17);
    for (role, key) in [(Tensor::Full, "full"), (Tensor::Draft, "draft")] {
        let h = w.head_tensor(role).unwrap();
        assert_eq!(h.native, value["expected"][key]["native"].as_u64().unwrap());
        assert_eq!(
            u64::from(h.ne0),
            value["expected"][key]["inputs"].as_u64().unwrap()
        );
        assert_eq!(
            u64::from(h.ne1),
            value["expected"][key]["outputs"].as_u64().unwrap()
        );
        for rows in 1..=8 {
            assert!(value["shapes"]
                .as_array()
                .unwrap()
                .contains(&serde_json::json!([h.kind, rows, h.ne1])));
        }
    }
    let map = w.head_tensor(Tensor::Vocabulary).unwrap();
    assert_eq!(map.data, value["expected"]["vocabulary"].as_u64().unwrap());
    assert_eq!(map.ne0, w.head_tensor(Tensor::Draft).unwrap().ne1);
    for role in 0..10 {
        w.draft_tensor(role).unwrap();
    }
}
